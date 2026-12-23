"""Test the structural branch on existing h2_pilot cache. Only use a trusted H2Table checkout."""
import argparse, ast, hashlib, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch_geometric.data import Batch, Data
from h2_pilot import Config, graph_tensors, require, save

class Graph(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "edge_index_node_he":
            return torch.tensor([[len(self.x_s)], [len(self.x_t)]])
        if key == "edge_index_he_he":
            return len(self.x_t)
        return super().__inc__(key,value,*args,**kwargs)

def load_code(repo,tmp,old):
    path=repo/"src/model"
    dest=Path(tmp)/"src/model"
    dest.mkdir(parents=True)
    for d in (dest,dest.parent): (d/"__init__.py").touch()
    for name,expected in old["source_hashes"].items():
        code=(path/name).read_text()
        require(hashlib.sha256(code.encode()).hexdigest()==expected,"Source changed since smoke: "+name)
        (dest/name).write_text(code.replace("from torch_scatter import scatter","from torch_geometric.utils import scatter"))
    sys.path.insert(0,tmp)
    from src.model.gnn import ComplexHyperGraph
    sys.path.pop(0)
    # Load only the two graph definitions so upstream imports never load Llama.
    src=path/"table_hypergraph_llm.py"
    code=src.read_text()
    classes={n.name:n for n in ast.parse(code).body if isinstance(n,ast.ClassDef)}
    fn=next(n for n in classes["TableHypergraphLLM"].body if getattr(n,"name","")=="encode_graphs")
    ns=dict(nn=nn,torch=torch)
    exec(compile(ast.Module(body=[classes["GraphQFormer"],fn],type_ignores=[]),str(src),"exec"),ns)
    return ComplexHyperGraph,ns["GraphQFormer"],ns["encode_graphs"],hashlib.sha256(code.encode()).hexdigest()

def run(a,tmp):
    read=lambda name: json.loads((a.cache/name).read_text())
    idx,meta,old=read("index.json"),read("model.json"),read("smoke.json")
    digest=hashlib.sha256(json.dumps(idx,sort_keys=True).encode()).hexdigest()
    require(digest==meta["key"],"Cache index changed")
    bank=torch.cat([torch.load(a.cache/f"block_{i}.pt",map_location="cpu",weights_only=True)
                    for i in range(0,len(idx["vocab"]),256)])
    require(bank.shape==(len(idx["vocab"]),1024) and (bank.norm(dim=1)-1).abs().max()<1e-4,"Invalid cache")
    Encoder,Former,encode,sha=load_code(a.repo,tmp,old)
    torch.manual_seed(42)
    if a.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32=False
    cfg=Config(**old["config"])
    graphs=idx["graphs"]
    size=lambda k:len(graphs[k]["s"])+len(graphs[k]["t"])
    order=sorted(graphs,key=size)
    require(size(order[0])<size(order[-1]),"Need two different graph lengths")
    pair=[order[0],next(k for k in order[len(order)//2:] if size(k)>size(order[0]))]
    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.model=SimpleNamespace(device=torch.device(a.device))
            self.word_emb_pro=nn.Linear(1024,1024)
            self.graph_encoder=Encoder(cfg)
            for name in ("node","edge"):
                setattr(self,"ln_"+name,nn.LayerNorm(1024))
                setattr(self,"type_embed_"+name,nn.Parameter(torch.randn(1,1,1024)*0.02))
            self.qformer=Former(1024,12,num_heads=8,num_layers=2,dropout=0.1)
            self.projector=nn.Sequential(nn.Linear(1024,4096))
        def forward(self,keys):
            rows=[]
            for k in keys:
                g=graph_tensors(graphs[k],bank)
                rows.append(Graph(**vars(g),num_nodes=len(g.x_s)))
            batch=Batch.from_data_list(rows)
            z=encode(self,{"graph":batch})
            out=self.projector(z)
            require(z.shape==(len(keys),12,1024) and out.shape==(len(keys),12,4096)
                    and torch.isfinite(out).all(),"Invalid output for "+str(keys))
            return z,out
    net=Branch().to(a.device).eval()
    saved={}
    def capture(module,args,kwargs):
        saved.update(memory=args[0].detach(),mask=kwargs["key_padding_mask"].detach())
    hook=net.qformer.register_forward_pre_hook(capture,with_kwargs=True)
    with torch.no_grad():
        z,out=net(pair)
        hook.remove()
        memory,mask=saved["memory"],saved["mask"]
        require((~mask).sum(1).tolist()==list(map(size,pair)) and mask.any(),"Mask lengths incorrect")
        changed=memory.clone()
        changed[mask]=torch.randn_like(changed[mask])*5
        test=net.qformer(changed,key_padding_mask=mask)
        single=torch.cat([net([k])[1] for k in pair])
        torch.testing.assert_close(z,test,atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(out,single,atol=3e-4,rtol=3e-4)
        for i in range(0,len(order),a.batch): net(order[i:i+a.batch])
    # Fixed random probe, no optimizer or QA loss.
    _,y=net(pair)
    (y*torch.randn_like(y)).mean().backward()
    params={"queries":net.qformer.query_tokens,"projection":net.projector[0].weight,
            "input_projection":net.word_emb_pro.weight}
    for i,layer in enumerate(net.qformer.decoder.layers):
        params[f"cross_{i}"]=layer.multihead_attn.in_proj_weight
        params[f"self_{i}"]=layer.self_attn.in_proj_weight
    norms={}
    for k,v in params.items():
        require(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.norm()>0,"Gradient failed: "+k)
        norms[k]=v.grad.norm().item()
    for i,layer in enumerate(net.graph_encoder.layer):
        for name in ("V2E","L2H_conv","H2L_conv","E2V"):
            grads=[v.grad for v in getattr(layer,name).parameters() if v.grad is not None]
            tag=f"{i}.{name}"
            norms[tag]=sum(v.norm().item() for v in grads)
            require(norms[tag]>0 and all(torch.isfinite(v).all() for v in grads),"Gradient failed: "+tag)
    return dict(tables_checked=len(order),pair=pair,lengths=list(map(size,pair)),max_length=size(order[-1]),
                qformer_shape=list(z.shape),projected_shape=list(out.shape),
                padding_max_error=(z-test).abs().max().item(),batched_max_error=(out-single).abs().max().item(),
                gradient_norms=norms,source_sha256=sha,cache_key=digest,device=a.device)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path("runs/h2_pilot/b6afc539736a20e5"))
    p.add_argument("--repo",type=Path,default=Path("../h2table"))
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch",type=int,default=2)
    args=p.parse_args()
    require(args.batch>0,"Invalid batch")
    with tempfile.TemporaryDirectory() as tmp: result=run(args,tmp)
    save(args.cache/"qformer_smoke.json",result)
    print(json.dumps(result,indent=2))
