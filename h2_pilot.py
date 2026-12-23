"""HiTab pilot: preserve audited topology, cache RoBERTa, test upstream ComplexHyperGraph."""
import argparse, hashlib, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
import audit_h2table as audit

MODEL="sentence-transformers/all-roberta-large-v1"

def require(ok,what):
    if not ok: raise ValueError(what)

def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    tmp.replace(path)

def labels(t,g):
    require(audit.graph(t)==g,"Raw graph differs from audited graph")
    x=[list(row) for row in t["texts"]]
    for m in t.get("merged_regions",[]):
        v=x[m["first_row"]][m["first_column"]]
        for r in range(m["first_row"],m["last_row"]+1):
            for c in range(m["first_column"],min(len(x[0]),m["last_column"]+1)):
                x[r][c]=v
    def norm(v):
        return "" if v is None else (str(v).strip().lower() or "null")
    headers=["[tab]"]
    def visit(n):
        r,c=n.get("row_index",-1),n.get("column_index",-1)
        v=x[r][c] if 0<=r<len(x) and 0<=c<len(x[r]) else ""
        headers.append(norm(v or n.get("value") or n.get("name") or ""))
        for child in n.get("children") or []: visit(child)
    for axis in ("top_root","left_root"):
        for n in (t.get(axis) or {}).get("children") or []: visit(n)
    require(len(headers)==len(g["headers"]),"Header order mismatch")
    return [norm(x[r][c]) for r,c in g["cells"]],headers

def prepare(a):
    obj=json.loads((a.runs/"pilot100_topology.json").read_text())
    graphs=obj["graphs"]
    require(not obj["errors"] and len(graphs)==obj["summary"]["expected_tables"],"Incomplete audit")
    files={}
    for f in a.tables.rglob("*.json"):
        if f.stem in graphs and "texts" in json.loads(f.read_text()):
            require(f.stem not in files,"Duplicate table "+f.stem)
            files[f.stem]=f
    require(files.keys()==graphs.keys(),"Missing raw tables. Check --tables")
    vocab={}
    def ids(xs): return [vocab.setdefault(x,len(vocab)) for x in xs]
    packed={}
    for tid,g in sorted(graphs.items()):
        cells,heads=labels(json.loads(files[tid].read_text()),g)
        packed[tid]=dict(s=ids(cells),t=ids(heads),I=g["cell_header"],R=g["parent_child"])
    n=sum(len(x["s"])+len(x["t"]) for x in packed.values())
    print(f"{len(graphs)} tables, {n} label occurrences, {len(vocab)} unique texts")
    return dict(vocab=list(vocab),graphs=packed)

def cache(a,data,key):
    import torch
    from transformers import AutoTokenizer, AutoModel
    from huggingface_hub import model_info
    folder=a.folder
    meta=folder/"model.json"
    if meta.exists():
        cfg=json.loads(meta.read_text())
        require(cfg["key"]==key and (not a.revision or cfg["revision"]==a.revision),"Cache mismatch")
    else:
        cfg=dict(key=key,model=MODEL,revision=model_info(MODEL,revision=a.revision).sha)
        save(meta,cfg)
    rev=cfg["revision"]
    texts=data["vocab"]
    chunks=[]
    model=None
    for start in range(0,len(texts),256):
        dest=folder/f"block_{start}.pt"
        block=texts[start:start+256]
        if dest.exists():
            z=torch.load(dest,map_location="cpu",weights_only=True)
        else:
            if model is None:
                tok=AutoTokenizer.from_pretrained(MODEL,revision=rev)
                model=AutoModel.from_pretrained(MODEL,revision=rev).float().to(a.device).eval()
                require(model.config.hidden_size==1024,"Unexpected embedding width")
            values=[]
            with torch.inference_mode():
                for j in range(0,len(block),a.batch):
                    inputs=tok(block[j:j+a.batch],padding=True,truncation=True,return_tensors="pt")
                    mask=inputs["attention_mask"].to(a.device)
                    h=model(input_ids=inputs["input_ids"].to(a.device),attention_mask=mask)[0]
                    mean=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
                    values.append(torch.nn.functional.normalize(mean,dim=1).cpu())
            z=torch.cat(values)
        require(z.shape==(len(block),1024) and torch.isfinite(z).all() and
                (z.norm(dim=1)-1).abs().max()<1e-4,"Invalid embedding block "+str(start))
        if not dest.exists():
            tmp=dest.with_suffix(".tmp")
            torch.save(z,tmp)
            tmp.replace(dest)
        chunks.append(z)
        print("Cached",start+len(block),"/",len(texts),flush=True)
    return torch.cat(chunks),cfg

def graph_tensors(g,bank):
    import torch
    def edges(x): return torch.tensor(x,dtype=torch.long).reshape(-1,2).T.contiguous()
    return SimpleNamespace(x_s=bank[g["s"]],x_t=bank[g["t"]],
        edge_index_node_he=edges(g["I"]),edge_index_he_he=edges(g["R"]))

class Config(SimpleNamespace):
    def to_dict(self): return vars(self)

def smoke(a,data,bank):
    import torch
    torch.manual_seed(42)
    # Test only. Use a trusted upstream checkout. Leave its working tree unchanged.
    location=a.repo/"src/model"
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)/"src/model"
        base.mkdir(parents=True)
        (base.parent/"__init__.py").touch()
        (base/"__init__.py").touch()
        hashes={}
        for name in ("gnn.py","hyper_layer.py"):
            code=(location/name).read_text()
            hashes[name]=hashlib.sha256(code.encode()).hexdigest()
            code=code.replace("from torch_scatter import scatter","from torch_geometric.utils import scatter")
            (base/name).write_text(code)
        sys.path.insert(0,tmp)
        from src.model.gnn import ComplexHyperGraph
        sys.path.pop(0)
        config=Config(hidden_size=1024,num_hidden_layers=2,num_attention_heads=8,
            hidden_dropout_prob=0.0,activation_dropout=0.0,attention_probs_dropout_prob=0.0,
            layer_norm_eps=1e-5,hidden_act="gelu",pre_norm=False,gated_proj=False,intermediate_size=2048)
        net=ComplexHyperGraph(config).to(a.device).eval()
        graphs=data["graphs"]
        tid=min(graphs,key=lambda k:len(graphs[k]["s"]))
        g=graph_tensors(graphs[tid],bank)
        for k,v in vars(g).items(): setattr(g,k,v.to(a.device))
        s,t=net(g)
        require(s.shape==g.x_s.shape and t.shape==g.x_t.shape and torch.isfinite(s).all()
                and torch.isfinite(t).all(),"Invalid encoder output")
        loss=(s*torch.randn_like(s)).mean()+(t*torch.randn_like(t)).mean()
        loss.backward()
        norms={}
        for i,layer in enumerate(net.layer):
            for name in ("V2E","L2H_conv","H2L_conv","E2V"):
                grads=[v.grad for v in getattr(layer,name).parameters() if v.grad is not None]
                require(grads and all(torch.isfinite(v).all() for v in grads),"Invalid gradient "+name)
                norms[f"{i}.{name}"]=sum(v.norm().item() for v in grads)
                require(norms[f"{i}.{name}"]>0,"No signal "+name)
        return dict(table=tid,cells=list(s.shape),headers=list(t.shape),grad_norm_sums=norms,
                    config=vars(config),source_hashes=hashes,scatter_backend="torch_geometric.utils")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["check","embed","smoke"])
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--tables",type=Path,default=Path.home()/"datasets/HiTab/data/tables")
    p.add_argument("--repo",type=Path,default=Path("../h2table"))
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--revision")
    a=p.parse_args()
    require(a.batch>0,"Batch must be positive")
    data=prepare(a)
    key=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    a.folder=a.runs/"h2_pilot"/key[:16]
    a.folder.mkdir(parents=True,exist_ok=True)
    save(a.folder/"index.json",data)
    print("Cache",a.folder)
    if a.action=="check": return
    bank,cfg=cache(a,data,key)
    print(cfg,"bank",list(bank.shape))
    if a.action=="smoke":
        report=smoke(a,data,bank)
        save(a.folder/"smoke.json",report)
        print(json.dumps(report,indent=2))

if __name__=="__main__": main()
