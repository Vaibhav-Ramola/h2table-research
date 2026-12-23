"""Local-only H2Table structural prefix + LoRA gradient diagnostic. No optimizer steps."""
import argparse, hashlib, json, tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from qformer_smoke import Graph, Batch, load_code
from h2_pilot import Config, graph_tensors, require, save

def branch(a,tmp,width):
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
            self.projector=nn.Sequential(nn.Linear(1024,width))
        def forward(self,keys):
            rows=[]
            for k in keys:
                g=graph_tensors(graphs[k],bank)
                rows.append(Graph(**vars(g),num_nodes=len(g.x_s)))
            batch=Batch.from_data_list(rows)
            z=encode(self,{"graph":batch})
            out=self.projector(z)
            require(z.shape==(len(keys),12,1024) and out.shape==(len(keys),12,width)
                    and torch.isfinite(out).all(),"Invalid output for "+str(keys))
            return z,out
    return Branch().to(a.device),sha,digest

def tokens(tok,row,instruction):
    msgs=[dict(role="system",content=instruction),
          dict(role="user",content=row["texts"]["grid"]+"\n\nQuestion: "+row["question"])]
    ids=tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True)
    require(ids[0]==tok.bos_token_id,"Template must start with BOS")
    target=tok.encode(json.dumps(row["answer"],ensure_ascii=False),add_special_tokens=False)
    stop=tok.convert_tokens_to_ids("<|eot_id|>")
    require(stop is not None and stop!=tok.unk_token_id,"Missing end-of-turn token")
    return ids,target+[stop]

def probe(model,net,keys,items,device):
    model=get_peft_model(model,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,
                          lora_dropout=0.05,bias="none",target_modules=["q_proj","v_proj"]))
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.train()
    net.train()
    embed=model.get_input_embeddings()
    require(not embed.weight.requires_grad,"Base embedding must be frozen")
    _,prefix=net(keys)
    prefix.retain_grad()
    seqs,targets=[],[]
    for p,(prompt,answer) in zip(prefix,items):
        x=embed(torch.tensor(prompt+answer,device=device))
        seq=torch.cat((x[:1],p.to(x.dtype),x[1:]))
        y=torch.full((len(seq),),-100,dtype=torch.long,device=device)
        y[-len(answer):]=torch.tensor(answer,device=device)
        require(len(seq)==len(prompt)+12+len(answer) and (y[:len(prompt)+12]==-100).all(),"Label offset")
        seqs.append(seq)
        targets.append(y)
    X=pad_sequence(seqs,batch_first=True)
    Y=pad_sequence(targets,batch_first=True,padding_value=-100)
    mask=pad_sequence([torch.ones_like(y) for y in targets],batch_first=True)
    require((Y[mask==0]==-100).all(),"Padding supervised")
    out=model(inputs_embeds=X,attention_mask=mask,labels=Y,use_cache=False)
    valid=Y[:,1:]!=-100
    manual=nn.functional.cross_entropy(out.logits.detach()[:,:-1][valid].float(),Y[:,1:][valid])
    torch.testing.assert_close(manual,out.loss.detach(),atol=1e-4,rtol=1e-4)
    out.loss.backward()
    def norm(ps):
        grads=[p.grad for p in ps if p.grad is not None]
        require(grads and all(torch.isfinite(g).all() for g in grads),"Nonfinite or absent gradient")
        return sum(g.float().norm().item()**2 for g in grads)**0.5
    groups={"prefix":[prefix],"queries":[net.qformer.query_tokens],
            "projector":net.projector.parameters(),"input_projection":net.word_emb_pro.parameters()}
    for i,layer in enumerate(net.graph_encoder.layer):
        for m in ("V2E","L2H_conv","H2L_conv","E2V"):
            groups[f"graph_{i}_{m}"]=getattr(layer,m).parameters()
    for i,layer in enumerate(net.qformer.decoder.layers):
        groups[f"cross_{i}"]=layer.multihead_attn.parameters()
        groups[f"self_{i}"]=layer.self_attn.parameters()
    for m in ("q_proj","v_proj"):
        groups[m+"_lora_B"]=[v for k,v in model.named_parameters() if m+".lora_B." in k]
    norms={k:norm(v) for k,v in groups.items()}
    require(all(v>0 for v in norms.values()),"Zero gradient: "+str(norms))
    require(all(v.grad is None and not v.requires_grad for k,v in model.named_parameters()
                if "lora_" not in k),"Unexpected base model update path")
    return dict(loss=out.loss.item(),manual_loss=manual.item(),input_shape=list(X.shape),
                supervised_tokens=valid.sum(1).tolist(),padding_tokens=int((mask==0).sum()),
                lora_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
                graph_parameters=sum(v.numel() for v in net.parameters() if v.requires_grad),
                gradient_norms=norms,optimizer_steps=0)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","run"])
    parser.add_argument("--cache",type=Path,default=Path("runs/h2_pilot/b6afc539736a20e5"))
    parser.add_argument("--repo",type=Path,default=Path("../h2table"))
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    parser.add_argument("--batch",type=int,choices=(1,2),default=1)
    a=parser.parse_args()
    a.device="cpu" if a.action=="check" else "cuda"
    prior=json.loads((a.runs/"pilot100_prompt_run.json").read_text())["signature"]
    cfg=json.loads((a.runs/"pilot100_v2_preds.config.json").read_text())
    path=a.runs/"pilot100.jsonl"
    require(hashlib.sha256(path.read_bytes()).hexdigest()==prior["inputs_manifest"],"Pilot manifest changed")
    report=json.loads((a.cache/"qformer_smoke.json").read_text())
    keys=report["pair"][:a.batch]
    rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    chosen=[next(r for r in rows if str(r["table_id"])==str(k)) for k in keys]
    opts=dict(revision=prior["revision"],local_files_only=True)
    tok=AutoTokenizer.from_pretrained(cfg["model"],**opts)
    items=[tokens(tok,r,prior["prompts"]["explicit"]) for r in chosen]
    lengths=[len(x)+12+len(y) for x,y in items]
    require(max(lengths)<=4096,"Over 4096 tokens. No truncation performed.")
    if a.action=="run":
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"Need BF16 CUDA")
        torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as tmp:
        net,sha,key=branch(a,tmp,4096)
        require(sha==report["source_sha256"] and key==report["cache_key"],"Q-Former source or cache mismatch")
        info=dict(model=cfg["model"],revision=opts["revision"],tables=keys,ids=[r["id"] for r in chosen],
                  lengths=lengths,cache=key,source_sha256=sha,format="explicit system + grid + JSON + EOT")
        print(json.dumps(info,indent=2),flush=True)
        if a.action=="check": return
        model=AutoModelForCausalLM.from_pretrained(cfg["model"],torch_dtype=torch.bfloat16,
                device_map={"":0},attn_implementation="sdpa",**opts)
        require(model.config.hidden_size==4096,"Expected 4096 hidden units")
        info.update(probe(model,net,keys,items,a.device))
        torch.cuda.synchronize()
        info.update(peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        save(a.cache/f"llama_smoke_b{a.batch}.json",info)
        print(json.dumps(info,indent=2))
if __name__=="__main__": main()
