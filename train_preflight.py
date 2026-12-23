"""HiTab paired training preflight and disposable first optimizer step. No weights saved."""
import argparse, hashlib, json, math, random, tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import experiment as e
import h2_pilot as hp
import llama_smoke as ls
from h2_pilot import require, save

def read(p):
    return json.loads(p.read_text())

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def quant(x,p):
    return sorted(x)[max(0,math.ceil(p*len(x))-1)]

def pad(x):
    return round(100*(1-sum(x)/sum(len(x[i:i+2])*max(x[i:i+2]) for i in range(0,len(x),2))),2)

def raw(path):
    return (json.loads(line) for line in path.read_text().splitlines() if line.strip())

def lookup(a):
    files=defaultdict(list)
    for f in sorted((a.data/"tables").rglob("*.json")):
        files[f.stem].append(f)
    require(files,"No HiTab tables found")
    def table(k):
        for f in files[k]:
            v=read(f)
            if isinstance(v,dict) and {"texts","top_root","left_root","top_header_rows_num","left_header_columns_num"}<=v.keys():
                return v
        raise ValueError("Missing raw table "+k)
    return table

def prepare(a,tok,cfg):
    table=lookup(a)
    held={split:{str(x["table_id"]) for x in raw(a.data/f"{split}_samples.jsonl")} for split in ("dev","test")}
    groups=defaultdict(list)
    seen=set()
    for x in raw(a.data/"train_samples.jsonl"):
        q=str(x["id"])
        require(q not in seen,"Duplicate train question "+q)
        seen.add(q)
        groups[str(x["table_id"])].append(x)
    excluded=[]
    kept=[]
    texts=set()
    sizes={}
    valid=[]
    for k,rows in sorted(groups.items()):
        reason=None
        if any(k in ids for ids in held.values()):
            reason="held_out_table_id"
        else:
            try:
                t=table(k)
                g=hp.audit.graph(t)
                labels=hp.labels(t,g)
                grid=e.make_table(t)[0]["grid"]
            except (ValueError,IndexError,KeyError,TypeError) as exc:
                reason="invalid_table"
                detail=str(exc)
        if reason:
            excluded.extend(dict(id=str(r["id"]),table_id=k,reason=reason,
                detail=detail if reason=="invalid_table" else "") for r in rows)
            continue
        used=False
        for r in rows:
            rec=dict(id=str(r["id"]),table_id=k,question=r["question"],answer=r["answer"],texts={"grid":grid})
            p,y=ls.tokens(tok,rec,cfg["prompt"])
            length=len(p)+12+len(y)
            valid.append(length)
            if length>a.context:
                excluded.append(dict(id=rec["id"],table_id=k,reason="context",tokens=length))
                continue
            kept.append(dict(id=rec["id"],table_id=k,tokens=length,target=len(y),prompt_ids=p,answer_ids=y,
                             table_hash=digest(t)))
            used=True
        if used:
            texts.update(labels[0]); texts.update(labels[1])
            sizes[k]=sum(map(len,labels))
    require(len(sizes)>=2 and len(kept)+len(excluded)==len(seen),"Need at least two eligible train tables")
    lens=[r["tokens"] for r in kept]
    shuffled=lens.copy()
    random.Random(42).shuffle(shuffled)
    p95=quant(lens,.95)
    pair=[]
    for r in sorted(kept,key=lambda x:(abs(x["tokens"]-p95),x["id"])):
        if not pair or r["table_id"]!=pair[0]["table_id"]: pair.append(r)
        if len(pair)==2: break
    report=dict(total=len(seen),tables=len(groups),overlap_table_ids={s:len(set(groups)&ids) for s,ids in held.items()},
        eligible=len(kept),eligible_tables=len(sizes),excluded=dict(Counter(x["reason"] for x in excluded)),
        context=a.context,within_cap_counts={str(c):sum(n<=c for n in valid) for c in (1024,2048,3072,4096)},
        eligible_lengths={str(p):quant(lens,p/100) for p in (50,90,95,99,100)},
        max_graph_elements=max(sizes.values()),unique_labels=len(texts),cache_fp32_MiB=round(len(texts)/256,2),
        padding_percent_batch2=dict(shuffled=pad(shuffled),sorted=pad(sorted(lens))),
        pair=[{k:r[k] for k in ("id","table_id","tokens","target")} for r in pair])
    e.atomic_jsonl(a.out/"train.jsonl",kept)
    save(a.out/"exclusions.json",excluded)
    save(a.out/"plan.json",dict(report=report,cfg=cfg,manifest=e.digest(a.out/"train.jsonl")))
    print(json.dumps(report,indent=2))

def update(model,net,keys,items,device):
    import torch
    result=ls.probe(model,net,keys,items,device)
    # PEFT injects the LoRA layers into the supplied model in place.
    adapters=[p for p in model.parameters() if p.requires_grad]
    require(sum(p.numel() for p in adapters)==result["lora_parameters"],"Adapter parameter mismatch")
    params=adapters+list(net.parameters())
    opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.05,betas=(0.9,0.95),foreach=False)
    before=net.qformer.query_tokens.detach().clone()
    b=next(p for name,p in model.named_parameters() if "lora_B." in name and p.grad is not None and p.grad.norm()>0)
    orig=b.detach().clone()
    grad=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
    opt.step()
    require(all(torch.isfinite(p).all() for p in params),"Nonfinite weights")
    delta=(net.qformer.query_tokens.detach()-before).abs().max().item()
    bdelta=(b.detach()-orig).abs().max().item()
    require(delta>0 and bdelta>0,"Expected nonzero query and adapter updates")
    result.update(optimizer_steps=1,preclip_norm=grad.item(),query_max_change=delta,lora_B_max_change=bdelta,
                  optimizer_state_MiB=sum(v.numel()*v.element_size() for st in opt.state.values()
                  for v in st.values() if torch.is_tensor(v))/2**20)
    return result

def step(a,cfg):
    import torch
    plan=read(a.out/"plan.json")
    require(plan["cfg"]==cfg and plan["manifest"]==e.digest(a.out/"train.jsonl"),"Rerun check. Plan changed")
    ids={r["id"] for r in plan["report"]["pair"][:a.batch]}
    chosen=[r for r in raw(a.out/"train.jsonl") if r["id"] in ids]
    table=lookup(a)
    vocab={}
    def encode(seq):return [vocab.setdefault(s,len(vocab)) for s in seq]
    data={}
    for r in chosen:
        t=table(r["table_id"])
        require(digest(t)==r["table_hash"],"Table changed")
        g=hp.audit.graph(t)
        x,y=hp.labels(t,g)
        data[r["table_id"]]=dict(s=encode(x),t=encode(y),I=g["cell_header"],R=g["parent_child"])
    idx=dict(vocab=list(vocab),graphs=data)
    key=digest(idx)
    a.cache=a.folder=a.out/key[:16]
    a.folder.mkdir(exist_ok=True)
    save(a.cache/"index.json",idx)
    save(a.cache/"smoke.json",read(a.pilot/"smoke.json"))
    pilot=read(a.pilot/"model.json")
    a.revision=pilot["revision"]
    save(a.cache/"model.json",dict(key=key,model=hp.MODEL,revision=a.revision))
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"BF16 CUDA required")
    a.device="cuda"
    a.batch=32
    hp.cache(a,idx,key)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as tmp:
        net,sha,_=ls.branch(a,tmp,4096)
        require(sha==read(a.pilot/"qformer_smoke.json")["source_sha256"],"Source changed")
        lm=ls.AutoModelForCausalLM.from_pretrained(cfg["model"],revision=cfg["revision"],local_files_only=True,
            torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
        result=update(lm,net,[r["table_id"] for r in chosen],[(r["prompt_ids"],r["answer_ids"]) for r in chosen],a.device)
        torch.cuda.synchronize()
        result.update(ids=[r["id"] for r in chosen],lengths=[r["tokens"] for r in chosen],
            peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        save(a.out/f"adam_b{len(chosen)}.json",result)
        print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["check","step"])
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--repo",type=Path,default=Path("../h2table"))
    p.add_argument("--data",type=Path,default=Path.home()/"datasets/HiTab/data")
    p.add_argument("--context",type=int,default=4096)
    p.add_argument("--batch",type=int,choices=[1,2],default=2)
    a=p.parse_args()
    a.pilot=a.runs/"h2_pilot/b6afc539736a20e5"
    a.out=a.runs/"train_preflight"
    a.out.mkdir(parents=True,exist_ok=True)
    prior=read(a.runs/"pilot100_prompt_run.json")["signature"]
    cfg=dict(model=read(a.runs/"pilot100_v2_preds.config.json")["model"],revision=prior["revision"],
             prompt=prior["prompts"]["explicit"],context=a.context)
    if a.action=="check":
        tok=ls.AutoTokenizer.from_pretrained(cfg["model"],revision=cfg["revision"],local_files_only=True)
        prepare(a,tok,cfg)
    else: step(a,cfg)

if __name__=="__main__":main()