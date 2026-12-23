"""Disposable train-only memorization test for the existing H2Table pilot."""
import argparse, math, json, random, tempfile, time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
import train_preflight as tr
from train_preflight import hp, ls, require, read, save, digest, raw, e

def prepare(a):
    root=a.runs/"train_preflight"
    plan=read(root/"plan.json")
    cfg=plan["cfg"]
    require(e.digest(root/"train.jsonl")==plan["manifest"],"Preflight manifest changed. Run train_preflight.py check.")
    good=[]
    for n in (1,2):
        f=root/f"adam_b{n}.json"
        if f.exists():
            r=read(f)
            if (set(r["ids"])=={x["id"] for x in plan["report"]["pair"][:n]} and
                r["optimizer_steps"]==1 and r["query_max_change"]>0 and r["lora_B_max_change"]>0
                and math.isfinite(r["loss"])):
                good.append(n)
    print("Matching prior AdamW checks:",good or "none; first training update will be verified")
    # Use only train records with short, nonempty targets. Never select by model outcome.
    eligible=[r for r in raw(root/"train.jsonl") if r["tokens"]<=1024 and 1<len(r["answer_ids"])<=32]
    random.Random(42).shuffle(eligible)
    chosen={}
    for r in eligible:
        chosen.setdefault(r["table_id"],r)
        if len(chosen)==16: break
    require(len(chosen)==16,"Need 16 distinct eligible training tables")
    for split in ("dev","test"):
        held={str(x["table_id"]) for x in raw(a.data/f"{split}_samples.jsonl")}
        require(not held.intersection(chosen),"Held-out table ID overlap")
    by_id={str(x["id"]):x for x in raw(a.data/"train_samples.jsonl") if str(x["table_id"]) in chosen}
    table=tr.lookup(a)
    tok=ls.AutoTokenizer.from_pretrained(cfg["model"],revision=cfg["revision"],local_files_only=True)
    graphs,vocab={},{}
    def ids(labels): return [vocab.setdefault(v,len(vocab)) for v in labels]
    for k,r in chosen.items():
        source=by_id[r["id"]]
        t=table(k)
        require(digest(t)==r["table_hash"] and str(source["table_id"])==k,"Changed table")
        prompt,target=ls.tokens(tok,dict(source,texts={"grid":e.make_table(t)[0]["grid"]}),cfg["prompt"])
        require(prompt==r["prompt_ids"] and target==r["answer_ids"],"Tokenization mismatch")
        r["gold"]=source["answer"]
        g=hp.audit.graph(t)
        s,h=hp.labels(t,g)
        graphs[k]=dict(s=ids(s),t=ids(h),I=g["cell_header"],R=g["parent_child"])
    data=dict(vocab=list(vocab),graphs=graphs)
    rows=list(chosen.values())
    print("Training tables:",len(rows),"length range:",min(r["tokens"] for r in rows),max(r["tokens"] for r in rows),
          "unique labels:",len(vocab))
    return cfg,rows,data,tok

def build_inputs(model,net,row,device):
    p,y=row["prompt_ids"],row["answer_ids"]
    embed=model.get_input_embeddings()
    x=embed(torch.tensor([p],device=device))
    prefix=net([row["table_id"]])[1].to(x.dtype)
    return torch.cat((x[:,:1],prefix,x[:,1:]),1)

def forward(model,net,r,device):
    x=build_inputs(model,net,r,device)
    y=torch.tensor([r["answer_ids"]],device=device)
    labels=torch.cat((y.new_full((1,x.size(1)),-100),y),1)
    seq=torch.cat((x,model.get_input_embeddings()(y)),1)
    require(seq.size(1)==r["tokens"],"Mask length mismatch")
    out=model(inputs_embeds=seq,labels=labels,attention_mask=torch.ones_like(labels),use_cache=False)
    logits=out.logits[0,-y.numel()-1:-1].detach()
    return out.loss,int((logits.argmax(-1)==y[0]).sum())

@torch.no_grad()
def assess(model,net,rows,tok,device,generate):
    model.eval()
    net.eval()
    total=hits=0
    loss_sum=0.
    examples=[]
    for r in rows:
        loss,n=forward(model,net,r,device)
        count=len(r["answer_ids"])
        total+=count
        hits+=n
        loss_sum+=float(loss)*count
        if generate:
            x=build_inputs(model,net,r,device)
            stop=r["answer_ids"][-1]
            out=model.generate(inputs_embeds=x,attention_mask=torch.ones(x.shape[:2],dtype=torch.long,device=device),
                do_sample=False,max_new_tokens=32,use_cache=True,pad_token_id=stop,eos_token_id=stop,
                temperature=None,top_p=None,top_k=None)
            pred=tok.decode(out[0],skip_special_tokens=True).strip()
            examples.append(dict(id=r["id"],prediction=pred,gold=r["gold"],
                correct=bool(e.exact_match(pred,r["gold"])),invalid=e.parse_prediction(pred) is None))
    report=dict(token_nll=loss_sum/total,teacher_forced_token_accuracy=hits/total)
    if generate:
        report.update(greedy_correct=sum(x["correct"] for x in examples),
                      parse_failures=sum(x["invalid"] for x in examples))
    return report,examples

def train(base,net,rows,tok,device,out,epochs,signature):
    model=get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,lora_dropout=.05,
                                        bias="none",target_modules=["q_proj","v_proj"]))
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    adapters={k:v for k,v in model.named_parameters() if v.requires_grad}
    require(adapters and all("lora_" in k for k in adapters),"Unexpected trainable LLM parameters")
    params=list(net.parameters())+list(adapters.values())
    opt=torch.optim.AdamW(params,lr=1e-5,betas=(.9,.95),weight_decay=.05,foreach=False)
    ck=out/"resume.pt"
    history=[]
    if ck.exists():
        state=torch.load(ck,map_location="cpu",weights_only=True)
        require(state["signature"]==signature,"Different inputs or code. Use a separate --out directory.")
        net.load_state_dict(state["net"])
        with torch.no_grad():
            for k,v in adapters.items(): v.copy_(state["lora"][k])
        opt.load_state_dict(state["opt"])
        history=state["history"]
        del state
    def record(epoch,generate,extra):
        result,examples=assess(model,net,rows,tok,device,generate)
        require(math.isfinite(result["token_nll"]),"Non-finite loss")
        result.update(epoch=epoch,updates=epoch*len(rows),**extra)
        if device=="cuda": result["peak_allocated_GiB"]=torch.cuda.max_memory_allocated()/2**30
        if examples: save(out/f"predictions_{epoch}.json",examples)
        history.append(result)
        print(json.dumps(result),flush=True)
    if not history: record(0,True,{})
    require(epochs>=history[-1]["epoch"],"Checkpoint already past requested total epochs")
    for epoch in range(history[-1]["epoch"]+1,epochs+1):
        torch.manual_seed(42+epoch)
        order=list(rows)
        random.Random(42+epoch).shuffle(order)
        net.train()
        model.train()
        start=time.monotonic()
        norms=[]
        for r in order:
            opt.zero_grad(set_to_none=True)
            loss,_=forward(model,net,r,device)
            require(torch.isfinite(loss),"Non-finite loss")
            loss.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)))
            if epoch==1 and len(norms)==1:
                query=net.qformer.query_tokens
                b=next(v for k,v in adapters.items() if "lora_B." in k and v.grad is not None and v.grad.norm()>0)
                require(query.grad is not None and query.grad.norm()>0,"Missing query gradient")
                q0,b0=query.detach().clone(),b.detach().clone()
            opt.step()
            if epoch==1 and len(norms)==1:
                require(not torch.equal(query,q0) and not torch.equal(b,b0),"No first-step update")
        opt.zero_grad(set_to_none=True)
        if device=="cuda": torch.cuda.synchronize()
        record(epoch,epoch==epochs,dict(train_seconds=round(time.monotonic()-start,2),
               clipped_steps=sum(n>1 for n in norms),max_preclip_norm=max(norms)))
        tmp=ck.with_suffix(".tmp")
        torch.save(dict(signature=signature,net=net.state_dict(),lora={k:v.detach() for k,v in adapters.items()},
                        opt=opt.state_dict(),history=history),tmp)
        tmp.replace(ck)
        save(out/"metrics.json",history)
    print("Final:",history[-1])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["check","run"])
    p.add_argument("--data",type=Path,default=Path.home()/"datasets/HiTab/data")
    p.add_argument("--repo",type=Path,default=Path("../h2table"))
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--out",type=Path,default=Path("runs/overfit16"))
    p.add_argument("--epochs",type=int,default=5)
    a=p.parse_args()
    require(a.epochs>0,"Use positive epochs")
    cfg,rows,data,tok=prepare(a)
    if a.action=="check":return
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"BF16 CUDA required")
    pilot=a.runs/"h2_pilot/b6afc539736a20e5"
    a.revision=read(pilot/"model.json")["revision"]
    a.device="cuda"
    a.batch=32
    key=digest(data)
    a.folder=a.cache=a.out/key[:16]
    a.folder.mkdir(parents=True,exist_ok=True)
    save(a.folder/"index.json",data)
    save(a.folder/"smoke.json",read(pilot/"smoke.json"))
    meta=dict(key=key,model=hp.MODEL,revision=a.revision)
    if (a.folder/"model.json").exists(): require(read(a.folder/"model.json")==meta,"Embedding model changed")
    save(a.folder/"model.json",meta)
    hp.cache(a,data,key)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as tmp:
        net,sha,_=ls.branch(a,tmp,4096)
        require(sha==read(pilot/"qformer_smoke.json")["source_sha256"],"Q-Former changed")
        signature=digest([cfg,rows,meta,sha,read(pilot/"smoke.json")["config"],e.digest(__file__)])
        model=ls.AutoModelForCausalLM.from_pretrained(cfg["model"],revision=cfg["revision"],local_files_only=True,
                    device_map={"":0},torch_dtype=torch.bfloat16,attn_implementation="sdpa")
        train(model,net,rows,tok,a.device,a.out,a.epochs,signature)

if __name__=="__main__":main()
