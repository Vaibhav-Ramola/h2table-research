"""Run from the HiTab pilot project root. No changes to experiment.py required."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from statistics import mean
import experiment as e
from run_ablations import index, predictions, check, read, bootstrap_contrasts

OLD = ("grid","heuristic","oracle")
FIRST = ("Answer the question using only the supplied table. "
         "Use any supplied row and column header paths to identify the relevant data cells. ")
NEW = ("Use only the supplied table and its header hierarchy to answer the question. "
       "When header paths are supplied, use them together with the grid. "
       "Trace the relevant row and column paths from parent to leaf, then read "
       "the values at their intersections in the grid. "
       "When paths are absent, use the headers in the grid. ")
CELLS = ("user_v2","system_v2","user_explicit","system_explicit")

def encode(tok, msgs):
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    check(isinstance(ids,list) and ids and isinstance(ids[0],int),"Expected unbatched IDs")
    return ids

def messages(row, mode, prompts):
    rep, cell = mode.split("__")
    role, wording = cell.split("_")
    body = row["texts"][rep] + "\n\nQuestion: " + row["question"]
    instruction = prompts[wording]
    if role == "system":
        return [dict(role="system",content=instruction),dict(role="user",content=body)]
    return [dict(role="user",content=instruction+"\n\n"+body)]

def effects(s):
    out = {}
    for name,v in list(s.items())+[("hierarchy_gap",[a-b for a,b in zip(s["oracle"],s["grid"])])]:
        u,sys,x,y = v
        for label,d in dict(role_v2=sys-u,role_explicit=y-x,wording_user=x-u,
                            wording_system=y-sys,combined=y-u,interaction=y-x-sys+u).items():
            out[name+"__"+label]=d
    out.update({"oracle_minus_grid__"+c:a-b for c,a,b in zip(CELLS,s["oracle"],s["grid"])})
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","infer","evaluate"))
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--max-minutes",type=float,default=30)
    p.add_argument("--fresh",action="store_true",help="Regenerate user V2 as well, in separate files")
    opt=p.parse_args()
    root=opt.runs
    prefix="pilot100_prompt"+("_fresh" if opt.fresh else "")
    def path(s): return root/(prefix+s)
    manifest=root/"pilot100.jsonl"
    base=root/"pilot100_v2_preds.jsonl"
    cfg=read(base.with_suffix(".config.json"))
    pre=read(root/"pilot100_b3b4_preflight.json")
    gold=index(manifest)
    check(len(gold)==100 and e.digest(manifest)==cfg["manifest_sha256"]==pre["original_manifest_sha256"],"Unexpected pilot")
    old=predictions(base,gold,OLD)
    v2=e.PROMPTS["v2"]
    sha=lambda x:hashlib.sha256(x.encode()).hexdigest()
    check(v2.startswith(FIRST) and sha(v2)==pre["prompt_sha256"],"Local V2 differs from preflight")
    check(cfg.get("prompt_sha256") in (None,sha(v2)) and cfg.get("prompt_version") in (None,"v2"),"Baseline prompt mismatch")
    prompts={"v2":v2,"explicit":NEW+v2[len(FIRST):]}
    check(cfg["model"]==pre["model"] and (cfg.get("tokenizer_commit") or cfg["revision"])==pre["revision"]
          and cfg["seed"]==pre["seed"],"Model or seed mismatch")
    reps=("grid","oracle")
    modes=tuple(r+"__"+c for r in reps for c in CELLS)
    active=tuple(m for m in modes if opt.fresh or not m.endswith("__user_v2"))
    output=path("_preds.jsonl")
    lock=path("_run.json")
    args=SimpleNamespace(manifest=str(manifest),output=str(output),model=cfg["model"],revision=pre["revision"],
        seed=cfg["seed"],precision=cfg["precision"],context=cfg["context"],max_new_tokens=cfg["max_new_tokens"],
        prompt_version="v2",max_minutes=opt.max_minutes)
    # The legacy engine's v2 field identifies the base prompt only. The run file
    # records each actual instruction and template used by this wrapper.
    def ids(tok,row,mode,prompt_version="v2"):
        return encode(tok,messages(row,mode,prompts))
    def select(settings,tok):
        pairs=[]
        hashes=hashlib.sha256()
        for q,row in gold.items():
            lengths={}
            for m in modes:
                seq=ids(tok,row,m)
                hashes.update(json.dumps([q,m,seq]).encode())
                if m.endswith("__user_v2") and not opt.fresh:
                    r=m.split("__")[0]
                    check(len(seq)==old[q,r]["input_tokens"],f"Baseline length mismatch {q}/{r}. Try --fresh")
                check(len(seq)+settings.max_new_tokens<=settings.context,f"Context overflow {q}/{m}")
                lengths[m]=len(seq)
            pairs.append((row,{m:lengths[m] for m in active}))
        check(len(set(tuple(ids(tok,pairs[0][0],m)) for m in modes))==len(modes),"Template collapsed conditions")
        if lock.exists():
            check(hashes.hexdigest()==read(lock)["inputs"],"Rendered tokens changed")
        select.hash=hashes.hexdigest()
        return pairs,[]
    signature=dict(inputs_manifest=e.digest(manifest),baseline=e.digest(base),config=e.digest(base.with_suffix(".config.json")),
        runner=e.digest(__file__),experiment=e.digest(e.__file__),modes=list(active),prompts=prompts,
        prompt_hashes={k:sha(v) for k,v in prompts.items()},revision=args.revision,
        baseline_prompt_hash_available=bool(cfg.get("prompt_sha256")))
    if lock.exists():
        check(read(lock)["signature"]==signature,"Run changed. Keep previous outputs separate.")
    else:
        check(not output.exists() and not output.with_suffix(".config.json").exists(),"Missing run metadata")
    if opt.action!="evaluate":
        tok=e.load_tokenizer(args)
        pairs,_=select(args,tok)
        print("Questions",len(gold),"new generations",len(gold)*len(active))
        print("Max input length",max(max(v.values()) for _,v in pairs))
        print("System prompt",prompts["explicit"])
        example=messages(next(iter(gold.values())),"oracle__system_explicit",prompts)
        print("Template preview",tok.apply_chat_template(example,tokenize=False,add_generation_prompt=True)[:850])
        if opt.action=="check": return
        if not lock.exists(): e.atomic_json(lock,dict(signature=signature,inputs=select.hash))
        done=predictions(output,gold,active,False) if output.exists() else {}
        if len(done)<len(gold)*len(active):
            saved=e.MODES,e.selection,e.input_ids
            try:
                e.MODES,e.selection,e.input_ids=active,select,ids
                e.infer(args)
            finally:
                e.MODES,e.selection,e.input_ids=saved
        if not output.exists() or len(predictions(output,gold,active,False))<len(gold)*len(active):
            print("Incomplete. Repeat the identical infer command to resume.")
            return
    check(lock.exists(),"Run infer first")
    pred=predictions(output,gold,active)
    if not opt.fresh:
        for q in gold:
            for r in reps: pred[q,r+"__user_v2"]=old[q,r]
    scores={(q,m):int(e.exact_match(rec["prediction"],gold[q]["answer"])) for (q,m),rec in pred.items()}
    summary={m:dict(accuracy=mean(scores[q,m] for q in gold),
        parse_failures=sum(e.parse_prediction(pred[q,m]["prediction"]) is None for q in gold),
        mean_tokens=mean(pred[q,m]["input_tokens"] for q in gold)) for m in modes}
    delta={q:effects({r:[scores[q,r+"__"+c] for c in CELLS] for r in reps}) for q in gold}
    ci=bootstrap_contrasts(gold,delta,5000,args.seed)
    report=dict(n=len(gold),tables=len({v["table_id"] for v in gold.values()}),overall=summary,
        primary="hierarchy_gap__wording_system",contrasts=ci,reused_user_v2=not opt.fresh,
        baseline_prompt_hash_available=bool(cfg.get("prompt_sha256")),bootstrap=5000,seed=args.seed)
    e.atomic_json(path("_metrics.json"),report)
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
