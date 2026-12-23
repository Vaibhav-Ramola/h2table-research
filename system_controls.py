"""Complete the HiTab pilot. Run check, infer, or evaluate from the project root."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import experiment as e
import prompt_ablation as p
from run_ablations import check, read, index, predictions, bootstrap_contrasts

NEW = ("b3", "b3s", "b4")
ALL = ("grid", "oracle") + NEW
SYS = "system_explicit"


def evaluate(gold, pred, seed):
    scores, summary, changes, delta = {}, {}, [], {}
    for key, rows in pred.items():
        scores[key] = {q: int(e.exact_match(rows[q]["prediction"], r["answer"]))
                       for q, r in gold.items()}
        summary[key] = dict(correct=sum(scores[key].values()),
                            accuracy=mean(scores[key].values()),
                            parse_failures=sum(e.parse_prediction(v["prediction"]) is None for v in rows.values()),
                            mean_tokens=mean(v["input_tokens"] for v in rows.values()))
    pairs = {}
    for role in ("v2", "system"):
        for a,b in [("b3","b3s"),("oracle","b4"),("b3","grid"),("b3","oracle")]:
            pairs[f"{role}_{a}_minus_{b}"] = (role+"_"+a,role+"_"+b)
    for q,r in gold.items():
        d = {k:scores[a][q]-scores[b][q] for k,(a,b) in pairs.items()}
        for role in ("v2","system"):
            d[role+"_format_interaction"] = d[role+"_b3_minus_b3s"]-d[role+"_oracle_minus_b4"]
        for item in ("b3_minus_b3s","oracle_minus_b4","format_interaction"):
            d["prompt_change_"+item] = d["system_"+item]-d["v2_"+item]
        delta[q] = d
    ci = bootstrap_contrasts(gold,delta,5000,seed)
    for name,(a,b) in pairs.items():
        counts = Counter()
        for q,r in gold.items():
            x,y = [pred[k][q]["prediction"] for k in (a,b)]
            u,v = map(e.parse_prediction,(x,y))
            if u is None or v is None:
                counts["pairs_with_parse_failure"] += 1
                changed = x != y
            else:
                changed = Counter(map(e.normalize,u)) != Counter(map(e.normalize,v))
                counts["changed_both_parsed"] += int(changed)
            counts["changed_answers"] += int(changed)
            if changed or delta[q][name]:
                changes.append(dict(id=q,table_id=r["table_id"],contrast=name,question=r["question"],
                                    gold=r["answer"],predictions={a:x,b:y},delta=delta[q][name]))
        ci[name].update(counts,wins=sum(d[name]==1 for d in delta.values()),
                        losses=sum(d[name]==-1 for d in delta.values()))
    return dict(n=len(gold),tables=len({r["table_id"] for r in gold.values()}),
                primary="system_b3_minus_b3s",overall=summary,contrasts=ci,
                seed=seed,bootstrap=5000,baseline_prompt_hash_available=False),changes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","infer","evaluate"])
    parser.add_argument("--max-minutes",type=float,default=30)
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    opt=parser.parse_args()
    def file(s):
        return opt.runs/("pilot100"+s)
    output=file("_system_controls_preds.jsonl")
    lock=file("_system_controls_run.json")
    manifest=file(".jsonl")
    gold=index(manifest)
    prior=read(file("_prompt_run.json"))
    sig=prior["signature"]
    cfg=read(file("_v2_preds.config.json"))
    check(e.digest(manifest)==sig["inputs_manifest"] and e.digest(file("_v2_preds.jsonl"))==sig["baseline"]
          and e.digest(file("_v2_preds.config.json"))==sig["config"],"Original pilot changed")
    check(len(gold)==100 and e.digest(file("_b3b4.jsonl"))==read(file("_b3b4_run.json"))["manifest"]
          and e.digest(file("_b3s.jsonl"))==read(file("_b3s_run.json"))["inputs"],"Check ablation manifests")
    rows={q:dict(r,texts=dict(r["texts"])) for q,r in gold.items()}
    for tag in ("b3b4","b3s"):
        extra=index(file("_"+tag+".jsonl"))
        check(extra.keys()==gold.keys(),"Cohort mismatch")
        for q,r in extra.items():
            check(all(gold[q][k]==r[k] for k in ("question","answer","table_id","depth")),q)
            rows[q]["texts"].update(r["texts"])
    pred={}
    for tag,modes in [("v2",p.OLD),("b3b4",("b3","b4")),("b3s",("b3s",)),("prompt",sig["modes"])]:
        source=file("_"+tag+"_preds.jsonl")
        c=read(source.with_suffix(".config.json"))
        check(all(c[k]==cfg[k] for k in ("model","precision","context","max_new_tokens","seed"))
              and (c.get("tokenizer_commit") or c["revision"])==sig["revision"],"Config mismatch "+tag)
        data=predictions(source,gold,modes)
        for m in modes:
            if tag=="prompt" and not m.endswith("__"+SYS): continue
            key=("system_" if tag=="prompt" else "v2_")+m.split("__")[0]
            pred[key]={q:data[q,m] for q in gold}
    args=SimpleNamespace(manifest=str(manifest),output=str(output),model=cfg["model"],revision=sig["revision"],
        context=cfg["context"],precision=cfg["precision"],seed=cfg["seed"],max_new_tokens=cfg["max_new_tokens"],
        prompt_version="v2",max_minutes=opt.max_minutes)
    signature=dict(runner=e.digest(__file__),engine=e.digest(e.__file__),prompt=e.digest(p.__file__),
        prior=e.digest(file("_prompt_run.json")),sources={t:e.digest(file("_"+t+"_preds.jsonl"))
        for t in ("v2","b3b4","b3s","prompt")},modes=list(NEW),instruction=sig["prompts"]["explicit"])
    if lock.exists():
        check(read(lock)["signature"]==signature,"Inputs or code changed since first run")
    else:
        check(not output.exists() and not output.with_suffix(".config.json").exists(),"Missing run file")

    def ids(tok,row,mode,prompt_version="v2"):
        return p.encode(tok,p.messages(rows[row["id"]],mode+"__"+SYS,sig["prompts"]))

    def select(settings,tok):
        old,new=hashlib.sha256(),hashlib.sha256()
        pairs=[]
        for q,r in rows.items():
            for rep in ("grid","oracle"):
                for cell in p.CELLS:
                    m=rep+"__"+cell
                    seq=p.encode(tok,p.messages(r,m,sig["prompts"]))
                    old.update(json.dumps([q,m,seq]).encode())
            lengths={}
            for m in ALL:
                seq=ids(tok,r,m)
                new.update(json.dumps([q,m,seq]).encode())
                lengths[m]=len(seq)
            check(lengths["b3"]==lengths["b3s"] and lengths["oracle"]==lengths["b4"],"Unmatched lengths "+q)
            check(max(lengths.values())+settings.max_new_tokens<=settings.context,"Context overflow "+q)
            pairs.append((r,{m:lengths[m] for m in NEW}))
        check(old.hexdigest()==prior["inputs"],"Template or token IDs differ from the saved prompt experiment")
        select.digest=new.hexdigest()
        if lock.exists(): check(read(lock)["inputs"]==select.digest,"New inputs changed")
        return pairs,[]

    if opt.action!="evaluate":
        pairs,_=select(args,e.load_tokenizer(args))
        done=predictions(output,gold,NEW,False) if output.exists() else {}
        print("Matched both pairs. Remaining generations:",len(pairs)*3-len(done))
        if opt.action=="check": return
        if not lock.exists(): e.atomic_json(lock,dict(signature=signature,inputs=select.digest))
        if len(done)<3*len(gold):
            saved=e.MODES,e.input_ids,e.selection
            try:
                e.MODES,e.input_ids,e.selection=NEW,ids,select
                e.infer(args)
            finally:
                e.MODES,e.input_ids,e.selection=saved
        if not output.exists() or len(predictions(output,gold,NEW,False))<3*len(gold):
            print("Incomplete. Repeat infer to resume.")
            return
    check(lock.exists(),"Run infer first")
    data=predictions(output,gold,NEW)
    for m in NEW: pred["system_"+m]={q:data[q,m] for q in gold}
    report,changes=evaluate(gold,pred,args.seed)
    e.atomic_json(file("_system_controls_metrics.json"),report)
    e.atomic_json(file("_system_controls_changes.json"),changes)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
