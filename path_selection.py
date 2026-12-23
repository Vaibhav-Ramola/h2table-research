"""Compare lexical and random compact path subsets. Run check, infer, or evaluate from the project root."""
import argparse, math, random, re
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import experiment as e
import prompt_ablation as p
from run_ablations import check, read, index, predictions, bootstrap_contrasts

NEW = ("selected", "random")
ALL = ("grid", "oracle", "b3") + NEW
SYS = "system_explicit"



STOP=set("a an the what which is are of to for in how many much at by from and was were did does do on with or as that".split())

def words(text):
    return set(re.findall(r"[^\W_]+",str(text).casefold()))-STOP

def subset(row,seed):
    paths=json.loads(row["texts"]["oracle"].rsplit("\n",1)[1])
    question=words(row["question"])
    lines={m:["Header paths outermost to innermost. rNcM means grid row N, column M."] for m in NEW}
    audit={}
    for axis,mapping in paths.items():
        terms={k:words(" ".join(str(cell[2]) for cell in path)) for k,path in mapping.items() if path}
        freq=Counter(t for ts in terms.values() for t in ts)
        score={k:sum(1+math.log((len(terms)+1)/(freq[t]+1)) for t in sorted(ts & question))
               / math.sqrt(max(1,len(ts))) for k,ts in terms.items()}
        keys=list(terms)
        random.Random(f"{seed}/{row['table_id']}/{axis}").shuffle(keys)
        # Shared tie order makes zero-signal axes identical in both arms.
        picks={"random":keys[:3],"selected":sorted(keys,key=score.get,reverse=True)[:3]}
        audit[axis]=dict(**picks,available=len(keys),positive=sum(v>0 for v in score.values()))
        for m in NEW:
            lines[m].append(axis+":")
            for key,path in mapping.items():
                if key in picks[m]:
                    lines[m].append(str(key)+"="+">".join(f"r{r}c{c}" for r,c,_ in path))
    texts={m:row["texts"]["grid"]+"\n"+"\n".join(lines[m]) for m in NEW}
    return texts, audit

def evaluate(gold, pred, seed):
    scores, summary, changes, delta = {}, {}, [], {}
    for key, rows in pred.items():
        scores[key] = {q: int(e.exact_match(rows[q]["prediction"], r["answer"]))
                       for q, r in gold.items()}
        summary[key] = dict(correct=sum(scores[key].values()),
                            accuracy=mean(scores[key].values()),
                            parse_failures=sum(e.parse_prediction(v["prediction"]) is None for v in rows.values()),
                            mean_tokens=mean(v["input_tokens"] for v in rows.values()))
    pairs = {"selected_minus_"+m:("system_selected","system_"+m) for m in ("random","grid","b3")}
    pairs["random_minus_b3"]=("system_random","system_b3")
    for q in gold:
        delta[q]={k:scores[a][q]-scores[b][q] for k,(a,b) in pairs.items()}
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
                primary="selected_minus_random",overall=summary,contrasts=ci,
                seed=seed,bootstrap=5000,selection="up to three nonempty paths per axis"),changes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["check","infer","evaluate"])
    parser.add_argument("--max-minutes",type=float,default=30)
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    opt=parser.parse_args()
    def file(s):
        return opt.runs/("pilot100"+s)
    output=file("_selection_preds.jsonl")
    lock=file("_selection_run.json")
    manifest=file(".jsonl")
    gold=index(manifest)
    prior=read(file("_prompt_run.json"))
    sig=prior["signature"]
    cfg=read(file("_v2_preds.config.json"))
    check(e.digest(manifest)==sig["inputs_manifest"] and e.digest(file("_v2_preds.jsonl"))==sig["baseline"]
          and e.digest(file("_v2_preds.config.json"))==sig["config"],"Original pilot changed")
    check(len(gold)==100,"Expected 100 questions")
    rows={}
    audit={}
    full=index(file("_b3b4.jsonl"))
    saved=read(file("_system_controls_run.json"))
    check(saved["signature"]["prior"]==e.digest(file("_prompt_run.json")),"Prompt run changed")
    check(e.digest(file("_b3b4.jsonl"))==read(file("_b3b4_run.json"))["manifest"],"B3 changed")
    for q,row in gold.items():
        texts,detail=subset(row,cfg["seed"])
        audit[q]=dict(paths=detail,different=texts["selected"]!=texts["random"])
        rows[q]=dict(row,texts=dict(row["texts"],b3=full[q]["texts"]["b3"],**texts))
    print("Distinct subset pairs:",sum(v["different"] for v in audit.values()),"of",len(gold))
    pred={}
    system=predictions(file("_system_controls_preds.jsonl"),gold,("b3","b3s","b4"))
    prior_preds=predictions(file("_prompt_preds.jsonl"),gold,sig["modes"])
    pred["system_b3"]={q:system[q,"b3"] for q in gold}
    for m in ("grid","oracle"):
        pred["system_"+m]={q:prior_preds[q,m+"__"+SYS] for q in gold}
    args=SimpleNamespace(manifest=str(manifest),output=str(output),model=cfg["model"],revision=sig["revision"],
        context=cfg["context"],precision=cfg["precision"],seed=cfg["seed"],max_new_tokens=cfg["max_new_tokens"],
        prompt_version="v2",max_minutes=opt.max_minutes)
    signature=dict(runner=e.digest(__file__),engine=e.digest(e.__file__),prompt=e.digest(p.__file__),
        prior=e.digest(file("_prompt_run.json")),sources={t:e.digest(file("_"+t+"_preds.jsonl"))
        for t in ("system_controls","prompt")},modes=list(NEW),instruction=sig["prompts"]["explicit"])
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
            for m in ("grid","oracle","b3"):
                check(lengths[m]==pred["system_"+m][q]["input_tokens"],"Baseline length changed "+q)
            audit[q]["tokens"]=lengths
            check(max(lengths.values())+settings.max_new_tokens<=settings.context,"Context overflow "+q)
            pairs.append((r,{m:lengths[m] for m in NEW}))
        check(old.hexdigest()==prior["inputs"],"Template or token IDs differ from the saved prompt experiment")
        select.digest=new.hexdigest()
        if lock.exists(): check(read(lock)["inputs"]==select.digest,"New inputs changed")
        return pairs,[]

    if opt.action!="evaluate":
        pairs,_=select(args,e.load_tokenizer(args))
        done=predictions(output,gold,NEW,False) if output.exists() else {}
        e.atomic_json(file("_selection_audit.json"),audit)
        gaps=[v["tokens"]["selected"]-v["tokens"]["random"] for v in audit.values()]
        print("Mean signed and absolute token gaps:",mean(gaps),mean(map(abs,gaps)))
        print("Remaining generations:",len(pairs)*2-len(done))
        if opt.action=="check": return
        if not lock.exists(): e.atomic_json(lock,dict(signature=signature,inputs=select.digest))
        if len(done)<2*len(gold):
            saved=e.MODES,e.input_ids,e.selection
            try:
                e.MODES,e.input_ids,e.selection=NEW,ids,select
                e.infer(args)
            finally:
                e.MODES,e.input_ids,e.selection=saved
        if not output.exists() or len(predictions(output,gold,NEW,False))<2*len(gold):
            print("Incomplete. Repeat infer to resume.")
            return
    check(lock.exists(),"Run infer first")
    data=predictions(output,gold,NEW)
    for m in NEW: pred["system_"+m]={q:data[q,m] for q in gold}
    report,changes=evaluate(gold,pred,args.seed)
    report["distinct_inputs"]=sum(v["different"] for v in audit.values())
    report["mean_absolute_token_gap"]=mean(abs(data[q,"selected"]["input_tokens"]-data[q,"random"]["input_tokens"]) for q in gold)
    e.atomic_json(file("_selection_metrics.json"),report)
    e.atomic_json(file("_selection_changes.json"),changes)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
