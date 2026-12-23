"""B3/B4 paired pilot. Reuse experiment.py's inference loop, parser and resume support."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import experiment as e
from analyze_pilot import bootstrap_contrasts

NEW = ("b3", "b4")
OLD = ("grid", "heuristic", "oracle")
PAIRS = (("oracle","b4"), ("b3","oracle"), ("b3","grid"), ("b4","grid"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def index(path):
    rows = list(e.read_jsonl(path))
    data = {r["id"]: r for r in rows}
    check(data and len(rows) == len(data), f"Empty or duplicate IDs in {path}")
    return data


def predictions(path, gold, modes, complete=True):
    out = {}
    for r in e.read_jsonl(path):
        q, m = r["id"], r["mode"]
        check(q in gold and m in modes and (q,m) not in out, f"Unexpected prediction {q}/{m}")
        check(r["table_id"] == gold[q]["table_id"], f"Wrong table for {q}")
        out[q,m] = r
    if complete:
        check(len(out) == len(gold)*len(modes), f"Incomplete {path}. Resume with infer.")
    return out


def evaluate(gold, pred, seed):
    scores, parsed = {}, {}
    for key, rec in pred.items():
        scores[key] = int(e.exact_match(rec["prediction"], gold[key[0]]["answer"]))
        parsed[key] = e.parse_prediction(rec["prediction"])

    def answers(key):
        vals = parsed[key]
        if vals is None:
            return ("invalid", pred[key]["prediction"])
        return Counter(map(e.normalize, vals))

    def summary(ids):
        return {m: dict(correct=sum(scores[q,m] for q in ids),
                        accuracy=mean(scores[q,m] for q in ids),
                        parse_failures=sum(parsed[q,m] is None for q in ids),
                        mean_input_tokens=round(mean(pred[q,m]["input_tokens"] for q in ids), 2))
                for m in OLD + NEW}

    delta = {q: {f"{a}_minus_{b}": scores[q,a]-scores[q,b] for a,b in PAIRS} for q in gold}
    ci = bootstrap_contrasts(gold, delta, 5000, seed)
    changes = []
    for a,b in PAIRS:
        name = f"{a}_minus_{b}"
        changed = [q for q in gold if answers((q,a)) != answers((q,b))]
        ci[name].update(wins=sum(d[name]==1 for d in delta.values()),
                        losses=sum(d[name]==-1 for d in delta.values()),
                        changed_answers=len(changed))
        for q in changed:
            changes.append(dict(id=q, table_id=gold[q]["table_id"], contrast=name,
                                question=gold[q]["question"], gold=gold[q]["answer"],
                                delta=delta[q][name], predictions={m:pred[q,m]["prediction"] for m in (a,b)}))
    depths = sorted({r["depth"] for r in gold.values()})
    report = dict(n=len(gold), tables=len({r["table_id"] for r in gold.values()}),
                  overall=summary(gold), contrasts=ci, bootstrap=5000, seed=seed,
                  by_depth={d:summary([q for q in gold if gold[q]["depth"]==d]) for d in depths})
    return report, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check","infer","evaluate"])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--max-minutes", type=float, default=30)
    opt = parser.parse_args()
    root = opt.runs
    original = root/"pilot100.jsonl"
    base = root/"pilot100_v2_preds.jsonl"
    manifest = root/"pilot100_b3b4.jsonl"
    output = root/"pilot100_b3b4_preds.jsonl"
    pre = read(root/"pilot100_b3b4_preflight.json")
    cfg = read(base.with_suffix(".config.json"))
    check(e.digest(original)==pre["original_manifest_sha256"]==cfg["manifest_sha256"], "Baseline manifest changed")
    check(e.digest(manifest)==pre["manifest_sha256"], "Ablation manifest changed")
    check(cfg.get("prompt_version") in (None,"v2"), "Expected V2 baseline")
    check(cfg["seed"]==pre["seed"] and cfg["model"]==pre["model"] and
          (cfg.get("tokenizer_commit") or cfg["revision"])==pre["revision"], "Preflight config mismatch")
    ph = hashlib.sha256(e.PROMPTS["v2"].encode()).hexdigest()
    check(ph==pre["prompt_sha256"] and cfg.get("prompt_sha256") in (None,ph), "V2 prompt changed")
    if not cfg.get("prompt_sha256"):
        print("Baseline prompt hash unavailable. Using V2 from the verified preflight.")
    allrows, gold = index(original), index(manifest)
    check(len(gold)==pre["eligible"], "Eligibility count changed")
    for q,r in gold.items():
        check(all(r[k]==allrows[q][k] for k in ("table_id","answer","question","depth")), f"Misaligned ID {q}")
    old = predictions(base, allrows, OLD)
    pred = {k:v for k,v in old.items() if k[0] in gold}
    args = SimpleNamespace(manifest=str(manifest), output=str(output), model=cfg["model"],
        revision=pre["revision"], prompt_version="v2", context=cfg["context"],
        max_new_tokens=cfg["max_new_tokens"], precision=cfg["precision"], seed=cfg["seed"],
        max_minutes=opt.max_minutes)
    lock = root/"pilot100_b3b4_run.json"
    signature = dict(manifest=e.digest(manifest), baseline=e.digest(base), prompt_sha256=ph,
                     runner=e.digest(__file__), experiment=e.digest(e.__file__),
                     settings={k:v for k,v in vars(args).items() if k not in ("max_minutes","manifest","output")})
    if lock.exists():
        check(read(lock)==signature, "Run settings or files changed since inference. Keep runs separate.")
    else:
        check(not output.exists() and not output.with_suffix(".config.json").exists(), "Missing B3/B4 run metadata")
    print(f"{len(gold)} questions, {len(gold)*2} new predictions total. Precision {args.precision}.")

    def select_v2(settings, tokenizer):
        pairs = []
        for q,row in gold.items():
            lengths = {m:len(e.input_ids(tokenizer,row,m,"v2")) for m in NEW}
            check(lengths["b4"]==pred[q,"oracle"]["input_tokens"], f"B4 length mismatch for {q}")
            check(max(lengths.values())+settings.max_new_tokens<=settings.context, f"Context overflow for {q}")
            pairs.append((row,lengths))
        return pairs, []

    if opt.action=="check":
        select_v2(args,e.load_tokenizer(args))
        print("CPU input checks passed.")
        return
    if opt.action=="infer":
        if not lock.exists():
            e.atomic_json(lock,signature)
        # Limit changes to this process. Only the V2 ablation texts enter the model.
        original_modes, original_selection = e.MODES, e.selection
        try:
            e.MODES, e.selection = NEW, select_v2
            e.infer(args)
        finally:
            e.MODES, e.selection = original_modes, original_selection
        if not output.exists() or len(predictions(output,gold,NEW,False)) < len(gold)*2:
            print("Incomplete. Repeat the same infer command to resume.")
            return
    run = read(output.with_suffix(".config.json"))
    check(run["manifest_sha256"]==pre["manifest_sha256"] and list(run["modes"])==list(NEW),
          "Unexpected inference config")
    pred.update(predictions(output,gold,NEW))
    report,changes = evaluate(gold,pred,args.seed)
    report["baseline_prompt_hash_available"] = bool(cfg.get("prompt_sha256"))
    e.atomic_json(root/"pilot100_b3b4_metrics.json",report)
    e.atomic_json(root/"pilot100_b3b4_changes.json",changes)
    print(json.dumps({k:v for k,v in report.items() if k!="by_depth"},indent=2))


if __name__=="__main__":
    main()
