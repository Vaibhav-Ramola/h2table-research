"""Test compact paths using exactly the B4 permutation. Only one new prediction per question."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import experiment as e
import run_ablations as ab
from run_ablations import check, read, index, predictions
from prepare_ablations import variants
from analyze_pilot import bootstrap_contrasts

MODE = "b3s"


def build(original, previous, seed):
    data = {}
    for q, row in previous.items():
        src = original[q]
        check(all(row[k] == src[k] for k in ("question", "answer", "table_id", "depth")), f"Misaligned {q}")
        expected, _ = variants(src, seed)
        check(expected == row["texts"], f"Cannot reproduce original B3/B4 for {q}")
        # Reuse compact serialization on already shuffled paths. Discard the extra shuffle.
        shuffled = dict(src, texts=dict(grid=src["texts"]["grid"], oracle=expected["b4"]))
        compact = variants(shuffled, seed)[0]["b3"]
        data[q] = dict(row, texts={MODE: compact})
    return data


def summarize(rows, pred, seed):
    settings = ab.NEW, ab.PAIRS
    try:
        ab.NEW = ("b3", "b4", MODE)
        ab.PAIRS = (("b3", MODE), ("oracle", "b4"), (MODE, "b4"), (MODE, "grid"))
        report, changes = ab.evaluate(rows, pred, seed)
    finally:
        ab.NEW, ab.PAIRS = settings
    effects = {}
    for q, r in rows.items():
        def score(m):
            return int(e.exact_match(pred[q,m]["prediction"], r["answer"]))
        effects[q] = {"interaction": (score("b3")-score(MODE))-(score("oracle")-score("b4"))}
    report["compact_minus_full_assignment_effect"] = bootstrap_contrasts(rows,effects,5000,seed)["interaction"]
    report["baseline_prompt_hash_available"] = False
    return report, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check","infer","evaluate"])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--max-minutes", type=float, default=30)
    opt = parser.parse_args()
    root = opt.runs
    base = root/"pilot100_v2_preds.jsonl"
    prior = root/"pilot100_b3b4_preds.jsonl"
    original = root/"pilot100.jsonl"
    old_manifest = root/"pilot100_b3b4.jsonl"
    new_manifest = root/"pilot100_b3s.jsonl"
    output = root/"pilot100_b3s_preds.jsonl"
    lock = root/"pilot100_b3s_run.json"
    cfg = read(prior.with_suffix(".config.json"))
    meta = read(root/"pilot100_b3b4_run.json")
    baseline = read(base.with_suffix(".config.json"))
    check(e.digest(original)==baseline["manifest_sha256"] and e.digest(base)==meta["baseline"],"Changed baseline")
    check(e.digest(old_manifest)==cfg["manifest_sha256"]==meta["manifest"],"Changed B3/B4 manifest")
    check(hashlib.sha256(e.PROMPTS["v2"].encode()).hexdigest()==meta["prompt_sha256"],"Changed V2 prompt")
    check(meta["experiment"]==e.digest(e.__file__), "Use experiment.py from the B3/B4 run")
    for k in ("seed","precision","model","revision","context","max_new_tokens"):
        check(cfg[k]==meta["settings"][k], f"B3/B4 config mismatch for {k}")
    src, prev = index(original), index(old_manifest)
    rows = build(src,prev,cfg["seed"])
    pred = {k:v for k,v in predictions(base,src,ab.OLD).items() if k[0] in rows}
    pred.update(predictions(prior,prev,("b3","b4")))
    if new_manifest.exists():
        check(index(new_manifest)==rows, "Existing compact shuffled inputs differ")
    else:
        e.atomic_jsonl(new_manifest, rows.values())
    sig = dict(inputs=e.digest(new_manifest), previous=e.digest(prior), config=e.digest(prior.with_suffix(".config.json")),
               metadata=e.digest(root/"pilot100_b3b4_run.json"), runner=e.digest(__file__))
    if lock.exists():
        check(read(lock)==sig, "B3S run settings changed")
    else:
        check(not output.exists() and not output.with_suffix(".config.json").exists(),"Missing B3S run metadata")
    args = SimpleNamespace(**meta["settings"],manifest=str(new_manifest),output=str(output),max_minutes=opt.max_minutes)
    check(args.prompt_version=="v2","Expected V2")
    recovered = sum(e.exact_match(pred[q,"grid"]["prediction"],r["answer"]) and
                    not e.exact_match(pred[q,"oracle"]["prediction"],r["answer"]) and
                    e.exact_match(pred[q,"b3"]["prediction"],r["answer"]) for q,r in rows.items())
    print(f"B3 recovered {recovered} of the grid-correct, oracle-wrong cases.")
    def select(settings, tok):
        pairs = []
        for q,r in rows.items():
            size = len(e.input_ids(tok,r,MODE,"v2"))
            check(size == pred[q,"b3"]["input_tokens"], f"Unmatched token length for {q}")
            check(size + settings.max_new_tokens <= settings.context, f"Context overflow for {q}")
            pairs.append((r,{MODE:size}))
        print(f"Matched B3 lengths on all {len(rows)} questions.")
        return pairs, []
    if opt.action=="check":
        select(args,e.load_tokenizer(args))
        return
    if opt.action=="infer":
        if not lock.exists():
            e.atomic_json(lock,sig)
        original_settings = e.MODES,e.selection
        try:
            e.MODES,e.selection = (MODE,),select
            e.infer(args)
        finally:
            e.MODES,e.selection = original_settings
        if not output.exists() or len(predictions(output,rows,(MODE,),False))<len(rows):
            print("Incomplete. Repeat the infer command to resume.")
            return
    result = read(output.with_suffix(".config.json"))
    check(result["manifest_sha256"]==sig["inputs"] and list(result["modes"])==[MODE],"Wrong B3S config")
    pred.update(predictions(output,rows,(MODE,)))
    report, changes = summarize(rows,pred,cfg["seed"])
    report["baseline_prompt_hash_available"] = bool(baseline.get("prompt_sha256"))
    report["b3_recovered_grid_correct_oracle_wrong"] = recovered
    e.atomic_json(root/"pilot100_b3s_metrics.json",report)
    e.atomic_json(root/"pilot100_b3s_changes.json",changes)
    print(json.dumps({k:v for k,v in report.items() if k!="by_depth"},indent=2))


if __name__ == "__main__":
    main()
