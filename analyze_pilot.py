"""Paired HiTab prompt and hierarchy analysis. Run alongside experiment.py on CPU.

Usage: python analyze_pilot.py [--runs runs] [--prefix pilot100] [--bootstrap 5000]
Uses the project's existing parser and exact match function. All six conditions
must be present for each manifest question. Resampling units are whole tables.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from experiment import atomic_json, digest, exact_match, parse_prediction, read_jsonl

VERSIONS = ("v1", "v2")
MODES = ("grid", "heuristic", "oracle")


def load_runs(folder, prefix):
    manifest = folder / f"{prefix}.jsonl"
    gold = {}
    for record in read_jsonl(manifest):
        q = record["id"]
        if q in gold:
            raise ValueError(f"Duplicate manifest ID {q}")
        gold[q] = record
    if not gold:
        raise ValueError("Empty manifest")
    manifest_hash = digest(manifest)
    predictions, configs = {}, {}
    sources, lengths = {}, {}
    for version in VERSIONS:
        path = folder / f"{prefix}_{version}_preds.jsonl"
        cfg = json.loads(path.with_suffix(".config.json").read_text(encoding="utf-8"))
        if cfg["manifest_sha256"] != manifest_hash:
            raise ValueError(f"{path} was generated from a different manifest")
        recorded = cfg.get("prompt_version")
        if recorded in (None, ""):
            sources[version] = "filename"
            print(f"Warning: missing prompt_version. Assuming {version} from {path.name}.",
                  file=sys.stderr)
        elif recorded == version:
            sources[version] = "config"
        else:
            raise ValueError(f"Unexpected prompt version in {path.with_suffix('.config.json')}")
        configs[version] = cfg
        for row in read_jsonl(path):
            q, mode = row["id"], row["mode"]
            key = version, q, mode
            if q not in gold or mode not in MODES or key in predictions:
                raise ValueError(f"Unknown or duplicate prediction {key}")
            if row["table_id"] != gold[q]["table_id"]:
                raise ValueError(f"Wrong table for {key}")
            if not isinstance(row["prediction"], str):
                raise ValueError(f"Expected raw prediction text for {key}")
            predictions[key] = row["prediction"]
            if isinstance(row.get("input_tokens"), int):
                lengths[key] = row["input_tokens"]

    for key in ("model", "revision", "precision", "context", "max_new_tokens",
                "seed", "code_sha256", "tokenizer_commit"):
        if key in ("tokenizer_commit", "code_sha256") and any(
                not configs[v].get(key) for v in VERSIONS):
            print(f"Warning: cannot verify {key} across runs.", file=sys.stderr)
            continue
        if configs["v1"][key] != configs["v2"][key]:
            raise ValueError(f"Cannot pair runs with different {key} settings")
    hashes = [configs[v].get("prompt_sha256") for v in VERSIONS]
    if hashes[0] and hashes[0] == hashes[1]:
        raise ValueError("V1 and V2 have identical prompt hashes")
    missing = [(v, q, m) for v in VERSIONS for q in gold for m in MODES
               if (v, q, m) not in predictions]
    if missing:
        raise ValueError(f"Missing {len(missing)} predictions. First missing entries {missing[:3]}")
    deltas = [lengths["v2", q, m] - lengths["v1", q, m]
              for q in gold for m in MODES
              if all((v, q, m) in lengths for v in VERSIONS)]
    audit = {"prompt_version_source": sources,
             "token_pairs_checked": len(deltas),
             "mean_input_tokens_v2_minus_v1": round(sum(deltas)/len(deltas), 3) if deltas else None}
    if "filename" in sources.values() and deltas and sum(deltas) <= 0:
        print("Warning: V2 is not longer on average. Check the prompt labels before interpreting results.",
              file=sys.stderr)
    return gold, predictions, audit


def bootstrap_contrasts(gold, effects, repetitions, seed):
    """Use identical resampled table indices for every contrast in each draw."""
    tables = defaultdict(list)
    for q, row in gold.items():
        tables[row["table_id"]].append(q)
    names = list(next(iter(effects.values())))
    groups = list(tables.values())
    counts = [len(group) for group in groups]
    sums = {name: [sum(effects[q][name] for q in group) for group in groups]
            for name in names}
    rng = random.Random(seed)
    samples = {name: [] for name in names}
    for _ in range(repetitions):
        draw = rng.choices(range(len(groups)), k=len(groups))
        n = sum(counts[i] for i in draw)
        for name in names:
            totals = sums[name]
            samples[name].append(100 * sum(totals[i] for i in draw) / n)
    result = {}
    for name in names:
        ordered = sorted(samples[name])
        result[name] = {
            "effect_pp": round(100 * sum(sums[name]) / len(gold), 3),
            "ci95_pp": [round(ordered[int(p * (repetitions - 1))], 3)
                        for p in (0.025, 0.975)] if len(groups) > 1 else None,
        }
    return result


def analyze(gold, raw, repetitions, seed):
    statuses = {}
    correct = {}
    for key, text in raw.items():
        answer = gold[key[1]]["answer"]
        ok = exact_match(text, answer)
        correct[key] = int(ok)
        statuses[key] = ("correct" if ok else
                         "parse_failure" if parse_prediction(text) is None else "incorrect")

    effects = {}
    transitions = {m: Counter() for m in MODES}
    outcomes = {m: dict.fromkeys(("rescued", "harmed", "both_correct", "both_incorrect"), 0)
                for m in ("heuristic", "oracle")}
    disagreements = []
    for q, record in gold.items():
        changes = {}
        for mode in MODES:
            a, b = ("v1", q, mode), ("v2", q, mode)
            changes[mode] = correct[b] - correct[a]
            transitions[mode][f"{statuses[a]} -> {statuses[b]}"] += 1
        effects[q] = {f"prompt_effect_{m}": changes[m] for m in MODES}
        for a, b in (("heuristic", "grid"), ("oracle", "grid"), ("oracle", "heuristic")):
            effects[q][f"interaction_{a}_{b}"] = changes[a] - changes[b]

        grid = ("v2", q, "grid")
        for mode in outcomes:
            other = ("v2", q, mode)
            outcome = {(1, 0): "harmed", (0, 1): "rescued",
                       (1, 1): "both_correct", (0, 0): "both_incorrect"}[
                           correct[grid], correct[other]]
            outcomes[mode][outcome] += 1
            if outcome in ("rescued", "harmed"):
                disagreements.append({
                    "id": q, "table_id": record["table_id"], "depth": record["depth"],
                    "mode": mode, "outcome": outcome, "question": record["question"],
                    "gold": record["answer"], "grid_prediction": raw[grid],
                    "structural_prediction": raw[other],
                    "grid_status": statuses[grid], "structural_status": statuses[other],
                    "path_quality": record.get("path_quality"),
                })

    overall = {}
    for v in VERSIONS:
        overall[v] = {}
        for m in MODES:
            counts = Counter(statuses[v, q, m] for q in gold)
            overall[v][m] = {"accuracy": counts["correct"] / len(gold),
                             "parse_failures": counts["parse_failure"]}
    return {
        "paired_questions": len(gold),
        "unique_tables": len({r["table_id"] for r in gold.values()}),
        "bootstrap": repetitions, "seed": seed,
        "overall": overall,
        "contrasts": bootstrap_contrasts(gold, effects, repetitions, seed),
        "prompt_transitions": transitions, "structural_effects_v2": outcomes,
    }, disagreements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--prefix", default="pilot100")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    try:
        gold, raw, audit = load_runs(args.runs, args.prefix)
        report, examples = analyze(gold, raw, args.bootstrap, args.seed)
        report["run_audit"] = audit
        atomic_json(args.runs / f"{args.prefix}_disagreements.json", examples)
        atomic_json(args.runs / f"{args.prefix}_factorial.json", report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Check the pilot files and configuration. {exc}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
