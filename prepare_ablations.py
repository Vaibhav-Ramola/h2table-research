"""CPU-only B3/B4 preparation. Run next to the pilot's experiment.py."""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import experiment as e


def variants(row, seed):
    grid, oracle = (row["texts"][k] for k in ("grid", "oracle"))
    if not oracle.startswith(grid):
        raise ValueError("Oracle does not begin with the original grid")
    prefix, payload = oracle.rsplit("\n", 1)
    paths = json.loads(payload)
    if set(paths) != {"rows", "columns"} or e.compact(paths) != payload:
        raise ValueError("Unexpected oracle serialization. Check experiment.py")
    compact = ["Header paths outermost to innermost. rNcM means grid row N, column M."]
    shuffled = {}
    changed = total = 0
    for axis, mapping in paths.items():
        compact.append(axis + ":")
        for key, path in mapping.items():
            refs = []
            for r, c, label in path:
                refs.append(f"r{r}c{c}")
            compact.append(str(key) + "=" + (">".join(refs) or "[]"))
        keys = [k for k in mapping if mapping[k]]
        total += len(keys)
        rng = random.Random(f"{seed}/{row['table_id']}/{axis}")
        rng.shuffle(keys)
        moved = mapping.copy()
        # One cycle prevents fixed positions. Identical paths may still coincide.
        for dst, src in zip(keys, keys[1:] + keys[:1]):
            moved[dst] = mapping[src]
            changed += int(mapping[src] != mapping[dst])
        shuffled[axis] = moved
    return {"b3": grid + "\n" + "\n".join(compact),
            "b4": prefix + "\n" + e.compact(shuffled)}, (changed, total)


def cell_hits(row, values):
    grid = row["texts"]["grid"].rsplit("\nGrid (zero-based row and column indices):\n", 1)[1]
    cells = []
    for line in grid.splitlines():
        if line.startswith("Header bands:"):
            break
        index, data = line.split(": ", 1)
        for col, val in enumerate(json.loads(data)):
            cells.append((index + "c" + str(col), e.normalize(val)))
    return [{"value": str(v), "matches": [loc for loc, val in cells if val == e.normalize(v)]}
            for v in values]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--audit-only", action="store_true")
    folder = parser.parse_args()
    root = folder.runs
    manifest = root / "pilot100.jsonl"
    rows = list(e.read_jsonl(manifest))
    gold = {r["id"]: r for r in rows}
    if len(gold) != len(rows) or not rows:
        raise ValueError("Empty or duplicate manifest IDs")
    cfg = json.loads((root / "pilot100_v2_preds.config.json").read_text())
    if cfg["manifest_sha256"] != e.digest(manifest) or cfg.get("prompt_version") not in (None, "v2"):
        raise ValueError("Wrong manifest or prompt")
    pred = {}
    for rec in e.read_jsonl(root / "pilot100_v2_preds.jsonl"):
        key = rec["id"], rec["mode"]
        if key in pred or gold[key[0]]["table_id"] != rec["table_id"]:
            raise ValueError(f"Duplicate or mismatched prediction {key}")
        pred[key] = rec
    audit, prepared, counts = [], [], {}
    for row in rows:
        q = row["id"]
        values = row["answer"] if isinstance(row["answer"], list) else [row["answer"]]
        raw = {m: pred[q,m]["prediction"] for m in ("grid", "oracle", "heuristic")}
        correct = {m: e.exact_match(v, values) for m, v in raw.items()}
        if len(set(correct.values())) > 1:
            audit.append({"id": q, "table_id": row["table_id"], "question": row["question"],
                          "gold_hits": cell_hits(row, values), "correct": correct, "raw": raw,
                          "prediction_hits": {m: cell_hits(row, e.parse_prediction(v) or [])
                                              for m, v in raw.items()}})
        texts, stats = variants(row, cfg["seed"])
        counts[row["table_id"]] = stats
        prepared.append({**row, "texts": texts})
    e.atomic_json(root / "pilot100_cell_audit.json", audit)
    print(f"Questions with different correctness: {len(audit)}. See pilot100_cell_audit.json")
    if folder.audit_only:
        return
    if not hasattr(e, "PROMPTS") or "v2" not in e.PROMPTS:
        raise ValueError("Use the VM's two-prompt version of experiment.py")
    prompt_hash = hashlib.sha256(e.PROMPTS["v2"].encode()).hexdigest()
    if cfg.get("prompt_sha256") and cfg["prompt_sha256"] != prompt_hash:
        raise ValueError("V2 prompt hash mismatch")
    revision = cfg.get("tokenizer_commit") or cfg["revision"]
    tok = e.load_tokenizer(SimpleNamespace(model=cfg["model"], revision=revision))
    lengths, excluded, eligible = [], [], []
    for row, new in zip(rows, prepared):
        q = row["id"]
        lens = {}
        for mode in ("grid", "oracle", "b3", "b4"):
            source = new if mode.startswith("b") else row
            lens[mode] = len(e.input_ids(tok, source, mode, "v2"))
            if source is row and lens[mode] != pred[q, mode]["input_tokens"]:
                raise ValueError(f"Baseline token mismatch for {q}/{mode}. Check V2 and tokenizer.")
        if max(lens.values()) + cfg["max_new_tokens"] > cfg["context"]:
            excluded.append({"id": q, "lengths": lens})
        else:
            eligible.append(new)
            lengths.append(lens)
    if not eligible:
        raise ValueError("No questions fit all conditions")
    out = root / "pilot100_b3b4.jsonl"
    e.atomic_jsonl(out, eligible)
    subset = {r["table_id"] for r in eligible}
    report = dict(eligible=len(eligible), excluded=excluded, tables=len(subset),
                  depth_counts=dict(Counter(r["depth"] for r in eligible)),
                  mean_tokens={m: round(mean(l[m] for l in lengths), 2) for m in lengths[0]},
                  b4_max_absolute_token_change=max(abs(l["b4"]-l["oracle"]) for l in lengths),
                  b4_changed_paths=sum(counts[t][0] for t in subset),
                  b4_nonempty_paths=sum(counts[t][1] for t in subset),
                  b4_unchanged_tables=sorted(t for t in subset if not counts[t][0]),
                  model=cfg["model"], revision=revision, seed=cfg["seed"],
                  prompt_sha256=prompt_hash, baseline_prompt_hash_available=bool(cfg.get("prompt_sha256")),
                  original_manifest_sha256=e.digest(manifest), manifest_sha256=e.digest(out))
    e.atomic_json(root / "pilot100_b3b4_preflight.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
