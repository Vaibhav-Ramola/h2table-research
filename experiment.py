"""CPU-first paired HiTab hierarchy pilot; GPU needed only for inference."""
from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
import os
import random
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

MODES = ("grid", "heuristic", "oracle")
PROMPTS = {
    "v1": (
        "Answer the question using only the supplied table. "
        "Use the table header context, including any supplied row or column paths. "
        "Return only a JSON array of the answer values, with no explanation. "
        "Preserve units or percentages when the question requires them."
    ),
    "v2": (
        "Answer the question using only the supplied table. "
        "Use any supplied row and column header paths "
        "to identify the relevant data cells. "
        "Perform arithmetic when the question requires it. "
        "Return only the answer values as a flat JSON array. "
        "Every array element must be a number or a string. "
        "Do not use nested arrays, dictionaries, Markdown, "
        "or explanations. "
        "If the question requests one value, return exactly "
        "one value rather than all related table values. "
        "Valid output examples: "
        '[42.5], ["example"], ["red", "blue"].'
    ),
}

def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON") from exc

def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)

def atomic_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(compact(row) + "\n")
    tmp.replace(path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def label(x):
    return "" if x is None else str(x).strip()

def table_grid(table, repairs=None):
    texts = table["texts"]

    if not texts or not any(texts):
        raise ValueError("Empty table")

    height = len(texts)
    width = max(map(len, texts))

    # Rectangular representation.
    matrix = [
        [label(c) for c in row]
        + [""] * (width - len(row))
        for row in texts
    ]

    anchors = {
        (r, c): (r, c)
        for r in range(height)
        for c in range(width)
    }

    for m in table.get("merged_regions", []):
        r0 = m["first_row"]
        r1 = m["last_row"]
        c0 = m["first_column"]
        c1 = m["last_column"]

        # Reject malformed coordinates.
        if r0 < 0 or c0 < 0 or r1 < r0 or c1 < c0:
            raise ValueError(
                f"Malformed merge coordinates: {m}"
            )

        # The starting cell must be inside the matrix.
        if r0 >= height or c0 >= width:
            raise ValueError(
                f"Merge anchor outside table: {m}"
            )

        clipped_r1 = min(r1, height - 1)
        clipped_c1 = min(c1, width - 1)

        # Detect and record repairs.
        if clipped_r1 != r1 or clipped_c1 != c1:
            if c0 >= len(texts[r0]):
                raise ValueError(
                    f"Overflowing merge has no source cell: {m}"
                )

            if repairs is not None:
                repairs.append({
                    "original": dict(m),
                    "clipped": {
                        "first_row": r0,
                        "last_row": clipped_r1,
                        "first_column": c0,
                        "last_column": clipped_c1
                    },
                    "table_shape": [height, width]
                })

        # Fill the valid portion of the merged region.
        anchor_value = matrix[r0][c0]

        for r in range(r0, clipped_r1 + 1):
            for c in range(c0, clipped_c1 + 1):
                anchors[r, c] = (r0, c0)
                matrix[r][c] = anchor_value

    return matrix, anchors

def header_paths(table, matrix, anchors, source):
    """One path per data row/column. Path elements are original cell coordinates."""
    h = int(table["top_header_rows_num"])
    w = int(table["left_header_columns_num"])
    if not 0 <= h < len(matrix) or not 0 <= w < len(matrix[0]):
        raise ValueError("Invalid header bands")
    def axis(top):
        positions = range(w, len(matrix[0])) if top else range(h, len(matrix))
        paths = {p: [] for p in positions}
        if source == "heuristic":
            # Only the known header bands, grid and merged-cell metadata; no tree traversal.
            for p in positions:
                coords = [(r,p) for r in range(h)] if top else [(p,c) for c in range(w)]
                for r,c in coords:
                    a = anchors[r,c]
                    if matrix[r][c] and a not in paths[p]:
                        paths[p].append(a)
        elif source == "oracle":
            root = table["top_root" if top else "left_root"]
            # Parent nodes can themselves identify a data row (e.g. aggregate rows).
            covered = collections.defaultdict(set)
            for (r,c),a in anchors.items():
                covered[a].add(c if top else r)
            def walk(node, prefix):
                r,c = node.get("row_index", -1),node.get("column_index", -1)
                path = prefix
                if 0 <= r < len(matrix) and 0 <= c < len(matrix[0]):
                    a = anchors[r,c]
                    path = prefix if a in prefix else prefix + [a]
                    for p in sorted(covered[a]):
                        if p in paths and len(path) > len(paths[p]):
                            paths[p] = path
                for child in node.get("children", []):
                    walk(child,path)
            walk(root,[])
        else:
            raise ValueError(source)
        return paths
    return {"rows":axis(False), "columns":axis(True)}

def serialize_paths(paths, matrix):
    return {axis:{str(p): [[r,c,matrix[r][c]] for r,c in path]
                  for p,path in items.items()} for axis,items in paths.items()}

def path_quality(heuristic, oracle):
    # Coordinate paths, not text only; identical text at different coordinates stays distinct.
    total = correct = covered = 0
    for axis in ("rows","columns"):
        for p,path in oracle[axis].items():
            if path:
                total += 1
                correct += heuristic[axis][p] == path
                covered += bool(heuristic[axis][p])
    return {"annotated_paths":total,"exact_paths":correct,"covered_paths":covered,
            "unmapped_oracle_paths":sum(not p for a in oracle.values() for p in a.values())}

def max_depth(root):
    def depth(node, n):
        # Virtual root is not a header.
        n += int(node.get("row_index",-1)>=0 and node.get("column_index",-1)>=0)
        return max([n] + [depth(c,n) for c in node.get("children",[])])
    return depth(root,0)

def make_table(table):
    repairs = []
    matrix, anchors = table_grid(table, repairs=repairs)
    gold = header_paths(table,matrix,anchors,"oracle")
    heuristic = header_paths(table,matrix,anchors,"heuristic")
    depth = max(max_depth(table["top_root"]), max_depth(table["left_root"]))
    # Same full grid in all modes; only extra hierarchy differs.
    grid = "Table title: " + label(table.get("title","")) + "\nGrid (zero-based row and column indices):\n"
    grid += "\n".join(f"r{r}: {compact(row)}" for r,row in enumerate(matrix))
    grid += f"\nHeader bands: top rows={table['top_header_rows_num']}; left columns={table['left_header_columns_num']}"
    texts = {"grid":grid}
    for name, paths in (("heuristic",heuristic),("oracle",gold)):
        texts[name] = grid + "\nHeader paths, ordered outermost to innermost; each item is [row,column,text]:\n" + compact(serialize_paths(paths,matrix))
    quality = path_quality(heuristic, gold)

    quality["clipped_merge_regions"] = len(repairs)
    quality["tables_with_clipped_merges"] = int(bool(repairs))

    return texts, depth, quality

def prepare(args):
    data = Path(args.data)
    files = sorted((data/"tables").rglob("*.json"))
    if not files:
        raise SystemExit("No table JSON files. Unzip the official tables.zip under data/.")
    lookup = collections.defaultdict(list)
    for p in files:
        lookup[p.stem].append(p)
    @functools.lru_cache(maxsize=512)
    def get_table(table_id):
        for p in lookup.get(table_id, []):
            t = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(t,dict) and {"texts","top_root","left_root","top_header_rows_num","left_header_columns_num"} <= t.keys():
                return make_table(t)
        raise ValueError(f"Missing usable table {table_id}")
    records = []
    errors = []
    for s in read_jsonl(data/f"{args.split}_samples.jsonl"):
        i = str(s["id"])
        tid = str(s["table_id"])
        try:
            texts, depth, quality = get_table(tid)
            records.append({"id":i,"table_id":tid,"depth":depth,"question":s["question"],
                            "answer":s["answer"],"texts":texts,
                            "aggregation":s.get("aggregation",[]),"path_quality":quality})
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            errors.append({"id":i,"table_id":tid,"error":str(exc)})
    if errors:
        atomic_json(Path(args.output).with_suffix(".errors.json"),errors)
        if not args.allow_bad_tables:
            raise SystemExit(f"{len(errors)} invalid samples; inspect errors JSON or explicitly allow exclusions.")
    
    excluded_overlap = 0

    if args.exclude_manifest:
        excluded_tables = {
            str(r["table_id"])
            for r in read_jsonl(args.exclude_manifest)
        }

        before = len(records)

        records = [
            r for r in records
            if str(r["table_id"]) not in excluded_tables
        ]

        excluded_overlap = before - len(records)

        print(
            f"Excluded {excluded_overlap} questions "
            f"from {len(excluded_tables)} previously used tables."
        )
    
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample ids")
    rng = random.Random(args.seed)
    rng.shuffle(records)
    if args.limit and args.limit < len(records):
        strata = collections.defaultdict(collections.deque)
        for row in records:
            strata[row["depth"]].append(row)
        selected = []
        while len(selected) < args.limit and strata:
            for depth in sorted(strata):
                if len(selected) >= args.limit:
                    break
                if strata[depth]:
                    selected.append(strata[depth].popleft())
            strata = {k:v for k,v in strata.items() if v}
        records = selected
    atomic_jsonl(args.output,records)
    unique = {r["table_id"]:r["path_quality"] for r in records}
    totals = {k:sum(v[k] for v in unique.values()) for k in next(iter(unique.values()),{})}
    metrics = {**totals,"exact_path_rate":totals.get("exact_paths",0)/max(1,totals.get("annotated_paths",0))}
    report = {"split":args.split,"seed":args.seed,"samples":len(records),"excluded_overlap": excluded_overlap,
              "tables":len(unique),"depth_counts":dict(collections.Counter(r["depth"] for r in records)),
              "excluded":len(errors),"path_quality_unique_tables":metrics,"manifest_sha256":digest(args.output)}
    atomic_json(Path(args.output).with_suffix(".meta.json"),report)
    print(json.dumps(report,indent=2))

def messages(record, mode, prompt_version="v2"):
    return [
        {
            "role": "user",
            "content": (
                PROMPTS[prompt_version]
                + "\n\n"
                + record["texts"][mode]
                + "\n\nQuestion: "
                + record["question"]
            ),
        }
    ]

def input_ids(tokenizer, record, mode, prompt_version="v2"):
    return tokenizer.apply_chat_template(
        messages(record, mode, prompt_version),
        tokenize=True,
        add_generation_prompt=True,
    )

def load_tokenizer(args):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(args.model,revision=args.revision)

def selection(args, tokenizer):
    eligible, excluded = [], []

    for row in read_jsonl(args.manifest):

        lengths_by_prompt = {
            version: {
                mode: len(
                    input_ids(
                        tokenizer,
                        row,
                        mode,
                        version,
                    )
                )
                for mode in MODES
            }
            for version in PROMPTS
        }

        longest_input = max(
            length
            for lengths in lengths_by_prompt.values()
            for length in lengths.values()
        )

        if longest_input + args.max_new_tokens > args.context:
            excluded.append({
                "id": row["id"],
                "depth": row["depth"],
                "lengths_by_prompt": lengths_by_prompt,
            })
        else:
            eligible.append(
                (
                    row,
                    lengths_by_prompt[args.prompt_version],
                )
            )

    return eligible, excluded

def preflight(args):
    tokenizer = load_tokenizer(args)
    pairs, excluded = selection(args,tokenizer)
    result = {"eligible":len(pairs),"excluded":len(excluded),"excluded_examples":excluded,
              "max_input_tokens":{m:max((l[m] for _,l in pairs),default=0) for m in MODES},
              "total_input_tokens":{m:sum(l[m] for _,l in pairs) for m in MODES},
              "eligible_depth_counts":dict(collections.Counter(r["depth"] for r,_ in pairs))}
    atomic_json(args.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!="excluded_examples"},indent=2))

def infer(args):
    start = time.monotonic()
    if args.max_minutes < 0:
        raise ValueError("max-minutes must be nonnegative")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise SystemExit("GPU unavailable. Use prepare/preflight/evaluate on CPU.")
    tokenizer = load_tokenizer(args)
    pairs, excluded = selection(args,tokenizer)
    output = Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    config = {"manifest_sha256":digest(args.manifest),"code_sha256":digest(__file__),"model":args.model,
              "revision":args.revision,"context":args.context,"max_new_tokens":args.max_new_tokens,
              "precision":args.precision,"modes":list(MODES),"seed":args.seed,
              "torch":torch.__version__,"transformers":transformers.__version__,
              "gpu":torch.cuda.get_device_name(0),"cuda":torch.version.cuda,
              "tokenizer_commit":tokenizer.init_kwargs.get("_commit_hash"),
              "eligible":len(pairs),"excluded":len(excluded)}
    config_path = output.with_suffix(".config.json")
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise SystemExit("Resume configuration differs. Use a new output filename.")
    else:
        if output.exists():
            raise SystemExit("Predictions exist without config; use a new output filename.")
        atomic_json(config_path,config)
        atomic_json(output.with_suffix(".excluded.json"),excluded)
    done = set()
    if output.exists():
        # Recover only a final incomplete JSON fragment, preserving prior completed lines.
        raw=output.read_bytes()
        if raw and not raw.endswith(b"\n"):
            tail=raw.rsplit(b"\n",1)[-1]
            try: json.loads(tail)
            except (json.JSONDecodeError, UnicodeDecodeError):
                output.write_bytes(raw[:len(raw)-len(tail)])
            else:
                with output.open("ab") as f: f.write(b"\n")
        for r in read_jsonl(output):
            key=(r["id"],r["mode"])
            if key in done:
                raise ValueError(f"Duplicate prediction {key}")
            done.add(key)
    remaining = [(r,l) for r,l in pairs if any((r["id"],m) not in done for m in MODES)]
    if not remaining:
        print("No unfinished eligible records."); return
    if args.precision=="bf16" and not torch.cuda.is_bf16_supported():
        raise SystemExit("Selected GPU does not support BF16; choose fp16 or 4bit.")
    dtype = torch.bfloat16 if args.precision=="bf16" or (args.precision=="4bit" and torch.cuda.is_bf16_supported()) else torch.float16
    kwargs = {"revision":args.revision,"torch_dtype":dtype,"device_map":{"":0}}
    if args.precision=="4bit":
        kwargs["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                                                  bnb_4bit_use_double_quant=True,
                                                  bnb_4bit_compute_dtype=dtype)
    torch.manual_seed(args.seed)
    model=AutoModelForCausalLM.from_pretrained(args.model,**kwargs).eval()
    model_limit=getattr(model.config,"max_position_embeddings",None)
    if model_limit and args.context>model_limit:
        raise SystemExit(f"Requested context exceeds model limit {model_limit}")
    pad_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    print(f"Eligible={len(pairs)}; skipped={len(excluded)}; remaining={len(remaining)}",flush=True)
    with output.open("a",encoding="utf-8") as f, torch.inference_mode():
        for index,(r,lengths) in enumerate(remaining):
            # Time guard stops at row boundaries; it does NOT stop the Pod.
            if args.max_minutes and (time.monotonic()-start)/60>=args.max_minutes:
                print("Time cap reached. Resume later with the identical command."); break
            order=list(MODES)
            random.Random(args.seed+int(hashlib.sha256(r["id"].encode()).hexdigest()[:8],16)).shuffle(order)
            for mode in order:
                if (r["id"],mode) in done: continue
                ids = torch.tensor(
                    [
                        input_ids(
                            tokenizer,
                            r,
                            mode,
                            args.prompt_version,
                        )
                    ],
                    device="cuda:0",
                )
                t=time.monotonic()
                gen=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,
                                   max_new_tokens=args.max_new_tokens,pad_token_id=pad_id)
                torch.cuda.synchronize()
                continuation=gen[0,ids.shape[1]:]
                prediction=tokenizer.decode(continuation,skip_special_tokens=True).strip()
                row={"id":r["id"],"table_id":r["table_id"],"depth":r["depth"],"mode":mode,
                     "prediction":prediction,"input_tokens":lengths[mode],
                     "generated_tokens":len(continuation), "prompt_version": args.prompt_version,
                     "prompt_sha256": hashlib.sha256(
                            PROMPTS[args.prompt_version].encode("utf-8")
                        ).hexdigest(),
                     "eligibility_prompt_versions": sorted(PROMPTS),
                     "seconds":time.monotonic()-t}
                f.write(compact(row)+"\n"); f.flush(); os.fsync(f.fileno())
                done.add((r["id"],mode))
            if (index+1)%10==0 or index==0:
                print(f"{index+1}/{len(remaining)} finished",flush=True)
    print(f"Elapsed session minutes: {(time.monotonic()-start)/60:.2f}; stop Pod if finished.",flush=True)

def normalize(value):
    s=" ".join(str(value).strip().casefold().split())
    # Numeric equivalence (e.g. 1,200 and 1200.0); preserve percentages as units.
    pct=s.endswith("%")
    numeric=s[:-1] if pct else s
    if re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[+-]?\d+)?",numeric):
        try: return ("pct" if pct else "num",Decimal(numeric.replace(",","")))
        except InvalidOperation: pass
    return ("text",s)

def parse_prediction(text):
    text = text.strip()

    # Remove optional Markdown code fences.
    if text.startswith("```") and text.endswith("```"):
        text = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            text,
            flags=re.I,
        )

    try:
        value = json.loads(
            text,
            parse_float=Decimal,
        )
    except (ValueError, TypeError):
        return None

    def unwrap(item):
        """
        Recover scalar answers from unambiguous
        singleton containers.
        """

        while isinstance(item, (list, dict)):
            if len(item) != 1:
                return None

            if isinstance(item, list):
                item = item[0]
            else:
                item = next(iter(item.values()))

        if isinstance(item, bool):
            return None

        if isinstance(item, (str, int, float, Decimal)):
            return item

        return None

    # Require a JSON array at the top level.
    if not isinstance(value, list):
        return None

    answers = []

    for item in value:
        scalar = unwrap(item)

        if scalar is None:
            return None

        answers.append(scalar)

    return answers

def exact_match(prediction,answer):
    pred=parse_prediction(prediction)
    gold=answer if isinstance(answer,list) else [answer]
    return pred is not None and collections.Counter(map(normalize,pred))==collections.Counter(map(normalize,gold))

def evaluate(args):
    gold={r["id"]:r for r in read_jsonl(args.manifest)}
    config_path=Path(args.predictions).with_suffix(".config.json")
    if config_path.exists() and json.loads(config_path.read_text())["manifest_sha256"]!=digest(args.manifest):
        raise ValueError("Predictions originate from another manifest")
    pred=collections.defaultdict(dict)
    for r in read_jsonl(args.predictions):
        if r["id"] not in gold or r["mode"] not in MODES or r["mode"] in pred[r["id"]]:
            raise ValueError(f"Unknown or duplicate prediction {r['id']}/{r['mode']}")
        pred[r["id"]][r["mode"]]=r
    paired=[i for i in gold if set(pred[i])==set(MODES)]
    if not paired:
        raise SystemExit("No fully paired predictions")
    scores={i:{m:int(exact_match(pred[i][m]["prediction"],gold[i]["answer"])) for m in MODES} for i in paired}
    def subset(ids):
        return {m:{"accuracy":sum(scores[i][m] for i in ids)/len(ids),
                   "n":len(ids),"parse_failures":sum(parse_prediction(pred[i][m]["prediction"]) is None for i in ids),
                   "mean_input_tokens":sum(pred[i][m]["input_tokens"] for i in ids)/len(ids)} for m in MODES}
    tables=collections.defaultdict(list)
    for i in paired: tables[gold[i]["table_id"]].append(i)
    keys=sorted(tables)
    rng=random.Random(args.seed)
    contrasts={}
    for a,b in (("heuristic","grid"),("oracle","grid"),("oracle","heuristic")):
        observed=sum(scores[i][a]-scores[i][b] for i in paired)/len(paired)
        # Resample tables, not individual QA rows, to retain within-table dependence.
        gains=[]
        group=[(sum(scores[i][a]-scores[i][b] for i in tables[k]),len(tables[k])) for k in keys]
        for _ in range(args.bootstrap):
            sampled=rng.choices(group,k=len(group))
            gains.append(sum(s for s,n in sampled)/sum(n for s,n in sampled))
        gains.sort()
        ci=[gains[int(.025*(len(gains)-1))],gains[int(.975*(len(gains)-1))]] if gains else None
        contrasts[f"{a}_minus_{b}"]={"pp":100*observed,"cluster_bootstrap_95ci_pp":[100*x for x in ci] if ci else None}
    result={"manifest_total":len(gold),"paired":len(paired),"paired_tables":len(tables),
            "unpaired_or_missing":len(gold)-len(paired),"overall":subset(paired),
            "by_depth":{str(d):subset([i for i in paired if gold[i]["depth"]==d]) for d in sorted({gold[i]["depth"] for i in paired})},
            "contrasts":contrasts,"metric":"normalized unordered JSON-array exact match (pilot, not official paper metric)",
            "bootstrap":args.bootstrap}
    atomic_json(args.output,result)
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("prepare"); a.add_argument("--data",required=True); a.add_argument("--split",choices=["train","dev","test"],default="dev")
    a.add_argument("--limit",type=int,default=100); a.add_argument("--seed",type=int,default=42); a.add_argument("--output",required=True); a.add_argument("--allow-bad-tables",action="store_true"); a.set_defaults(fn=prepare)
    a.add_argument(
        "--exclude-manifest",
        type=str,
        default=None,
        help="Exclude every table present in this manifest."
    )
    for name,fn in (("preflight",preflight),("infer",infer)):
        a=sub.add_parser(name); a.add_argument("--manifest",required=True); a.add_argument("--model",required=True)
        a.add_argument("--revision",default="main",help="Pin a commit for reproducibility"); a.add_argument("--context",type=int,default=4096)
        a.add_argument("--max-new-tokens",type=int,default=64); a.add_argument("--output",required=True)
        a.add_argument(
            "--prompt-version",
            choices=["v1", "v2"],
            default="v2",
        )
        if name=="infer":
            a.add_argument("--precision",choices=["4bit","bf16","fp16"],default="4bit"); a.add_argument("--max-minutes",type=float,default=0); a.add_argument("--seed",type=int,default=42)
        a.set_defaults(fn=fn)
    a=sub.add_parser("evaluate"); a.add_argument("--manifest",required=True); a.add_argument("--predictions",required=True)
    a.add_argument("--output",required=True); a.add_argument("--bootstrap",type=int,default=2000); a.add_argument("--seed",type=int,default=42); a.set_defaults(fn=evaluate)
    args=p.parse_args()
    if getattr(args,"limit",0)<0 or getattr(args,"bootstrap",0)<0: p.error("limit/bootstrap must be nonnegative")
    args.fn(args)

if __name__=="__main__":
    main()
