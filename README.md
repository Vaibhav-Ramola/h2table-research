# Does question conditioning improve hierarchical table QA?

A controlled study of [H²Table](https://github.com/lila120/h2table) on [HiTab](https://github.com/microsoft/HiTab) with Llama 3.1 8B Instruct.

**Status — paused after full development-set evaluation.** T2 answered **1,286 of 1,671 questions correctly (76.96%)**. T4 added a question-dependent attention bias and answered **1,263 correctly (75.58%)**. Keep T2 as the reference for this study. The test split remains unevaluated.

[Full results](#full-results) · [Earlier experiments](#earlier-experiments) · [Reproduction](#reproduction) · [Run records](#run-records)

## Research question

A table can support several questions. Should its learned structural prompt be the same for every question, or should the question influence which parts of the table get compressed into that prompt?

Consider two questions about the same table, one about revenue and one about costs. T2 encodes the table once conceptually and supplies the same structural information for both questions at inference. Llama still reads each question and the grid. T4 also uses the question **before** Llama reads the prompt, increasing attention to graph nodes whose labels resemble the question. A misleading match can direct attention toward the wrong header. The comparison tests this specific intervention.

### Architecture

1. Build a header tree from HiTab's annotated top and left hierarchies. Connect each body cell to its applicable row and column headers. These links are the **incidences**. For example, a value under `Revenue → 2023` in the `Canada` row can link to `2023` and `Canada`. The tree supplies the parent relationship to `Revenue`.

2. Embed unique header and cell labels with frozen, normalized 1,024-dimensional RoBERTa representations. Cache them and reuse table graphs across questions.

3. Apply two graph layers. V2E aggregates cell information into headers. L2H propagates information up the tree, H2L sends it back down, and E2V updates cells from headers.

4. A two-layer Q-Former with eight heads uses 12 learned queries to attend to header and cell representations. Project the resulting `12 × 1024` tensor to `12 × 4096`. These continuous vectors are **soft prompt tokens**.

5. Insert the prefix immediately after the beginning-of-sequence token. Both arms use the explicit system instruction, the serialized grid, and the question in Llama's chat template. Train against the JSON answer and end-of-turn token (EOT). Only the graph branch, Q-Former, projector and LoRA adapters train.

**T4's only architectural change** is a fixed bias on Q-Former cross-attention logits. For each header, use cosine similarity between its label embedding and the question embedding. For each cell, average its own similarity and the mean similarity of its linked headers with equal weight. An unlinked cell uses its own similarity. For relevance scores `r`, add `6 × (rᵢ − mean(r))` to each real key across queries, heads and layers. Padding stays masked. The bias has no learned parameters. In the full run, use the split and question ID to select the bias because a table can have many questions.

The reference is Jia Ling et al., *H²Table: Hierarchical Hypergraph-Enhanced Large Language Models for Complex Table Reasoning*, especially Appendix A.1. This project reuses upstream graph and Q-Former code with a local training, prompting and scoring pipeline. T4 is an experimental extension.

## Full results

Both arms saw all 7,417 training questions for two epochs. Results below use the final checkpoint on the same 1,671 development questions.

| Model | Correct | Accuracy | Invalid | Missing EOT | Train NLL, epoch 1 → 2 | Peak allocated GPU |
| - | -: | -: | -: | -: | -: | -: |
| T2 · table-only structural prefix | 1,286 | **76.96%** | 5 | 0 | 0.4404 → 0.3223 | 21.56 GiB |
| T4 · question-biased structural prefix | 1,263 | 75.58% | 5 | 0 | 0.4386 → 0.3226 | 21.56 GiB |

NLL is negative log-likelihood per supervised token. Nearly identical training losses coexisted with a difference in greedy answer accuracy.

| Paired outcomes | T4 correct | T4 incorrect |
| - | -: | -: |
| T2 correct | 1,231 | 55 |
| T2 incorrect | 32 | 353 |

Raw output changed on 203 questions. Correctness changed on 87. T4 recovered 32 answers and lost 55, giving `100 × (32 − 55) / 1671 = −1.3764` percentage points (pp).

### How robust is the difference?

| Analysis | T4 minus T2 | Interpretation |
| - | -: | - |
| Question-weighted accuracy | −1.3764 pp, 95% CI [−2.5945, −0.1291] | A randomly selected dev question favors T2 on average |
| Equal weight per table | −0.8211 pp, 95% CI [−2.3954, +0.7498] | The interval for an average table includes zero |
| Remove any one table | −1.5588 to −1.1411 pp | No single table reverses the direction |
| Paired table sign-flip test | p = 0.0372 | Additional evidence under the within-table arm-exchangeability assumption |

The primary bootstrap resamples 540 whole tables with replacement 5,000 times using seed 42. Each draw retains all questions from each sampled table and recomputes the paired accuracy difference. This keeps questions from the same table together. The equal-weight estimate averages each table's own accuracy difference. T2 won on 44 tables, T4 on 25, and 471 tied in number correct.

**Scope of the evidence.** These intervals describe variation across dev tables for one pair of trained checkpoints. They do not measure training-seed variability. The dev set also informed earlier pilot decisions. Treat the subgroup results as exploratory.

### Where did the gap appear?

Wins and losses below are from T4's perspective. Graph depth counts the longest header path from the synthetic root. Length refers to the tokenized grid description.

| Slice | Questions | Tables | Wins | Losses | T4 − T2 (pp) |
| - | -: | -: | -: | -: | -: |
| Multiple questions per table | 1,365 | 234 | 24 | 48 | −1.76 |
| One question per table | 306 | 306 | 8 | 7 | +0.33 |
| Depth 1 | 24 | 7 | 3 | 0 | +12.50 |
| Depth 2 | 660 | 305 | 12 | 13 | −0.15 |
| Depth 3 | 935 | 204 | 16 | 40 | −2.57 |
| Depth 4 | 52 | 24 | 1 | 2 | −1.92 |
| Description ≤ 1,024 | 1,382 | 459 | 25 | 46 | −1.52 |
| Description > 1,024 | 289 | 81 | 7 | 9 | −0.69 |
| Both outputs valid | 1,664 | 533 | 31 | 53 | −1.32 |
| Either output invalid | 7 | 7 | 1 | 2 | −14.29 |

Depth 3 and multi-question tables each show a deficit of 24 answers. These groups overlap and their deficits cannot be added. The gap persists among valid outputs and shorter descriptions. Only seven tables contribute to the apparent depth-1 gain.

### Examples and metric

| Dev table | Task | Gold | T2 | T4 |
| - | - | - | - | - |
| 1106 | List MS prevalence for men and women | `[418,159]` | `[159,418]` ✓ | `["males","females"]` |
| 1108 | List the percentages reporting mobility impacts | `[57,31.2,11.8]` | `[11.8]` | `[57,31.2,11.8]` ✓ |
| 1012 | Police spending requested in billions | `[15144253]` | `[15144253]` ✓ | `[15.144253]` |

The local metric in `experiment.py` parses JSON, unwraps unambiguous singleton containers, normalizes numbers and strings, and compares **unordered multisets**. Duplicate counts matter. Invalid answers count as incorrect. Table 1106 illustrates how order information can be lost. Table 1012 warrants a unit check before attributing the disagreement to reasoning. All accuracy figures here use the local scoring rules unless explicitly marked strict. Avoid direct comparisons with published benchmark scores.

## Earlier experiments

### Can the hierarchy simply be written into the prompt?

The small dev smoke test used 12 questions across 12 tables. With the original prompt, strict parsing gave 4/3/5 correct for grid/heuristic/oracle. Relaxed parsing of the same outputs gave 6/7/8. For example, `[["1,244"]]` can recover the scalar 1244. Prompt v2 gave 8/8/7. This motivated separating formatting failures from answer errors.

The next pilot used 100 dev questions across 65 tables, excluding the smoke tables. Grid presents the table directly. Heuristic adds paths inferred from layout and merged headers. Oracle adds annotated header paths. “Oracle” describes access to annotations only. The heuristic covered 1,770 of 1,773 annotated paths and exactly matched 435 (24.53%).

| Input | User v1 | User v2 | Explicit system |
| - | -: | -: | -: |
| Grid | 51% | **60%** | **61%** |
| Heuristic paths | 49% | 51% | — |
| Oracle paths | 50% | 49% | 53% |
| B4 · shuffled full paths | — | 54% | 52% |
| B3 · compact coordinate paths | — | 58% | 54% |
| B3S · shuffled compact paths | — | 58% | 54% |
| Question-selected paths | — | — | 49% |
| Random paths | — | — | 49% |

- V2 reduced invalid grid/heuristic/oracle outputs from 17/14/19 to 2/0/0. Its oracle–grid gap was −11 pp. Moving to explicit system instructions left an −8 pp gap. The estimated change in that gap was +3 pp with a 95% interval of [−3.95, +9.90].

- Compact paths gained 9 pp over full oracle paths under v2, yet correct and shuffled compact assignments tied under both prompts. B4 changed 1,764 of 1,773 nonempty paths at identical token length.

- Selecting up to three paths per axis tied random selection. Among the 87 distinct input pairs, both got 42 correct. Invalid counts were 9 and 14. Some outputs copied coordinates and path notation.

### Do learned prefixes use the graph?

The supervised pilot drew **512 training and 128 validation examples from the training split**, one question per table. It excluded the 16 overfit tables and used seed 2026, at most 2,048 total tokens and 2–64 answer tokens including EOT. These filters apply only to the pilot. The pilot and full evaluation have different populations.

| Arm | What changed | Correct after two epochs | Accuracy |
| - | - | -: | -: |
| Zero-shot | Grid before LoRA training | 65/128 | 50.78% |
| T0 | Grid + LoRA | 60/128 | 46.88% |
| T1 | T0 + 12 trainable shared prefix tokens | 67/128 | 52.34% |
| T2 | T0 + learned table graph prefix | 79/128 | 61.72% |
| T3 | T2 trained and evaluated with shuffled cell-to-header assignments | 84/128 | 65.63% |
| T4 | T2 + question relevance bias | 79/128 | 61.72% |

T2 beat T1 by 9.38 pp (21 wins, 9 losses, exact McNemar p = 0.0428). T2 versus T3 gave −3.91 pp (2/7, p = 0.1797). T4 versus T2 gave 7/7. These are exploratory paired comparisons. T3 kept the textual grid and header tree intact and permuted incidence bundles within tables. It changed 27,516 of 30,335 validation incidences. A gain over T1 alone cannot establish that correct incidence assignments caused the gain.

### Frozen-checkpoint interventions

| Probe | Correct out of 128 | What it tests |
| - | - | - |
| T2 graph swap | Aligned 78, shuffled 79, unrelated table 77 | Sensitivity to graph identity and assignment |
| T3 graph swap | Shuffled 84, aligned 83, unrelated table 83 | Same intervention on the shuffled-trained model |
| T2 prefix | Native 78, repeat 78, training-mean prefix 78, removed 68 | Shared prefix versus table-specific variation |
| T4 relevance | Native 79, donor question 80, bias off 79 | Dependence on the specific question bias |

Replacing T2's prefix with its training mean changed five raw predictions and zero correctness labels. Removing the prefix changed 108 raw predictions and 30 correctness labels, with 20 wins and 10 losses for native (p = 0.0987). Removal also shifts token positions. Replaying T2 differed from its saved evaluation by one correct answer, so compare interventions against the same-run replay.

For T4, the relative L2 difference between native and donor BF16 prefixes fell from 0.1212 to 0.0723 during training. Trained cosine similarity was 0.9974. The intervention changed the representation, with little measured effect on pilot accuracy. The full experiment only compared T2 and T4. It leaves open how much each full checkpoint relies on correct graph structure.

## Reproduction

Use a clean working directory for a fresh run. Keep the original VM's `runs/`, script versions and upstream checkout together. The companion archive, extracted into a clean project directory, contains the 25 local Python scripts and this README. Data, upstream source, model weights, checkpoints, original manifests and predictions are external.

| Goal | Steps | Compute |
| - | - | - |
| Recompute final comparisons from saved predictions | A | CPU only |
| Repeat the complete experiment history | B → C → D → E → F → A | BF16 CUDA GPU for inference and training |
| Repeat only the two full training arms with existing metadata | B → F → A | BF16 CUDA GPU |
| Start fresh and skip supervised pilots | B → C → D → F → A | BF16 CUDA GPU |

### A. Recompute the final audit

Run from the project root with the **original outputs** in place. This path needs only Python's standard library. The minimum inputs under `runs/full_hitab/` are `plan.json`, `index.json`, `dev.jsonl` and both arms' `metrics.json` and `dev_predictions.json`. Back up existing reports if you need to preserve them.

```bash
python compare_full.py
python audit_full.py
cat runs/full_hitab/comparison.json
cat runs/full_hitab/audit/report.json
```

The audit checks file hashes, run signatures, coverage, paired IDs, tables and gold answers. It uses saved correctness flags. To independently recompute those flags with the local scorer and check the published counts, run this in the same directory.

```bash
python - <<'PY'
import json
from pathlib import Path
from experiment import exact_match, parse_prediction

root = Path("runs/full_hitab")
scores = {}
for arm in ("t2", "t4"):
    rows = json.loads((root / arm / "dev_predictions.json").read_text())["rows"]
    scores[arm] = {}
    for r in rows:
        key = (r["table_id"], r["id"])
        assert key not in scores[arm]
        ok = bool(exact_match(r["prediction"], r["gold"]))
        assert ok == r["correct"], key
        assert (parse_prediction(r["prediction"]) is None) == r["invalid"], key
        scores[arm][key] = ok
    print(arm, len(rows), sum(scores[arm].values()))
a, b = scores["t2"], scores["t4"]
assert a.keys() == b.keys() and len(a) == 1671
wins = sum(b[k] and not a[k] for k in a)
losses = sum(a[k] and not b[k] for k in a)
print("T4 wins, losses, delta pp", wins, losses, 100*(wins-losses)/len(a))
PY
```

Expected for the original outputs — 1,286 and 1,263 correct, 32 wins, 55 losses. The 87 correctness flips are in `runs/full_hitab/audit/disagreements.json`. A delta of +1 means only T4 was correct.

### B. Environment and data

The recorded machine was an Ubuntu Hyperstack VM with one NVIDIA RTX A6000 (48 GB), CUDA-enabled PyTorch 2.6.0+cu124 and BF16 support. Python 3.11 is a suggested interpreter for rebuilding the environment. The commands pin the observed core packages and do not constitute a complete historical lockfile.

Place the Python scripts directly in `~/workplace/h2table_research`. Keep the trusted upstream code in `~/workplace/h2table`. The graph loader executes selected definitions from that checkout and substitutes PyG's scatter implementation in a temporary copy. Preserve the original checkout if available.

```bash
set -euo pipefail
cd "$HOME/workplace/h2table_research"
mkdir -p runs
export DATA="$HOME/datasets/HiTab/data"
export REPO="$HOME/workplace/h2table"
export MODEL="meta-llama/Llama-3.1-8B-Instruct"
export REV="0e9e39f249a16976918f6564b8830bc894c89659"
export ROBERTA_REV="cf74d8acd4f198de950bf004b262e6accfed5d2c"
if [ ! -d "$REPO" ]; then
    git clone https://github.com/lila120/h2table.git "$REPO"
fi
git -C "$REPO" rev-parse HEAD
sha256sum "$REPO"/src/model/{gnn,hyper_layer,table_hypergraph_llm}.py
```

Install [uv](https://docs.astral.sh/uv/) if needed. On a fresh machine, create the environment once. Reuse it by sourcing the activation script in later shells. Re-export the variables above after reconnecting.

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install transformers==4.51.3 peft==0.15.2 accelerate==1.6.0 torch-geometric==2.8.1
uv pip freeze > runs/environment.txt
nvidia-smi
python - <<'PY'
import torch, transformers, peft, accelerate, torch_geometric
print(torch.__version__, torch.version.cuda, transformers.__version__)
print(peft.__version__, accelerate.__version__, torch_geometric.__version__)
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.cuda.get_device_name(0))
PY
```

Get access to [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and authenticate interactively. Full training uses local-only model loading. Cache both pinned snapshots under the same account that runs training. Keep the Hugging Face cache on persistent storage.

```bash
huggingface-cli login
python - <<'PY'
import os
from huggingface_hub import snapshot_download
for model, rev in [(os.environ["MODEL"], os.environ["REV"]),
                   ("sentence-transformers/all-roberta-large-v1", os.environ["ROBERTA_REV"])]:
    print(snapshot_download(model, revision=rev,
          allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "*.jinja"],
          ignore_patterns=["original/*"]))
PY
```

Obtain the [HiTab dataset](https://github.com/microsoft/HiTab) and extract the raw table JSONs into `$DATA/tables/`. Each table must have its table ID as filename stem, with `texts`, `top_root`, `left_root` and header band counts. Avoid duplicate table copies. Preflight reads test table IDs to check overlap. No test predictions are required.

```bash
for split in train dev test; do
    test -s "$DATA/$split"_samples.jsonl
done
test -d "$DATA/tables"
sha256sum "$DATA"/{train,dev}_samples.jsonl
```

| Input | Reference SHA-256 |
| - | - |
| train_samples.jsonl | `25a3d58025bbf69322b2caa0b28a565e9c2db6aa61a1541d97c5d3f2ecc1d0fd` |
| dev_samples.jsonl | `567530ce270422d1f1bde767a732f5cb44ef2c717eacdfe43cb3ca6f990c2475` |
| gnn.py | `4cee0a62d43d72ad7c2f4dba19e4e8766100dc221523b81eaf6dd82ab7baed64` |
| hyper_layer.py | `0e660337f6d4e3a3da3c707f266068e510974075ba463232edae040104d44287` |
| table_hypergraph_llm.py | `2e4488ab4ad928ce78281e122d6a976f2c92d1e5cf316cfdb4cbd4618af972d3` |

The historical upstream commit was unavailable. The upstream source copies available while assembling this guide differed from the recorded hashes. The loaders hash UTF-8 source after text-mode newline handling. If hashes differ, recover the original VM checkout for exact replay. Otherwise record the new revision as a separate reproduction.

### C. Rebuild the textual pilots

Prefer the original `runs/smoke.jsonl`. The first smoke run excluded 14 out-of-bounds merge records before the loader was updated to clip validly anchored merges. The following fallback emulates that exclusion only for selecting the smoke tables. It leaves the on-disk loader unchanged. The updated metadata fields can change the smoke file hash.

```bash
if [ ! -f runs/smoke.jsonl ]; then
python - prepare --data "$DATA" --split dev --limit 12 --seed 42 \
    --allow-bad-tables --output runs/smoke.jsonl <<'PY'
import experiment as e
original = e.make_table
def legacy_smoke(table):
    result = original(table)
    if result[2]["clipped_merge_regions"]:
        raise ValueError("Out-of-bounds merge in legacy smoke selection")
    return result
e.make_table = legacy_smoke
e.main()
PY
fi
python experiment.py prepare --data "$DATA" --split dev --limit 100 --seed 42 \
    --exclude-manifest runs/smoke.jsonl --output runs/pilot100.jsonl
cat runs/pilot100.meta.json
echo '33a0505c18da572ebd9ea081f2a9cac65a625ead78acedbb0927b5b116cb9ed2  runs/pilot100.jsonl' | sha256sum -c -
```

Expect 43 questions excluded by smoke-table overlap and 100 retained across 65 tables. Resolve a mismatch before paying for inference. These pilots have historical dependencies on that exact cohort.

The example uses BF16. The historical text-pilot precision was unavailable in the supplied results. For historical text runs, check `precision` in the original `*_preds.config.json` before matching the run. The text runner defaults to 4-bit when precision is omitted, which also requires a compatible `bitsandbytes` installation. The old baseline lacks a prompt hash. Preserve the v1/v2 filenames because the analysis can infer the version from them.

```bash
for sample in smoke pilot100; do
    for version in v1 v2; do
        stem="runs/$sample"_"$version"
        python experiment.py infer --manifest "runs/$sample.jsonl" \
            --model "$MODEL" --revision "$REV" --precision bf16 \
            --context 4096 --max-new-tokens 64 --seed 42 \
            --prompt-version "$version" --output "$stem"_preds.jsonl
        python experiment.py evaluate --manifest "runs/$sample.jsonl" \
            --predictions "$stem"_preds.jsonl --output "$stem"_metrics.json \
            --bootstrap 5000 --seed 42
    done
done
python analyze_pilot.py
python prepare_ablations.py
for script in run_ablations prompt_ablation compact_control system_controls path_selection; do
    python "$script.py" check
    python "$script.py" infer --max-minutes 0
    python "$script.py" evaluate
done
python audit_h2table.py --tables "$DATA/tables" --selection
```

The current parser reproduces relaxed scoring. The strict smoke scores are historical. The 64-token generation bound belongs to this early pilot. A zero minute limit disables the timer. To cap GPU time, use a positive minute limit on inference and repeat the same command until coverage is complete before evaluating.

### D. Validate the learned pipeline

```bash
python h2_pilot.py check --tables "$DATA/tables"
python h2_pilot.py embed --tables "$DATA/tables" --device cuda --batch 32 --revision "$ROBERTA_REV"
python h2_pilot.py smoke --tables "$DATA/tables" --repo "$REPO" --device cuda
python qformer_smoke.py --repo "$REPO" --device cuda
python llama_smoke.py check
python llama_smoke.py run --batch 1
python llama_smoke.py run --batch 2
python train_preflight.py check
python train_preflight.py step --batch 2
```

| Check | Observed result |
| - | - |
| Graph construction | 65 tables, 9,360 body cells, 18,562 incidences, zero isolated cells, 158 cells missing a column link |
| Label cache | 11,746 occurrences, 3,873 unique texts, embedding bank `[3873,1024]` |
| Graph gradients | Finite nonzero gradients through V2E, L2H, H2L and E2V in both layers |
| Q-Former | `[2,12,1024]` → `[2,12,4096]`, padding error 0, batch versus single max error ≈ 1.25e−6 |
| Llama loss | Batch 2 loss and manually shifted loss both 5.24749, 472 padding tokens masked |
| One AdamW step | 2.920264 loss, both learned queries and LoRA B weights changed, peak 22.79 GiB |

Several scripts expect `runs/h2_pilot/b6afc539736a20e5/`. Verify the cache key after `h2_pilot.py check`. A different key means the graph or vocabulary inputs differ. Keep separate caches for different cohorts.

### E. Reproduce the supervised pilots and probes

```bash
python overfit16.py check
python overfit16.py run --epochs 5
for arm in t0 t1 t2 t3; do
    python "pilot_$arm.py" check
    python "pilot_$arm.py" run
done
python graph_swap.py check
python graph_swap.py run
python prefix_probe.py check
python prefix_probe.py run
python pilot_t4.py check
python pilot_t4.py run
python t4_audit.py --device cpu
```

On the 16-example integration check, token NLL fell from 5.034 to 0.284 by epoch 5. Greedy accuracy rose from 0/16 to 13/16 and invalid responses fell from 16 to zero. This verifies that the training path can learn a tiny sample.

The pilot split fingerprint is `a4e20552fdf717fb2eba4d6436b336441ee0e1fb1cc9d8e208b3482613e3a7a3`. The T3 shuffle seed is 20261223. Several later pilot scripts enforce earlier scores, split hashes and run signatures. A small change in greedy decoding can stop the historical replay. Inspect the first mismatch and preserve it. The full training arms have no dependency on the pilot scores.

### F. Train and evaluate on the complete train and dev splits

For a restart from existing metadata, retain `runs/train_preflight/plan.json` and `model.json`, `smoke.json` and `qformer_smoke.json` under `runs/h2_pilot/b6afc539736a20e5/`. Keep the pinned model cache and matching scripts. Full preparation reads the prompt and model configuration from preflight and rebuilds the datasets directly from raw HiTab.

```bash
python full_hitab.py prepare --data "$DATA" --repo "$REPO"
python - <<'PY'
import json
p = json.load(open("runs/full_hitab/plan.json"))["report"]
for split, n, tables in [("train", 7417, 2519), ("dev", 1671, 540)]:
    s = p["splits"][split]
    assert (s["questions"], s["tables"], s["excluded"]) == (n, tables, 0)
    assert s["target_truncated"] == 0
assert p["table_overlap"] == 0 and p["updates_per_epoch"] == 928
assert p["labels"] == 56804
print(json.dumps(p, indent=2))
PY
```

| Coverage | Train | Dev |
| - | -: | -: |
| Questions | 7,417 | 1,671 |
| Unique tables | 2,519 | 540 |
| Tables with multiple questions | 1,129 | 234 |
| Excluded questions | 0 | 0 |
| Truncated descriptions | 1,567 | 0 |
| Longest gold answer, tokens | 78 | 46 |
| Maximum sequence, tokens | 1,315 including target | 3,609 before generation |

**Full coverage still includes training-time truncation.** Following the length settings in Appendix A.1, the runner reserves 1,024 training description tokens, up to 128 target tokens plus EOT, and 4,096 evaluation tokens including the prefix and a 128-token generation allowance. Questions and the graph remain intact. No gold answer exceeded 128 tokens. No dev description required truncation.

Run one arm at a time. Use `tmux` if the SSH connection may drop. These are the expensive commands.

```bash
python -u full_hitab.py run --arm t2 --epochs 2 --micro 2 --data "$DATA" --repo "$REPO" 2>&1 | tee -a runs/full_hitab/t2.log
python -u full_hitab.py run --arm t4 --epochs 2 --micro 2 --data "$DATA" --repo "$REPO" 2>&1 | tee -a runs/full_hitab/t4.log
python compare_full.py
python audit_full.py
```

| Training setting | Value |
| - | - |
| Backbone | BF16 Llama 3.1 8B Instruct, SDPA and gradient checkpointing |
| LoRA | `q_proj` and `v_proj`, rank 8, alpha 16, dropout 0.05, 3,407,872 parameters |
| Graph branch including Q-Former and projector | 85,074,944 trainable parameters |
| AdamW | Learning rate 1e−5, betas (0.9, 0.95), weight decay 0.05, gradient norm clip 1.0 |
| Batching | Length-matched pairs, microbatch 2, up to 8 examples per update, loss weighted by supervised token count |
| Schedule | Two epochs × 928 updates = 1,856 updates per arm, final partial batch retained |
| Evaluation | Greedy decoding on dev with the final checkpoint |

**Resume and cost control.** Run the identical interrupted `run` command again. The runner saves `resume.pt` and `progress.json` every 100 updates and at epoch boundaries, and saves predictions every 50 dev examples and at completion. Keep the same microbatch, source files, settings and paths on resume. If starting a new comparison, isolate the entire run directory. Preserve checkpoints and cached weights on verified persistent storage before releasing rented compute. Section A runs on a CPU after copying the required outputs.

## Run records

| Location under `runs/` | Contents |
| - | - |
| `pilot100_factorial.json`, `pilot100_disagreements.json` | Prompt effects and disagreements |
| `pilot100_b3b4_metrics.json`, `pilot100_prompt_metrics.json`, `pilot100_b3s_metrics.json` | Hierarchy format, role and wording controls |
| `pilot100_system_controls_metrics.json`, `pilot100_selection_metrics.json` | Explicit system and selection controls |
| `pilot100_topology.json`, `pilot100_parse_audit.json` | Graph and parsing diagnostics |
| `train_preflight/adam_b2.json`, `overfit16/metrics.json` | Gradient and optimizer checks |
| `pilot_t0/` through `pilot_t4/` | Pilot splits, metrics, predictions, checkpoints and applicable comparisons |
| `graph_swap/`, `prefix_probe/`, `t4_audit/` | Frozen-checkpoint probes and representation audits |
| `full_hitab/plan.json`, `full_hitab/index.json` | Full coverage, hashes, vocabulary and graph index |
| `full_hitab/{t2,t4}/` | Per-arm metrics, predictions, progress and checkpoint |
| `full_hitab/comparison.json`, `full_hitab/audit/` | Final paired comparison, robustness report and disagreement examples |

These signatures identify the original runs. Match each to its saved metrics and predictions.

```text
T2  6369e0bd8f8ae8b1e8edd9b02cd855f04856a2c74e503ea8901dad5999c21c78
T4  bba888bd1beddb5f7da6b92ecba6ff958751bea24e274e2649e78a8467ac37c8
```

Keep raw data, model credentials, Hugging Face caches, checkpoints and private predictions out of version control. Preserve them separately with the environment snapshot and code revision. The scripts include source hashes in run identity, so even formatting changes may produce different signatures.
