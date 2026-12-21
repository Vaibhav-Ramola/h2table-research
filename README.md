# H2Table research — phase 1

A CPU-first, paired HiTab pilot, before implementing a neural hypergraph encoder. It compares:

- **grid**: the full merged-cell-filled grid and known header band sizes.
- **heuristic**: the identical grid plus paths constructed from header bands and merged-cell coordinates (no header-tree annotation).
- **oracle**: the identical grid plus header paths constructed from HiTab's supplied row and column trees.

All three modes share one model, prompt instruction, question, decoding configuration, and QA sample set. This isolates the benefit of providing explicit paths and the additional value of annotation quality under a *zero-shot* protocol. The heuristic is not a PDF extractor: it assumes the grid, merged regions and header bands are already available. Oracle paths are a coordinate-based reconstruction of the supplied trees, not an independently verified error-free representation. Missing oracle matches are reported. Our next milestone will add the H2Table encoder on top of controlled textual inputs and compare SFT/LoRA variants; this pilot neither trains nor claims to reproduce the H2Table paper.

## Local preparation (no GPU)

Download/clone the official dataset, review its license, and unpack tables. Pin the dataset revision for experiments.

```bash
git clone https://github.com/microsoft/HiTab.git
git -C HiTab rev-parse HEAD
unzip -n HiTab/data/tables.zip -d HiTab/data
# From the project directory; if HiTab sits elsewhere, change --data:
python -m unittest discover -s tests -v
python experiment.py prepare --data HiTab/data --split dev --limit 12 --seed 42 --output runs/smoke.jsonl
python experiment.py prepare --data HiTab/data --split dev --limit 100 --seed 42 --output runs/pilot.jsonl
```

The limit uses seeded round-robin sampling by header depth for a deliberately balanced exploratory pilot. It is not representative of the natural distribution; use --limit 0 only after fixing the protocol. Do not tune on the test set. Inspect the generated .meta.json and a few table prompts by depth. If improperly formatted dataset entries are encountered the script writes an errors report and refuses to run unless exclusions are explicitly allowed. Report those exclusions. In particular, check deeply nested row headers and aggregate rows manually before scaling. The QA question is never used to create header paths; answer annotations are used only for scoring.

## RunPod RTX A6000 (48 GB)

Use an existing NVIDIA/PyTorch template with working CUDA. Check your current Pod's storage in the console first: a volume disk generally survives Stop, but not Terminate; a network volume survives both. Keep durable code/results and caches under the persistent mounted path, usually /workspace. Verify the mount using df. Back up data outside RunPod. Avoid running a duplicate Pod just for setup.

Transfer the project via your private Git repository or SCP if full SSH is configured. A downloaded archive is another option. Do not commit model weights, credentials or outputs containing sensitive data.

```bash
cd /workspace
df -h /workspace
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

The commands below assume a working template Python (use python3 if necessary), and the supplied project extracted at /workspace/h2table_research. Keep the venv and cache on the persistent mount.

```bash
cd /workspace/h2table_research
export HF_HOME=/workspace/.cache/huggingface
export UV_CACHE_DIR=/workspace/.cache/uv
mkdir -p "$HF_HOME" "$UV_CACHE_DIR"
# Use template's CUDA-enabled torch instead of downloading another torch build.
# Install uv locally first if not already available (official instructions: https://docs.astral.sh/uv/).
uv venv --system-site-packages --python "$(command -v python)" .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -c "import torch, transformers; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print(torch.__version__, transformers.__version__)"
```

A persistent venv still depends on the base image's system Python/PyTorch. Reuse the same compatible image when redeploying. Record its image tag. Do not blindly reinstall CUDA or torch. If packages are incompatible use a clean venv and matching PyTorch wheels in a dedicated setup, checking driver compatibility.

### Select the model

Use the same backbone and exact revision across modes. The paper uses Llama 3.1-8B; start with its instruction checkpoint after obtaining Hugging Face access and logging in. A practical nongated alternative is Qwen/Qwen2.5-7B-Instruct (do not mix model runs).

```bash
export MODEL=meta-llama/Llama-3.1-8B-Instruct
# For gated Llama, approve access in advance and authenticate securely:
huggingface-cli login
export REVISION=$(python -c 'from huggingface_hub import HfApi; import os; print(HfApi().model_info(os.environ["MODEL"]).sha)')
echo "$REVISION"
```

Keep the resolved revision for future sessions; use a new output path if settings change. You can preflight using the tokenizer on a local CPU environment with transformers installed. Do this before launching expensive full model inference.

```bash
python experiment.py preflight --manifest runs/smoke.jsonl --model "$MODEL" --revision "$REVISION" --context 4096 --output runs/smoke_preflight.json
```

Preflight excludes a question from ALL modes if any mode plus the generation budget exceeds context. It reports excluded IDs and token lengths. This avoids misleading mode-specific truncation; report the common-cohort coverage and inspect whether deep tables are excluded disproportionately.

### Smoke inference (one model load, three modes)

```bash
python experiment.py infer --manifest runs/smoke.jsonl --model "$MODEL" --revision "$REVISION" --precision bf16 --context 4096 --max-new-tokens 64 --max-minutes 30 --output runs/smoke_preds.jsonl
python experiment.py evaluate --manifest runs/smoke.jsonl --predictions runs/smoke_preds.jsonl --output runs/smoke_metrics.json
```

BF16 is the recommended first choice for the A6000 when the CUDA runtime reports support. 8B weights alone take about 16 GB in decimal units (14.9 GiB); KV cache, allocations and other state add overhead. Inference here is batch size 1 for predictable memory, greedy decoding, one loaded model, with deterministic counterbalanced mode order. The optional 4bit mode requires a compatible bitsandbytes installation; use it only for a *separate* matched run, not halfway through.

Timing is measured for each completion and predictions are flushed to disk after each mode. Re-run the identical command to resume unfinished records; config mismatches are rejected. The time limit starts before loading the model and is checked between entire QA records, so it is a soft time cap and cannot interrupt a hanging download or an in-progress generation. It does NOT stop the Pod. Once the run terminates, check outputs and stop the Pod yourself. Use SSH/tmux or a durable RunPod session for long jobs.

### Pilot

Reuse weights cached in HF_HOME and the same model revision. Perform local preflight before the full pilot. Choose the soft time limit from measured smoke throughput, not a guess.

```bash
python experiment.py preflight --manifest runs/pilot.jsonl --model "$MODEL" --revision "$REVISION" --context 4096 --output runs/pilot_preflight.json
python experiment.py infer --manifest runs/pilot.jsonl --model "$MODEL" --revision "$REVISION" --precision bf16 --context 4096 --max-new-tokens 64 --max-minutes 60 --output runs/pilot_preds.jsonl
python experiment.py evaluate --manifest runs/pilot.jsonl --predictions runs/pilot_preds.jsonl --output runs/pilot_metrics.json
```

For an optional CPU-only preflight in a local uv environment, install transformers==4.51.3 alone (no GPU packages required) and use the same model and revision.

A 100-question sample requires 300 generations if all fit context. Full pilot time is approximately observed seconds per generation times 300, plus model loading and setup. Read the actual hourly rate from your Pod console to calculate cost. Check storage fees and balance alerts. Copy results off RunPod before terminating any Pod. Stopping preserves mounted volume but releases GPU; a stopped Pod might not be able to reclaim the same GPU immediately. Verify status in console.

## Metrics and limitations

- normalized unordered multiset exact match on JSON-array answers; numerical formatting normalized, percent units preserved, malformed output counts incorrect.
- paired overall and by-depth QA accuracy; number of paired questions and tables; parse failures and mean input tokens.
- percentage-point contrasts heuristic minus grid, oracle minus grid, oracle minus heuristic; exploratory 95% cluster bootstrap intervals resampling tables to account for multiple questions sharing a table.
- coordinate header-path agreement, coverage, and missing mappings, averaged via total counts over unique sampled tables.
- timings per answer, tokens per answer, locked manifest and run configuration.

This scorer is deliberately transparent; it is NOT identical to the paper's relaxed-match evaluation. Compare all models under one shared scorer and later cross-check against official evaluation. Extra structural text necessarily changes token counts; control a common context budget, report lengths, and later add matched-length controls if needed. The pilot intervals are exploratory, not confirmatory; sampling is depth-balanced, and incomplete results may be biased. Never report partial runs as complete. Model generation was not tested on GPU when authoring this starter. Synthetic CPU tests are included. Use your actual data to manually verify paths and version compatibility before spending GPU time.

## Planned experiment matrix (later)

Use the identical hierarchy-aware text in all four arms. Compare inferred vs annotated hierarchy and encoder off vs on. Then rerun each using matched SFT/LoRA and consistent input limits. Hold model checkpoint, split, precision, training budget and answer scorer fixed; additionally report parameter, runtime and memory differences. Finally evaluate receiver-conditioned V2E/E2V and question-conditioned Q-Former independently and together.

References: https://github.com/microsoft/HiTab ; https://github.com/lila120/h2table ; https://docs.runpod.io/pods/manage-pods ; https://docs.runpod.io/storage/network-volumes
