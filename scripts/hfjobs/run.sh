#!/usr/bin/env bash
# Orchestrate the pipeline on Hugging Face Jobs. Data and code live in one private bucket
# mounted read-write at /bucket, so jobs need no token of their own.
#
#   scripts/hfjobs/run.sh push-code              # snapshot repo -> bucket/code
#   scripts/hfjobs/run.sh push-assets            # pre-converted mT5 tokenizer (once)
#   scripts/hfjobs/run.sh push-work              # local work/ (after collect) -> bucket/work
#   scripts/hfjobs/run.sh synth [LIMIT]          # Job A on H200: vLLM teacher + MetricX-QE
#   scripts/hfjobs/run.sh pull-work              # bucket/work -> local work/
#   (local) python -m socialmt.judge && python -m socialmt.build    then push-work
#   scripts/hfjobs/run.sh train [MAX_STEPS]      # Job B on L40S: QLoRA SFT + eval
#   scripts/hfjobs/run.sh teacher-eval           # Job C on H200: score the teacher next to base/SFT
#   scripts/hfjobs/run.sh pull-outputs           # bucket/outputs -> local outputs/
#
# TranslateGemma replication (docs/REPLICATION.md); TG_WORK names the work dir (work_tg):
#   scripts/hfjobs/run.sh tg-push-work           # local $TG_WORK (after tg.collect / build) -> bucket
#   scripts/hfjobs/run.sh tg-synth [LIMIT]       # H200: preselect + best-of-N + QE + format filter
#   scripts/hfjobs/run.sh tg-pull-work           # bucket $TG_WORK synth outputs -> local
#   scripts/hfjobs/run.sh tg-train [MAX_STEPS]   # full-FT E2B + WMT24++ eval
#
# Env: HF_NS (default: your username), BUCKET_NAME (socialmt), SYNTH_FLAVOR (h200),
#      TRAIN_FLAVOR (l40sx1), TRAIN_CONFIG, RUN, TEACHER
set -euo pipefail
cd "$(dirname "$0")/../.."
HF_NS=${HF_NS:-$(hf auth whoami --format json 2>/dev/null | python -c "import json,sys;d=json.load(sys.stdin);print(d.get('user') or d['name'])")}
BUCKET_NAME=${BUCKET_NAME:-socialmt}
B="hf://buckets/$HF_NS/$BUCKET_NAME"
MOUNT="$B:/bucket"
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.34.0}
TORCH_IMAGE=${TORCH_IMAGE:-pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime}

case "${1:-}" in
  push-code)
    tmp=$(mktemp -d); git ls-files -z | xargs -0 -I{} cp --parents {} "$tmp"/
    hf buckets sync "$tmp" "$B/code" --delete; rm -rf "$tmp" ;;
  push-assets)   # pre-converted mT5 tokenizer for MetricX (avoids protobuf issues in images)
    tmp=$(mktemp -d)
    python -c "from transformers import AutoTokenizer as T; T.from_pretrained('google/mt5-xl').save_pretrained('$tmp/mt5-tokenizer')"
    hf buckets sync "$tmp" "$B/assets"; rm -rf "$tmp" ;;
  push-work)    # never overwrite what the synth job writes
    hf buckets sync work "$B/work" --exclude "synthetic_qe.jsonl" --exclude "synthetic_rejected.jsonl" ;;
  pull-work)    # only the synth job's outputs come back; local inputs stay as they are
    mkdir -p work; hf buckets sync "$B/work" work --include "synthetic_qe.jsonl" --include "synthetic_rejected.jsonl" ;;
  pull-outputs)
    mkdir -p outputs; hf buckets sync "$B/outputs" outputs ;;
  synth)
    hf jobs run --detach --flavor "${SYNTH_FLAVOR:-h200}" --timeout "${TIMEOUT:-5h}" \
      --name socialmt-synth -v "$MOUNT" \
      -e TEACHER="${TEACHER:-google/gemma-4-31B-it}" -e JOBTAG="$(date +%s)" ${2:+-e LIMIT=$2} \
      "$VLLM_IMAGE" bash /bucket/code/scripts/hfjobs/synth_job.sh ;;
  teacher-eval)
    hf jobs run --detach --flavor "${SYNTH_FLAVOR:-h200}" --timeout "${TIMEOUT:-2h}" \
      --name socialmt-teacher-eval -v "$MOUNT" \
      -e TEACHER="${TEACHER:-google/gemma-4-31B-it}" -e RUN="${RUN:-sft-e4b}" -e JOBTAG="$(date +%s)" \
      ${EVAL_PER_LANG:+-e EVAL_PER_LANG=$EVAL_PER_LANG} \
      "$VLLM_IMAGE" bash /bucket/code/scripts/hfjobs/teacher_eval_job.sh ;;
  train)
    hf jobs run --detach --flavor "${TRAIN_FLAVOR:-l40sx1}" --timeout "${TIMEOUT:-8h}" \
      --name "socialmt-${RUN:-sft-e4b}" -v "$MOUNT" \
      -e TRAIN_CONFIG="${TRAIN_CONFIG:-configs/train_e4b.yaml}" -e RUN="${RUN:-sft-e4b}" \
      -e JOBTAG="$(date +%s)" ${2:+-e MAX_STEPS=$2} ${EVAL_PER_LANG:+-e EVAL_PER_LANG=$EVAL_PER_LANG} \
      ${SKIP_TRAIN:+-e SKIP_TRAIN=$SKIP_TRAIN} ${SKIP_EVAL:+-e SKIP_EVAL=$SKIP_EVAL} \
      "$TORCH_IMAGE" bash /bucket/code/scripts/hfjobs/train_eval_job.sh ;;
  tg-push-work)  # inputs only; never overwrite what the synth job writes
    TG_WORK=${TG_WORK:-work_tg}
    hf buckets sync "$TG_WORK" "$B/$TG_WORK" --exclude "preselect*.jsonl" --exclude "synthetic*.jsonl" \
      --exclude "format_rejected.jsonl" ;;
  tg-pull-work)
    TG_WORK=${TG_WORK:-work_tg}; mkdir -p "$TG_WORK"
    hf buckets sync "$B/$TG_WORK" "$TG_WORK" --include "preselect*.jsonl" --include "synthetic*.jsonl" \
      --include "format_rejected.jsonl" ;;
  tg-synth)
    "$0" push-code   # the job runs the bucket's copy of the code
    hf jobs run --detach --flavor "${SYNTH_FLAVOR:-h200}" --timeout "${TIMEOUT:-24h}" \
      --name "socialmt-tg-synth" -v "$MOUNT" \
      -e TEACHER="${TEACHER:-google/gemma-4-31B-it}" -e TG_WORK="${TG_WORK:-work_tg}" -e JOBTAG="$(date +%s)" \
      ${TG_OVERRIDES:+-e TG_OVERRIDES=$TG_OVERRIDES} ${VLLM_MEM:+-e VLLM_MEM=$VLLM_MEM} \
      ${VLLM_MAX_SEQS:+-e VLLM_MAX_SEQS=$VLLM_MAX_SEQS} ${2:+-e LIMIT=$2} \
      "$VLLM_IMAGE" bash /bucket/code/scripts/hfjobs/tg_synth_job.sh ;;
  tg-train)
    "$0" push-code
    hf jobs run --detach --flavor "${TRAIN_FLAVOR:-a100-large}" --timeout "${TIMEOUT:-12h}" \
      --name "socialmt-${RUN:-tg-sft-e2b}" -v "$MOUNT" \
      -e TG_WORK="${TG_WORK:-work_tg}" -e TRAIN_CONFIG="${TRAIN_CONFIG:-configs/tg/train_e2b.yaml}" \
      -e RUN="${RUN:-tg-sft-e2b}" -e JOBTAG="$(date +%s)" ${2:+-e MAX_STEPS=$2} \
      ${EVAL_PER_LANG:+-e EVAL_PER_LANG=$EVAL_PER_LANG} ${SKIP_TRAIN:+-e SKIP_TRAIN=$SKIP_TRAIN} \
      ${SKIP_EVAL:+-e SKIP_EVAL=$SKIP_EVAL} \
      "$TORCH_IMAGE" bash /bucket/code/scripts/hfjobs/tg_train_eval_job.sh ;;
  *) sed -n '2,22p' "$0"; exit 1 ;;
esac
