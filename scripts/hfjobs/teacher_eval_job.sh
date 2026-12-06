#!/usr/bin/env bash
# Job C (image vllm/vllm-openai): score the teacher on the same test sets as base and SFT.
# Serves the teacher with vLLM, reuses the base/SFT hypotheses cached by train_eval_job.sh
# (outputs/eval-$RUN), and writes one report with all systems to outputs/eval-teacher.
# Env: TEACHER (default google/gemma-4-31B-it), RUN (default sft-e4b), EVAL_PER_LANG (default 100)
source "$(dirname "$0")/common.sh"
TEACHER=${TEACHER:-google/gemma-4-31B-it}
RUN=${RUN:-sft-e4b}
install_code
[ -f "$BUCKET/assets/mt5-tokenizer/tokenizer.json" ] && export METRICX_TOKENIZER="$BUCKET/assets/mt5-tokenizer"
pip install -q --no-deps . && pip install -q regex sentencepiece protobuf pyyaml sacrebleu

WORK=/tmp/work; OUT=/tmp/eval-teacher; mkdir -p "$WORK" "$OUT"
cp "$BUCKET/work/eval_wmt24pp.jsonl" "$BUCKET/work/test_native.jsonl" "$WORK/"
cp "$BUCKET/outputs/eval-$RUN"/hyp.*.jsonl "$OUT/"   # base + SFT generations, not regenerated

nvidia-smi --query-gpu=name,memory.total --format=csv
vllm serve "$TEACHER" --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization "${VLLM_MEM:-0.70}" --max-num-seqs 256 \
  --enable-prefix-caching --port 8000 > /tmp/vllm.log 2>&1 &
python - <<'PY'
import time, urllib.request, sys
for i in range(240):
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=5); print("vLLM ready", flush=True); sys.exit(0)
    except Exception:
        time.sleep(10)
print(open("/tmp/vllm.log").read()[-5000:]); sys.exit(1)
PY

cat > /tmp/eval.yaml <<YML
output_dir: $OUT
max_per_lang: ${EVAL_PER_LANG:-100}
metricx_model: google/metricx-24-hybrid-xl-v2p6-bfloat16
metricx_batch_size: 32
test_sets:
  wmt24pp: $WORK/eval_wmt24pp.jsonl
  native: $WORK/test_native.jsonl
systems:
  - {name: base, backend: hf, model_id: unused}
  - {name: $RUN, backend: hf, model_id: unused}
  - {name: teacher, backend: openai, base_url: "http://localhost:8000/v1", model: $TEACHER, max_concurrency: 128}
  - {name: teacher-styleguide, backend: openai, base_url: "http://localhost:8000/v1", model: $TEACHER,
     max_concurrency: 128, system_prompt: teacher_style_guide}
YML
python -m socialmt.evaluate --config /tmp/eval.yaml 2>&1 | tee /tmp/eval.log
mkdir -p "$BUCKET/outputs/eval-teacher" "$BUCKET/outputs/logs"
cp -r "$OUT"/. "$BUCKET/outputs/eval-teacher/"
cp /tmp/eval.log "$BUCKET/outputs/logs/eval-teacher-$JOBTAG.log"
tail -c 200000 /tmp/vllm.log > "$BUCKET/outputs/logs/vllm-eval-teacher-$JOBTAG.log"
echo "[job] done"
