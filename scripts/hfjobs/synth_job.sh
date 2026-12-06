#!/usr/bin/env bash
# Job A (image vllm/vllm-openai): serve the teacher with vLLM on the job GPU, then run
# best-of-N sampling + social checks + MetricX-24-QE selection. Judge is deferred
# (run `python -m socialmt.judge` afterwards, outside the job).
# Env: TEACHER (default google/gemma-4-31B-it), LIMIT (optional smoke-test size),
#      VLLM_MEM (gpu-memory-utilization for vLLM, default 0.70; MetricX uses the rest)
source "$(dirname "$0")/common.sh"
TEACHER=${TEACHER:-google/gemma-4-31B-it}
install_code
[ -f "$BUCKET/assets/mt5-tokenizer/tokenizer.json" ] && export METRICX_TOKENIZER="$BUCKET/assets/mt5-tokenizer"
pip install -q --no-deps . && pip install -q regex sentencepiece protobuf pyyaml sacrebleu

WORK=/tmp/work; mkdir -p "$WORK"
cp "$BUCKET/work/mono.jsonl" "$WORK/"
for f in synthetic_qe.jsonl synthetic_rejected.jsonl; do
  [ -f "$BUCKET/work/$f" ] && cp "$BUCKET/work/$f" "$WORK/" || true   # resume
done

nvidia-smi --query-gpu=name,memory.total --format=csv
vllm serve "$TEACHER" --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization "${VLLM_MEM:-0.70}" --max-num-seqs 512 \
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

merged_config configs/data.yaml configs/hfjobs/synth.yaml /tmp/data.yaml
sed -i "s#__TEACHER__#$TEACHER#" /tmp/data.yaml
mkdir -p "$BUCKET/work" "$BUCKET/outputs/logs"
start_sync_loop "$WORK" "$BUCKET/work" 300
python -m socialmt.synth --config /tmp/data.yaml ${LIMIT:+--limit $LIMIT} 2>&1 | tee /tmp/synth.log
kill "$SYNC_PID" || true
cp "$WORK"/synthetic*.jsonl "$BUCKET/work/"
cp /tmp/synth.log "$BUCKET/outputs/logs/synth-$JOBTAG.log"; tail -c 200000 /tmp/vllm.log > "$BUCKET/outputs/logs/vllm-$JOBTAG.log"
echo "[job] synth done"
