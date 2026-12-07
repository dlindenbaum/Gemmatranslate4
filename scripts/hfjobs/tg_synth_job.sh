#!/usr/bin/env bash
# Replication Job A (image vllm/vllm-openai): serve the Gemma 4 31B teacher with vLLM,
# then source pre-selection + best-of-N + MetricX-24-QE selection (socialmt.synth) and
# the LLM formatting filter (socialmt.tg.format_filter). Resumable: partial outputs are
# synced to the bucket every 5 minutes and picked up by the next run.
# Env: TG_WORK (bucket work dir, default work_tg), TG_OVERRIDES (optional yaml merged onto
#      configs/tg/data.yaml, e.g. configs/tg/pilot.yaml), TEACHER, LIMIT, VLLM_MEM
source "$(dirname "$0")/common.sh"
TEACHER=${TEACHER:-google/gemma-4-31B-it}
TG_WORK=${TG_WORK:-work_tg}
install_code
[ -f "$BUCKET/assets/mt5-tokenizer/tokenizer.json" ] && export METRICX_TOKENIZER="$BUCKET/assets/mt5-tokenizer"
pip install -q --no-deps . && pip install -q regex sentencepiece protobuf pyyaml sacrebleu

if [ -n "${TG_OVERRIDES:-}" ]; then merged_config configs/tg/data.yaml "$TG_OVERRIDES" /tmp/data.yaml
else cp configs/tg/data.yaml /tmp/data.yaml; fi
WORK=/tmp/$TG_WORK; mkdir -p "$WORK"
sed -i "s#^work_dir:.*#work_dir: $WORK#; s#model: google/gemma-4-31B-it#model: $TEACHER#" /tmp/data.yaml
for f in mono.jsonl preselect_scored.jsonl preselected.jsonl synthetic_bon.jsonl synthetic_rejected.jsonl \
         synthetic.jsonl format_rejected.jsonl; do
  [ -f "$BUCKET/$TG_WORK/$f" ] && cp "$BUCKET/$TG_WORK/$f" "$WORK/" || true   # resume
done

nvidia-smi --query-gpu=name,memory.total --format=csv
vllm serve "$TEACHER" --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization "${VLLM_MEM:-0.70}" --max-num-seqs "${VLLM_MAX_SEQS:-512}" \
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

mkdir -p "$BUCKET/$TG_WORK" "$BUCKET/outputs/logs"
start_sync_loop "$WORK" "$BUCKET/$TG_WORK" 300
T0=$(date +%s)
python -m socialmt.synth --config /tmp/data.yaml ${LIMIT:+--limit $LIMIT} 2>&1 | tee /tmp/synth.log
T1=$(date +%s)
python -m socialmt.tg.format_filter --config /tmp/data.yaml 2>&1 | tee -a /tmp/synth.log
T2=$(date +%s)
echo "[job] timing: synth $((T1-T0))s, format filter $((T2-T1))s" | tee -a /tmp/synth.log
grep -E "throughput|Avg prompt|Avg generation" /tmp/vllm.log | tail -5 | tee -a /tmp/synth.log || true
kill "$SYNC_PID" || true
cp "$WORK"/*.jsonl "$BUCKET/$TG_WORK/"
cp /tmp/synth.log "$BUCKET/outputs/logs/tg-synth-$JOBTAG.log"; tail -c 200000 /tmp/vllm.log > "$BUCKET/outputs/logs/tg-vllm-$JOBTAG.log"
echo "[job] tg synth done"
