#!/usr/bin/env bash
# Job B (image pytorch/pytorch:*-runtime): QLoRA SFT, then base-vs-SFT evaluation.
# Env: TRAIN_CONFIG (default configs/train_e4b.yaml), RUN (output name, default sft-e4b),
#      MAX_STEPS (optional smoke test), SKIP_TRAIN=1 / SKIP_EVAL=1, EVAL_PER_LANG (default 100)
source "$(dirname "$0")/common.sh"
TRAIN_CONFIG=${TRAIN_CONFIG:-configs/train_e4b.yaml}
RUN=${RUN:-sft-e4b}
install_code
[ -f "$BUCKET/assets/mt5-tokenizer/tokenizer.json" ] && export METRICX_TOKENIZER="$BUCKET/assets/mt5-tokenizer"
pip install -q "transformers==5.26.0" "trl==1.19.0" "peft==0.22.0" accelerate datasets \
  bitsandbytes sacrebleu regex sentencepiece protobuf pyyaml openai tensorboard huggingface_hub
pip install -q --no-deps .
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers, trl, peft; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, trl.__version__, peft.__version__)"

WORK=/tmp/work; OUT=/tmp/outputs/$RUN; mkdir -p "$WORK" "$OUT" "$BUCKET/outputs/logs"
cp -r "$BUCKET/work/sft" "$WORK/"
cp "$BUCKET/work/eval_wmt24pp.jsonl" "$BUCKET/work/test_native.jsonl" "$WORK/" 2>/dev/null || true

if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  cat > /tmp/train_over.yaml <<YML
work_dir: $WORK
output_dir: $OUT
YML
  merged_config "$TRAIN_CONFIG" /tmp/train_over.yaml /tmp/train.yaml
  start_sync_loop "$OUT" "$BUCKET/outputs/$RUN" 600
  python -m socialmt.train_sft --config /tmp/train.yaml ${MAX_STEPS:+--max-steps $MAX_STEPS} 2>&1 | tee /tmp/train.log
  kill "$SYNC_PID" || true
  mkdir -p "$BUCKET/outputs/$RUN"
  # adapter + tokenizer + summary + tensorboard logs (skip intermediate checkpoints)
  find "$OUT" -maxdepth 1 -type f -exec cp {} "$BUCKET/outputs/$RUN/" \;
  [ -d "$OUT/runs" ] && cp -r "$OUT/runs" "$BUCKET/outputs/$RUN/" || true
  cp /tmp/train.log "$BUCKET/outputs/logs/train-$RUN-$JOBTAG.log"
else
  mkdir -p "$OUT" && cp -r "$BUCKET/outputs/$RUN"/. "$OUT"/
fi

if [ "${SKIP_EVAL:-0}" != "1" ]; then
  BASE=$(python -c "import yaml;print(yaml.safe_load(open('$TRAIN_CONFIG'))['model_id'])")
  cat > /tmp/eval.yaml <<YML
output_dir: /tmp/eval-$RUN
max_per_lang: ${EVAL_PER_LANG:-100}
metricx_model: google/metricx-24-hybrid-xl-v2p6-bfloat16
metricx_batch_size: 32
test_sets:
  wmt24pp: $WORK/eval_wmt24pp.jsonl
  native: $WORK/test_native.jsonl
systems:
  - {name: base, backend: hf, model_id: $BASE, batch_size: 32}
  - {name: $RUN, backend: hf, model_id: $BASE, adapter: $OUT, batch_size: 32}
YML
  python -m socialmt.evaluate --config /tmp/eval.yaml 2>&1 | tee /tmp/eval.log
  mkdir -p "$BUCKET/outputs/eval-$RUN" && cp -r /tmp/eval-$RUN/. "$BUCKET/outputs/eval-$RUN/"
  cp /tmp/eval.log "$BUCKET/outputs/logs/eval-$RUN-$JOBTAG.log"
fi
echo "[job] done"
