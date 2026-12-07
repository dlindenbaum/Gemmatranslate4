#!/usr/bin/env bash
# Replication Job B (image pytorch/pytorch:*-runtime): full fine-tuning of Gemma 4 E2B
# (embeddings frozen, AdaFactor) on <TG_WORK>/sft, then WMT24++ xx->en evaluation of
# base E2B, the fine-tuned model and google/translategemma-4b-it with MetricX-24,
# MetricX-24-QE, chrF and COMET-22.
# Env: TG_WORK (default work_tg), TRAIN_CONFIG (default configs/tg/train_e2b.yaml),
#      RUN (default tg-sft-e2b), MAX_STEPS, SKIP_TRAIN=1 / SKIP_EVAL=1, EVAL_PER_LANG (default 200)
source "$(dirname "$0")/common.sh"
TG_WORK=${TG_WORK:-work_tg}
TRAIN_CONFIG=${TRAIN_CONFIG:-configs/tg/train_e2b.yaml}
RUN=${RUN:-tg-sft-e2b}
install_code
[ -f "$BUCKET/assets/mt5-tokenizer/tokenizer.json" ] && export METRICX_TOKENIZER="$BUCKET/assets/mt5-tokenizer"
pip install -q "transformers==5.26.0" "trl==1.19.0" "peft==0.22.0" accelerate datasets \
  sacrebleu regex sentencepiece protobuf pyyaml openai tensorboard huggingface_hub torchvision
pip install -q --no-deps .
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, transformers, trl; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, trl.__version__)"

WORK=/tmp/work; OUT=/tmp/outputs/$RUN; mkdir -p "$WORK" "$OUT" "$BUCKET/outputs/logs"
cp -r "$BUCKET/$TG_WORK/sft" "$WORK/"
cp "$BUCKET/$TG_WORK/eval_wmt24pp.jsonl" "$WORK/"

if [ "${SKIP_TRAIN:-0}" != "1" ]; then
  printf 'work_dir: %s\noutput_dir: %s\n' "$WORK" "$OUT" > /tmp/train_over.yaml
  merged_config "$TRAIN_CONFIG" /tmp/train_over.yaml /tmp/train.yaml
  T0=$(date +%s)
  python -m socialmt.train_sft --config /tmp/train.yaml ${MAX_STEPS:+--max-steps $MAX_STEPS} 2>&1 | tee /tmp/train.log
  echo "[job] training took $(( $(date +%s) - T0 ))s" | tee -a /tmp/train.log
  mkdir -p "$BUCKET/outputs/$RUN"
  # final (best) weights + tokenizer + summary + tensorboard logs; no intermediate checkpoints
  find "$OUT" -maxdepth 1 -type f -exec cp {} "$BUCKET/outputs/$RUN/" \;
  [ -d "$OUT/runs" ] && cp -r "$OUT/runs" "$BUCKET/outputs/$RUN/" || true
  cp /tmp/train.log "$BUCKET/outputs/logs/train-$RUN-$JOBTAG.log"
else
  mkdir -p "$OUT" && cp -r "$BUCKET/outputs/$RUN"/. "$OUT"/
fi

if [ "${SKIP_EVAL:-0}" != "1" ]; then
  BASE=$(python -c "import yaml;print(yaml.safe_load(open('$TRAIN_CONFIG'))['model_id'])")
  EV=/tmp/eval-$RUN; mkdir -p "$EV"
  # google/translategemma-* is gated and jobs carry no HF token: use the bucket copy
  # (hf download google/translategemma-4b-it, then sync to assets/translategemma-4b-it).
  TG4B=google/translategemma-4b-it
  [ -f "$BUCKET/assets/translategemma-4b-it/config.json" ] && TG4B="$BUCKET/assets/translategemma-4b-it"
  cp "$BUCKET/outputs/eval-$RUN"/hyp.*.jsonl "$EV/" 2>/dev/null || true   # reuse cached generations
  cat > /tmp/eval.yaml <<YML
output_dir: $EV
prompt_style: translategemma
max_per_lang: ${EVAL_PER_LANG:-200}
metricx_model: google/metricx-24-hybrid-xl-v2p6-bfloat16
metricx_batch_size: 32
test_sets:
  wmt24pp: $WORK/eval_wmt24pp.jsonl
systems:
  - {name: base-e2b, backend: hf, model_id: $BASE, batch_size: 32}
  - {name: $RUN, backend: hf, model_id: $OUT, batch_size: 32}
  - {name: translategemma-4b, backend: hf, model_id: $TG4B, batch_size: 32, chat_format: translategemma}
YML
  python -m socialmt.evaluate --config /tmp/eval.yaml 2>&1 | tee /tmp/eval.log \
    || echo "[job] evaluate failed" | tee -a /tmp/eval.log
  mkdir -p "$BUCKET/outputs/eval-$RUN" && cp -r "$EV"/. "$BUCKET/outputs/eval-$RUN/"   # keep partial results
  # COMET-22 needs transformers<5: separate venv on top of the image's torch.
  # (virtualenv bundles pip; the image's python has no ensurepip for `python -m venv`)
  pip install -q virtualenv && python -m virtualenv -q --system-site-packages /tmp/comet \
    && /tmp/comet/bin/pip install -q unbabel-comet \
    && /tmp/comet/bin/python scripts/comet_score.py "$EV" 2>&1 | tee -a /tmp/eval.log \
    && python -m socialmt.evaluate --render-only "$EV" > /dev/null || echo "[job] COMET step failed" | tee -a /tmp/eval.log
  mkdir -p "$BUCKET/outputs/eval-$RUN" && cp -r "$EV"/. "$BUCKET/outputs/eval-$RUN/"
  cp /tmp/eval.log "$BUCKET/outputs/logs/eval-$RUN-$JOBTAG.log"
fi
echo "[job] done"
