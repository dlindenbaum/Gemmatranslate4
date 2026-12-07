# Replicating TranslateGemma on Gemma 4 (into English)

Goal: rebuild the TranslateGemma recipe (arXiv:2601.09012) on Gemma 4 E2B for every
TranslateGemma source language into English, and compare against
`google/translategemma-4b-it` on WMT24++. Run in stages, with a check-in before each
large spend.

## Recipe: paper vs. this replication

| Step | TranslateGemma (Gemma 3) | Here (Gemma 4 E2B, xx→en) |
|---|---|---|
| Prompt | Figure 3, one fixed prompt for training, eval and inference | Same wording, byte-identical to the released chat template (`prompt_style: translategemma`; note the line break after "cultural sensitivities." that Figure 3 does not show) |
| Languages | WMT24++ (55 pairs) + 30 more synthetic pairs + SMOL/GATITOS long tail | The same 80 synthetic source languages (`tg/langs.py`) + every SMOL/GATITOS `xx_en` language, all into English |
| Monolingual sources | MADLAD-400, 1M sampled per pair over length buckets | MADLAD-400 first shard, streamed; 10k pool per language (1/100), even over 5 sentence buckets + 2 blob buckets |
| Sentences + blobs | Both; blobs up to 512 tokens | 70% single lines/sentences (4–256 tokens), 30% multi-line blobs (128–512 tokens) |
| Pre-selection | 2 Gemini 2.5 Flash samples (greedy, T=1); keep largest MetricX-24-QE gain | Same with the teacher; keep the top 20% per language (10k → 2k) |
| Best-of-N | 128 samples, best MetricX-24-QE | 32 samples + greedy + the 2 pre-selection samples, best MetricX-24-QE (hybrid-XL) |
| Teacher | Gemini 2.5 Flash | Gemma 4 31B-it, self-hosted in vLLM, no system prompt (Gemini's terms bar training competing models on its output) |
| Formatting filter | Gemini 2.5 Flash | Gemma 4 31B yes/no check (`tg/format_filter.py`), after cheap rule checks (no commentary, nothing dropped, length sanity) |
| Human data | SMOL (123 langs) + GATITOS (170), SFT only | Same datasets, `xx_en` files (source = xx text, target = English) |
| Generic data | 30% of the SFT mix | 30% SmolTalk (open, instruction-following) |
| SFT | Full fine-tuning, embeddings frozen, AdaFactor, LR 1e-4, batch 64, 200k steps | Same, except fp32 master weights + bf16 autocast, constant LR after 2% warmup (the paper gives no schedule), ~1 epoch (a few thousand steps at this scale). Frozen: token embeddings (tied output layer), per-layer embeddings, vision/audio towers. 1.88B of 5.1B parameters train |
| RL | MetricX-24-XXL-QE, Gemma-AutoMQM-QE, chrF vs. synthetic refs, naturalness autorater, generalist reward model | Planned: MetricX-24-QE, chrF×2 vs. synthetic refs, LLM-judge span rewards in place of AutoMQM/naturalness; no generalist RM |
| Eval | WMT24++ 55 pairs, MetricX-24 + COMET-22; MQM on WMT25 | WMT24++ 55 pairs **reversed to xx→en**, all four domains, MetricX-24 (ref + QE), COMET-22, chrF; baselines: base E2B, TranslateGemma-4B, the 31B teacher |

Caveat on the xx→en eval: WMT24++ was translated *from* English, so our sources are
professional translations and the references are the English originals.

## Running it

```
# 1. sources (local is fine; MADLAD is streamed)
python -m socialmt.tg.collect --config configs/tg/data.yaml        # -> work_tg/
# 2. teacher data on an H200: preselect, best-of-N, MetricX-QE, formatting filter
TG_WORK=work_tg scripts/hfjobs/run.sh tg-push-work
TG_WORK=work_tg scripts/hfjobs/run.sh tg-synth
TG_WORK=work_tg scripts/hfjobs/run.sh tg-pull-work
# 3. mix + tokenize (30% replay, Figure-3 prompt), then train + evaluate
python -m socialmt.build --config configs/tg/data.yaml
TG_WORK=work_tg scripts/hfjobs/run.sh tg-push-work
scripts/hfjobs/run.sh tg-train
```

The pilot uses the same commands with `configs/tg/pilot.yaml` merged on top
(`TG_WORK=work_tg_pilot TG_OVERRIDES=configs/tg/pilot.yaml`): German and Swahili,
600-source pools, about 200 kept sources per language.

COMET-22 runs in its own venv (`scripts/comet_score.py`) because `unbabel-comet` pins
`transformers<5`.

## Pilot (German + Swahili, 2026-12-07)

Data: 600-source MADLAD pools per language; pre-selection kept 408; best-of-32 found a
valid candidate for 404; the formatting filter kept 368 (it caught teacher notes such as
"***Note: The original German text is fragmented..." that MetricX-QE had ranked best,
translated hashtags and merged lines). The teacher turned single line breaks into blank
lines in 73 of 163 multi-line blobs, mostly missed by the LLM filter, so blank lines the
source does not have are now collapsed by rule (`checks.match_line_breaks`). SFT mix:
368 synthetic + 1,527 SMOL (sw) + 30% SmolTalk = 2,705 examples, 2 epochs, ~84 steps.

WMT24++ xx->en, 200 segments per pair (docs/results/eval-tg-pilot2-e2b.md), paired
bootstrap 95% CIs:

| system | MetricX↓ | COMET-22↑ | chrF↑ |
|---|---|---|---|
| base E2B | 4.370 | 0.810 | 55.1 |
| pilot E2B (full FT) | 4.236 (−0.13 [−0.26, −0.01]) | 0.817 (+0.007 [0.003, 0.011]) | 55.8 |
| TranslateGemma-4B | 4.002 | 0.803 | 53.1 |

TranslateGemma-4B leads on MetricX but trails both E2B models on COMET-22 and chrF: it
was RL-tuned on MetricX, which is why TranslateGemma reports a second metric.

**Optimizer lesson.** The first pilot model hallucinated (MetricX 6.33). TranslateGemma's
"AdaFactor, LR 1e-4" is Kauldron/optax Adafactor, whose `multiply_by_parameter_scale`
makes steps relative to each weight's RMS. transformers' `optim="adafactor"` hard-codes
`scale_parameter=False`, i.e. absolute steps 20-50x larger. `train_sft.py` now builds the
optax-equivalent optimizer (`adafactor_scale_parameter: true`).

**Throughput.** Teacher (31B, bf16, one H200, 70% of memory for vLLM): ~2,400 output
tokens/s, KV-cache bound (99% used, thousands of requests waiting); ~110 output tokens
per translation. Full FT of E2B: 9.3 examples/s on one A100 80GB.

**Gated model in jobs.** google/translategemma-* is gated and HF Jobs carry no token;
the job reads a copy from the private bucket (`assets/translategemma-4b-it`).

## Status

- Phase 0 (code + pilot): done.
- Phase 1 (data, ~1/10 scale): waiting for approval; see the cost options in the chat log.
