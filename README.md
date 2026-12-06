# Gemmatranslate4: social media → English QLoRA for Gemma 4

A QLoRA adapter for **Gemma 4** that translates social-media posts, chats, comments and
other informal messages **into English**. It keeps tone, slang, sarcasm, emojis,
@mentions, #hashtags, URLs and line breaks.

The recipe brings the lessons of **TranslateGemma**, Google's Gemma 3 translation models
([arXiv:2601.09012](https://arxiv.org/abs/2601.09012)), down to a single-GPU QLoRA run, and
follows the Gemma 4 tuning guide at <https://gemma.ai/tuning/>.
**[docs/LESSONS.md](docs/LESSONS.md)** maps every lesson to the code that applies it.

```
 collect ──► synth ──────────────────────► build ──► train_sft ──► evaluate ──► merge
 native      teacher best-of-N             mix +     QLoRA         MetricX-24    bf16 merge
 posts,      + social checks               mask +    (Gemma 4      + chrF +      → vLLM / GGUF
 threads,    + MetricX-24-QE pick          tokenize  E4B / 12B)    social checks
 human pairs + LLM judge filter                          │
                                                         └──► train_grpo (optional RL, QE rewards)
```

## Recipe at a glance

| | |
|---|---|
| Base | `google/gemma-4-E4B-it` (default) or `google/gemma-4-12B-it` |
| Method | QLoRA: NF4 + double quant, bf16 compute; LoRA r=32, α=64, dropout 0 on q/k/v/o/gate/up/down of the **text decoder only** |
| Data | ~20k native social posts and threads in ~30 languages (tweets, Weibo, oasst2 user messages) translated by a teacher (`gemma-4-31B-it`) with best-of-8 MetricX-24-QE selection, social-media invariant checks and a cross-family LLM judge; plus human Hinglish→English chat, 3% English passthrough and 15% general-chat replay |
| Prompt | TranslateGemma's prompt plus one register sentence. The same prompt is used everywhere, with prompt tokens masked from the loss |
| Training | LR 1e-4 cosine, 5% warmup, effective batch 32, 2 epochs, paged AdamW 8-bit, wd 0.01, grad-norm 1.0; best checkpoint by validation loss |
| Eval | WMT24++ *social* domain reversed to xx→en (human refs), plus held-out native posts (QE). MetricX-24, chrF, and pass rates for mentions, URLs, emojis, commentary, answering and untranslated output |

## Quickstart

Needs a CUDA GPU with bf16 (RTX 30xx+/L4/A100/H100). E4B QLoRA fits in about 12 GB and
12B in about 18 GB. MetricX-24-XL for filtering/eval needs about 8 GB more, or use the
`large` variant.

```bash
pip install -e ".[gpu,test]"
export HF_TOKEN=...            # teacher/judge via Hugging Face Inference Providers (or point
                               # synth.teacher.base_url at your own vLLM / any OpenAI-compatible API)

python -m socialmt.collect   --config configs/data.yaml    # ~1 min: download, clean, dedupe, sample
python -m socialmt.synth     --config configs/data.yaml --limit 50   # look at work/synthetic*.jsonl first!
python -m socialmt.synth     --config configs/data.yaml    # full run (resumable)
python -m socialmt.build     --config configs/data.yaml    # mix + tokenize -> work/sft/
python -m socialmt.train_sft --config configs/train_e4b.yaml
python -m socialmt.evaluate  --config configs/eval.yaml    # -> outputs/eval/report.md
python -m socialmt.merge --base google/gemma-4-E4B-it --adapter outputs/sft-e4b --out outputs/merged-e4b

python -m socialmt.translate --adapter outputs/sft-e4b "jajaja no mames wey 😭 @ana #lunes"
```

Optional RL stage, after SFT: `python -m socialmt.train_grpo --config configs/grpo_e4b.yaml`,
then add `outputs/grpo-e4b` as a system in `configs/eval.yaml`.

`pytest` runs the unit tests. The tokenization tests download the Gemma 4 tokenizers and
check that training prefixes match inference exactly.

## Running on Hugging Face Jobs

`scripts/hfjobs/run.sh` runs the GPU stages as HF Jobs. Code and data sit in one private
bucket mounted read-write at `/bucket`, so the jobs need no token of their own.

```bash
hf buckets create socialmt --private
python -m socialmt.collect --config configs/data.yaml
scripts/hfjobs/run.sh push-code && scripts/hfjobs/run.sh push-assets && scripts/hfjobs/run.sh push-work
scripts/hfjobs/run.sh synth            # H200: vLLM serves gemma-4-31B-it as teacher + MetricX-QE (~$5/h)
scripts/hfjobs/run.sh pull-work
python -m socialmt.judge --config configs/data.yaml    # cross-family judge via HF router
python -m socialmt.build --config configs/data.yaml
scripts/hfjobs/run.sh push-work
scripts/hfjobs/run.sh train            # L40S: QLoRA SFT + base-vs-SFT eval (~$1.80/h)
scripts/hfjobs/run.sh pull-outputs     # outputs/sft-e4b (adapter), outputs/eval-sft-e4b/report.md
```

Jobs write progress to the bucket every 5–10 minutes, and synth resumes where it
stopped. `run.sh synth 200` or `run.sh train 20` runs a small pilot first.

## Using the model

The prompt is part of the model. Always go through `socialmt.prompt.build_messages`, or
`socialmt.translate`, which uses it:

```python
from socialmt.prompt import build_messages
messages = build_messages(post_text, source_lang="pt-BR")   # or "auto" / None if unknown
# apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)
# greedy decoding; stop on <turn|> (106) and <eos> (1)
```

## Bring your own data

The closest data to your real traffic matters most. Add it in `configs/data.yaml`:

* `jsonl_monolingual`: `{"text": ..., "lang": "ja" | "auto"}` lines. The teacher
  translates them, and the checks and QE filter clean them up.
* `jsonl_parallel`: `{"source": ..., "target": ..., "source_lang": ...}` human
  translations, used as-is.

A few hundred human-translated posts from your own domain also make the best eval set.
Add them under `eval.test_sets`.

## Layout

```
configs/           data.yaml, train_e4b.yaml, train_12b.yaml, grpo_e4b.yaml, eval.yaml
docs/LESSONS.md    lessons → design decisions
src/socialmt/
  prompt.py        the one prompt + Gemma 4 rendering
  tokenization.py  pre-tokenized examples with completion mask (empty-thought-block fix)
  checks.py        social-media invariants (mentions, URLs, emojis, commentary, answering…)
  metricx.py       MetricX-24 (QE + reference) without the metricx repo
  teacher.py       OpenAI-compatible teacher + judge, teacher style guide
  sources.py       dataset loaders (tweets, Weibo, oasst2, Hinglish, WMT24++, SmolTalk, JSONL)
  collect.py  synth.py  build.py  train_sft.py  train_grpo.py  evaluate.py  merge.py  translate.py
tests/
```

## Licenses

The fine-tuned model is subject to the Gemma terms of use. Check each dataset's license
before redistributing derived data. For example, `cardiffnlp/*` and `weibo_senti_100k`
have research-oriented terms, oasst2 is Apache-2.0, and cmu_hinglish_dog is CC-BY-SA.
Teacher outputs are subject to the teacher model's terms. The default teacher is a Gemma
model, chosen for that reason.
