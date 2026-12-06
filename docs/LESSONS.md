# Lessons applied: TranslateGemma + gemma.ai/tuning → social-media QLoRA

This project carries the recipe behind **TranslateGemma**, Google's Gemma 3 translation
models (*TranslateGemma Technical Report*, arXiv:2601.09012, Jan 2026), over to a much
smaller job: one QLoRA adapter on **Gemma 4** that translates social-media and
informal-communication text *into English*. The fine-tuning mechanics follow the Gemma 4
tuning guide at https://gemma.ai/tuning/ (best-practices, qlora, datasets-formatting,
custom-chat-template and export pages).

Each lesson below gives the finding, its source, and what this repo does about it.

---

## A. Lessons from TranslateGemma (Gemma 3)

| # | What TranslateGemma did / found | Where | What we do |
|---|---|---|---|
| A1 | **One fixed prompt** for data generation, training, eval *and* inference. The prompt names the source and target language with codes and ends with *"Produce only the {target} translation, without any additional explanations or commentary. Please translate the following {source} text into {target}:\n\n\n{text}"*. | §5.2, Fig. 3; model card chat template | `prompt.py` keeps that wording and structure and adds one register sentence for social media. The same function feeds the teacher, the SFT data, eval and the CLI. |
| A2 | **Synthetic data from a stronger model with best-of-N + QE selection.** 128 Gemini 2.5 Flash samples per source; keep the best by **MetricX-24-QE**. | §2.1 | `synth.py`: N samples (default 8) plus a greedy output from an OpenAI-compatible teacher (default `google/gemma-4-31B-it`), then MetricX-24-QE selection. |
| A3 | **Source pre-selection**: greedy vs. one T=1 sample. Keep the sources where sampling helps most, as a 2-sample stand-in for "benefits from 128-sample QE decoding". | §2.1 | `synth.preselect` (`synth.preselect.enabled`). Off by default; turn it on when you have many more sources than you need. |
| A4 | **Length-bucketed source sampling**, plus both *single segments* and *text blobs up to 512 tokens*. | §2.1 | `collect.stratified_sample` (length buckets) and `collect.make_threads` (2–5 post threads, ≤1500 chars). |
| A5 | **Extra formatting filter** (LLM-based) after QE selection, to drop formatting problems and wrong translations. | §2.1 | Deterministic social-media checks (`checks.py`) **plus** an LLM judge from a *different* model family (accuracy / register / naturalness / format). Two-tier gate: QE ≤ 5 needs judge ≥ 4 on every criterion; 5 < QE ≤ 10 needs a perfect judge score. In smoke tests, MetricX-QE alone rejected good translations of slangy ru/pt posts (QE 5.3–7.2) and kept a zh name error near the boundary. Requiring both signals fixed both cases. |
| A6 | **Human parallel data** added for diversity and script coverage (SMOL, GATITOS). | §2.2 | Human code-mixed Hinglish chat (`cmu_hinglish_dog`) plus a `jsonl_parallel` hook for your own human translations. |
| A7 | **30% generic instruction-following data** in SFT, to avoid overfitting to translation and keep general ability. | §2.4 | General chat replay from SmolTalk. Default **15%**, because LoRA forgets less and the Gemma 4 guide recommends 5–15% replay for LoRA SFT (see B6). Raise it if the adapter starts "answering" posts. |
| A8 | **Freeze embeddings**: preliminary experiments showed it helped languages and scripts *not* covered by the SFT mix. | §3 | LoRA leaves embeddings (and Gemma 4 E2B/E4B per-layer embeddings) frozen by construction. We never add `embed_tokens` to `modules_to_save`. |
| A9 | **SFT hyperparameters**: LR 1e-4, batch 64, Adafactor, 200k steps, full fine-tuning. | §3 | LR **1e-4** kept (lower end of the guide's LoRA range); effective batch 32; paged AdamW 8-bit; 2 epochs. |
| A10 | **RL after SFT** with an ensemble of rewards: MetricX-QE (`5 − score`), AutoMQM-QE (token-level), chrF vs. synthetic reference (×2), naturalness autorater (token-level), generalist RM. RL used the SFT translation data without the human-only sets. | §4 | Optional `train_grpo.py`: MetricX-QE (`5 − score`), chrF×2 and a social-check penalty, sequence-level only, prompts taken only from synthetic data. Token-level rewards are left out (they need a custom RL algorithm). |
| A11 | **Evaluate with MetricX-24 plus a metric not optimized for** (COMET-22), per language. | §5.1 | MetricX-24 (ref + QE) plus chrF, per-language tables, base vs. tuned with identical prompts and greedy decoding. |
| A12 | **Averages hide regressions.** Human MQM found **Japanese→English got worse** while metrics improved, caused by **named-entity mistranslation**. | §6 | Per-language reporting; check columns for entities we can verify (@mentions, URLs, hashtags, numbers); a judge criterion for names. The teacher style guide tells it to keep or romanize names, never translate them word-for-word. **Read the per-language table and some ja/zh/ko outputs before shipping.** |
| A13 | **Capacity matters**: TranslateGemma-12B beat base Gemma-3-27B, and the 4B gained little on harder tasks (image translation). | §5, §5.3 | `configs/train_12b.yaml` is provided. Start with E4B for iteration speed and move to 12B if E4B plateaus. |
| A14 | **The base model's other skills survived** (image translation improved with no multimodal training). | §5.3 | We keep the multimodal architecture (`AutoModelForMultimodalLM`) and only adapt text-decoder projections. Vision and audio towers are untouched, so the merged model serves like the original. |

## B. Lessons from gemma.ai/tuning (Gemma 4)

| # | Guide advice | What we do |
|---|---|---|
| B1 | Start from the **`-it`** checkpoint for SFT. | `google/gemma-4-E4B-it` / `-12B-it`. |
| B2 | QLoRA: **NF4, double quant, bf16 compute, bf16 quant storage**; LoRA on **all 7 projections** ("Q and V only is insufficient"); exclude vision/audio towers. | `modeling.py`. The target regex is anchored on `language_model`, because the vision tower also has `q_proj`/`down_proj`; this was verified against the E4B safetensors index. |
| B3 | Rank: r=16 for format/tone, **r=32** for domain shift (good default), alpha = r or 2r. LoRA dropout 0. | r=32, alpha=64, dropout 0. |
| B4 | LoRA SFT: LR 1e-4–2e-4, effective batch 16–32, cosine, 3–5% warmup, 1–3 epochs, 8-bit AdamW, weight decay 0.01, max grad norm 1.0. | `configs/train_*.yaml`. |
| B5 | Hold out 5–10% for validation; **keep the checkpoint with the lowest validation loss**; evaluate often, especially on small data. E2B/E4B start with higher loss than larger models, which is normal. | `val_fraction: 0.05`, `eval_on_start`, `load_best_model_at_end` on `eval_loss`. |
| B6 | Mix in **5–15% general replay** data. | `replay_fraction: 0.15`. |
| B7 | Avoid **boilerplate bleed** (repeated phrases in targets). | Commentary detector (`checks.COMMENTARY_RE`) rejects "Here is the translation…", "Note: …" and similar in teacher outputs. |
| B8 | **Mask prompt tokens** (only train on completions); unmasked long prompts can dominate the loss. | Pre-tokenized `completion_mask` → `labels = -100` on the prompt. `build` reports prompt vs. target token counts. |
| B9 | Generation must stop on **`<turn|>` (106) and `<eos>` (1)**. | Targets end with `<turn|>`. `stop_token_ids()` is used in training, inference and merge. |
| B10 | **Default SDPA attention** (global layers use head_dim 512; FA2 is unsupported). **bf16**, not fp16. | Leave `attn_implementation` unset. Forcing `"sdpa"` makes loading fail, because the audio tower doesn't support it (found in the smoke test). `bf16=True`. |
| B11 | Merge into a **bf16** base, not a 4-bit one; save the processor so `chat_template.jinja` travels with the model. | `merge.py`; it also switches the generation config to greedy for translation. |
| B12 | **Thinking**: training only on direct answers erodes the thinking channel (keep ≥50% reasoning traces if you need thinking). | Deliberate trade-off: translation runs in **non-thinking** mode, so we train and serve without `<|think|>`. Don't expect thinking mode to stay intact on this adapter; use the base model for that. |

## C. Gemma 4 formatting gotcha found while building this

The 12B / 26B-A4B / 31B chat templates append an **empty thought block**
(`<|channel>thought\n<channel|>`) to the *generation prompt* in non-thinking mode, but
they **do not** render it for a finished assistant turn. (E2B/E4B add nothing.) So the
usual "render the whole conversation, mask the prompt" approach, and TRL's conversational
prompt/completion path, would train on a prefix the model never sees at inference. TRL
detects the mismatch and silently drops the block from the training sequence.

**Fix:** `tokenization.py` renders the prompt with `add_generation_prompt=True`, exactly
as at inference, appends `target + "<turn|>"` itself, and tokenizes both parts with
`add_special_tokens=False` to avoid a double `<bos>`. `tests/test_tokenization.py`
checks this against the real E4B and 12B tokenizers.

## D. Social-media specifics (our additions)

* **Register preservation** is the whole point: slang→slang, laughter (`jajaja`, `kkkk`,
  `www`, `555`) → `hahaha`/`lol`, elongation and ALL-CAPS kept, profanity level kept,
  sarcasm not explained. These rules go in the teacher's style guide (not the student
  prompt). The student learns them from the filtered outputs.
* **Invariants** (`checks.py`). Hard checks drop a candidate: @mentions and URLs kept, no
  commentary, not *answering* the message, actually translated, sane length. Required
  for training data (configurable): emojis and hashtags kept. Soft and reported:
  numbers, line structure.
* **"Translate, don't answer."** oasst2 user messages are questions and requests, the
  inputs most likely to make an instruction-tuned model reply instead of translate.
  They are in the training mix on purpose.
* **Unknown or mixed language.** 20% of examples use a source-language-agnostic prompt
  (`auto`), so the model works without a language tag. Code-switched Hinglish comes
  from human data.
* **Already-English input** stays unchanged (3% passthrough examples).
* **Decontamination.** WMT24++ (which carries a canary GUID) is eval-only, and training
  sources are hash-deduped against it.

## E. Running on Hugging Face Jobs: what bit us

* **No tokens inside jobs.** Code, data and outputs live in one private bucket mounted
  read-write at `/bucket`. The teacher is served *inside* the GPU job with vLLM, so
  there are no router calls and no secrets. Only the judge, which needs a different
  model family, runs outside through the HF router.
* `vllm/vllm-openai` ships only `python3`; `pytorch/pytorch` images are PEP 668
  "externally managed". `scripts/hfjobs/common.sh` shims `python` and sets
  `PIP_BREAK_SYSTEM_PACKAGES=1`.
* MetricX's tokenizer (`google/mt5-xl`) has only `spiece.model`. Converting it needs a
  newer protobuf than the vLLM image has, and transformers then falls back to a broken
  tiktoken path. We ship a pre-converted `tokenizer.json` (`run.sh push-assets`,
  `METRICX_TOKENIZER`).
* An unknown language tag in one oasst2 row (`eo`) crashed a multi-hour job. Collect now
  maps unknown codes to `auto`, and we validate that every prompt builds before
  launching.
* With `n=8` at T=1.0, the 31B teacher gave only ~4 *distinct* candidates per post on
  average, since short posts converge. Effective best-of-N is smaller than N.
* Pilot first (`run.sh synth 200`, `run.sh train 20`): it costs a few dollars and caught
  every issue above.

## E2. The LLM judge: audit before trusting it

* **Audit the judge on a blind sample.** We hand-rated 200 QE-selected examples blind (source +
  translation only). DeepSeek-V3.2 through the router agreed with that audit on only **83%**:
  27 false rejects (often with a hallucinated reason) and 7 false keeps. Its kept set was ~95%
  clean, but it discarded ~4% good data.
* **Claude as judge, without an API key** (`socialmt.judge_shards`). In a Claude Code session,
  `make` writes blind 400-example shards plus `RUBRIC.md`; one subagent per shard reads and
  rates every example into a TSV; `merge` validates coverage and applies the same two-tier
  gate. These agents agreed with the audit on **92%** (184/200). Over the full run: 20,284
  QE-selected rows in 51 shards, **18,802 kept (92.7%)**, of which 3,148 have 5 < QE ≤ 10 and
  passed only because the judge gave a perfect score. `judge_claude.py` does the same through
  the Batches API when a key is available.
* **The rubric has to name the easy-to-miss failures** (literal idioms, misread slang, names
  translated as words, "repaired" garbled sources, lost elongation/laughter/profanity
  strength, slash alternatives). Without them, raters score fluent-but-wrong output as 5.
* **Keep rates by language are a quality map of the teacher.** es/zh/ru/pt-BR/th ≥ 96%, but
  zh-CN (Weibo) 81%, hi 82%, ar 87%, el 74% (101 of 137): slang, dialect and names are where the 31B
  teacher fails. Those languages need more candidates (higher N) or human data.
* **Slash alternatives are a hard check** (`checks.ALTERNATIVE_RE`): "him/her",
  "love/infatuation" in an output, when the source has no slash, is the teacher hedging.
  `build` re-applies the hard checks to judged data, so a new check covers old outputs too.

## F. Known gaps / next steps

* The WMT24++ social set is *reversed* (xx→en), so its source side is professional
  translationese. Pair it with the native held-out set, and ideally with a few hundred
  human-translated posts from **your own traffic**.
* Japanese/Korean/Thai/Vietnamese native-source volume in the default public mix is
  small. Add your own data via `jsonl_monolingual` (see A12 on ja→en).
* N=8 samples is far below TranslateGemma's 128. If the teacher budget allows, N=16–32
  improves the best-of-N pick noticeably.
* The RL stage has sequence-level rewards only. A span-level naturalness judge (like
  TranslateGemma's autorater) would need token-level advantages.

## G. First full run (E4B, 2026-12-06)

* Native posts (789): MetricX vs teacher reference 2.78 → 2.56, MetricX-QE 3.31 → 3.22, hard
  checks 98.0% → 99.9%. WMT24++ (1,800): level overall (MetricX +0.01, CI spans zero).
  Full report: `docs/results/eval-sft-e4b.md`.
* **The reversed WMT24++ set penalizes our @/# policy.** Its English references swap localized
  handles back to `@user11` and translate hashtags; the adapter keeps both as written. On the
  1,549 segments without @ or #, the adapter is significantly better (MetricX −0.08, QE −0.05)
  and no language regresses significantly; de, fr, ja improve. Report both views.
* New failure mode: over-preserving names ("Rzecz 1" left for "Thing 1"), a side effect of the
  keep-names rule in the teacher style guide.
* Validation loss bottomed at step 800 (1.2 epochs); 2 epochs is more than needed.
* **Teacher ceiling** (`run.sh teacher-eval`, `docs/results/eval-teacher.md`): on WMT24++ without
  @/#, base 3.05, tuned 2.97, teacher 2.76 MetricX. The student closed ~26% of the gap, fully
  in de/fr/ja/ko, barely in el/ar/tr/pl/it/hi. By MetricX-QE the student already matches the
  style-guided teacher (3.22 vs 3.22 on native posts): QE both selected the data and cannot see
  the remaining gap, so judge progress on human references. The style guide costs ~0.04 MetricX.
