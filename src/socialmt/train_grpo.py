"""Stage 4b (optional, experimental): RL on top of the SFT adapter with QE rewards.

TranslateGemma's second stage (Sec. 4) ran RL on the SFT checkpoint with an ensemble of
rewards: MetricX-24-XXL-QE (as ``5 - score``), Gemma-AutoMQM-QE (token-level), chrF
against the synthetic reference (x2), a naturalness autorater (token-level) and a
generalist reward model. It used the SFT translation data minus the human-only sets.

What this script reproduces with TRL's GRPOTrainer (sequence-level rewards only):
  * ``metricx_qe``  : 5 - MetricX-24-QE(source, completion)  (large model by default)
  * ``chrf``        : 2 * chrF(completion, synthetic reference) / 100
  * ``social_checks``: 0 if all hard checks pass, -1 per hard failure, -0.25 per soft
Not reproduced: token-level AutoMQM / naturalness advantages (needs a custom RL
algorithm) and the generalist reward model. The hard-check penalty partly stands in for
the formatting part of those.

Hyperparameters from the gemma.ai/tuning GRPO row: LoRA LR 5e-6 to 1.5e-4, 4-8
generations per prompt, max grad norm 0.1-0.5, 1-2 epochs.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import yaml


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/grpo_e4b.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-4bit", action="store_true", help="bf16 LoRA instead of QLoRA (or CPU tests)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    g = cfg["grpo"]

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from sacrebleu.metrics import CHRF
    from trl import GRPOConfig, GRPOTrainer

    from .checks import check_translation
    from .metricx import MetricX
    from .modeling import load_model, load_tokenizer, stop_token_ids
    from .prompt import build_messages

    # RL prompts: synthetic train data only (TranslateGemma dropped human-only sets for RL).
    rows = [json.loads(l) for l in open(Path(cfg["work_dir"]) / "synthetic.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r.get("split") == "train"]
    random.Random(g.get("seed", 0)).shuffle(rows)
    rows = rows[: g["num_prompts"]]
    ds = Dataset.from_list([{"prompt": build_messages(r["source"], r["source_lang"]),
                             "source": r["source"], "reference": r["target"],
                             "source_lang": r["source_lang"]} for r in rows])

    tok = load_tokenizer(cfg["model_id"])
    model = load_model(cfg["model_id"], quantize_4bit=cfg.get("quantize_4bit", True) and not args.no_4bit,
                       device_map=cfg.get("device_map", "auto"))
    model.generation_config.eos_token_id = stop_token_ids(tok, model.generation_config.eos_token_id)
    model = PeftModel.from_pretrained(model, cfg["sft_adapter"], is_trainable=True)

    mx = MetricX(g["reward_metricx_model"], batch_size=g.get("metricx_batch_size", 16))
    chrf = CHRF()

    def _text(c):
        return c[0]["content"] if isinstance(c, list) else c

    def metricx_qe(prompts, completions, source, **kw):
        scores = mx.score_qe(source, [_text(c) for c in completions])
        return [5.0 - s for s in scores]

    def chrf_reward(prompts, completions, reference, **kw):
        return [2.0 * chrf.sentence_score(_text(c), [r]).score / 100.0
                for c, r in zip(completions, reference)]

    def social_checks(prompts, completions, source, source_lang, **kw):
        out = []
        for c, s, l in zip(completions, source, source_lang):
            r = check_translation(s, _text(c), l)
            hard_fail = sum(not getattr(r, k) for k in r.HARD)
            out.append(-1.0 * hard_fail - 0.25 * r.n_soft_fail)
        return out

    on_gpu = torch.cuda.is_available()
    gargs = GRPOConfig(
        output_dir=cfg["output_dir"],
        learning_rate=g["learning_rate"],
        num_train_epochs=g.get("epochs", 1),
        max_steps=args.max_steps or g.get("max_steps", -1),
        per_device_train_batch_size=g["per_device_batch_size"],
        gradient_accumulation_steps=g["gradient_accumulation_steps"],
        num_generations=g["num_generations"],
        max_completion_length=g["max_completion_length"],
        temperature=g.get("temperature", 1.0),
        max_grad_norm=g["max_grad_norm"],
        warmup_steps=g.get("warmup_ratio", 0.05),
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit" if on_gpu else "adamw_torch",
        bf16=on_gpu,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        reward_weights=g.get("reward_weights", [1.0, 1.0, 1.0]),
        mask_truncated_completions=True,  # truncated translations are always wrong
        chat_template_kwargs={"enable_thinking": False},
        logging_steps=5,
        save_steps=g.get("save_steps", 100),
        log_completions=True,
        report_to=g.get("report_to", "tensorboard"),
        seed=g.get("seed", 42),
    )
    trainer = GRPOTrainer(model=model, processing_class=tok, args=gargs, train_dataset=ds,
                          reward_funcs=[metricx_qe, chrf_reward, social_checks])
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tok.save_pretrained(cfg["output_dir"])
    print(f"[grpo] adapter saved to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
