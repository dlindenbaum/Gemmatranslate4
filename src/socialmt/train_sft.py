"""Stage 4: QLoRA supervised fine-tuning of Gemma 4 on the social-media translation mix.

Hyperparameters follow the gemma.ai/tuning LoRA/QLoRA SFT table (LR 1e-4-2e-4,
effective batch 16-32, cosine, 3-5% warmup, 1-3 epochs, 8-bit AdamW, weight decay 0.01,
max grad norm 1.0, embeddings frozen). The checkpoint with the lowest validation loss is
kept, as the guide recommends. See configs/train_*.yaml.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/train_e4b.yaml")
    ap.add_argument("--data-dir", default=None, help="defaults to <work_dir>/sft from the config")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="override, for smoke tests")
    ap.add_argument("--no-4bit", action="store_true", help="bf16 LoRA instead of QLoRA (or CPU tests)")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    full = cfg.get("mode", "lora") == "full"

    import torch
    from datasets import load_from_disk
    from peft import get_peft_model
    from trl import SFTConfig, SFTTrainer

    from .modeling import freeze_for_full_ft, load_model, load_tokenizer, lora_config, stop_token_ids

    model_id = args.model_id or cfg["model_id"]
    out_dir = args.output_dir or cfg["output_dir"]
    data_dir = Path(args.data_dir or Path(cfg["work_dir"]) / "sft")
    t = cfg["training"]

    tok = load_tokenizer(model_id)

    def with_labels(ex):
        ex["labels"] = [i if m else -100 for i, m in zip(ex["input_ids"], ex["completion_mask"])]
        return ex

    keep = {"input_ids", "labels"}
    train_ds = load_from_disk(str(data_dir / "train")).map(with_labels)
    eval_ds = load_from_disk(str(data_dir / "validation")).map(with_labels)
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep])
    eval_ds = eval_ds.remove_columns([c for c in eval_ds.column_names if c not in keep])
    if t.get("max_eval_samples") and len(eval_ds) > t["max_eval_samples"]:
        eval_ds = eval_ds.shuffle(seed=0).select(range(t["max_eval_samples"]))
    print(f"[train] train={len(train_ds)} eval={len(eval_ds)} model={model_id}")

    if full:
        # TranslateGemma SFT: all parameters except the embeddings (Sec. 3). fp32 master
        # weights, bf16 autocast: bf16 weights would round away most 1e-4 updates.
        model = load_model(model_id, quantize_4bit=False, device_map=cfg.get("device_map", "auto"),
                           dtype=torch.float32)
        n_train = freeze_for_full_ft(model, cfg.get("freeze", {}))
        print(f"[train] full fine-tuning: {n_train / 1e9:.2f}B trainable parameters")
    else:
        use_4bit = cfg["lora"].get("quantize_4bit", True) and not args.no_4bit
        model = load_model(model_id, quantize_4bit=use_4bit,
                           device_map=cfg.get("device_map", "auto"))
        lcfg = lora_config(cfg["lora"]["r"], cfg["lora"]["alpha"], cfg["lora"].get("dropout", 0.0))
        model = get_peft_model(model, lcfg)
        model.print_trainable_parameters()
    model.generation_config.eos_token_id = stop_token_ids(tok, model.generation_config.eos_token_id)

    on_gpu = torch.cuda.is_available()
    sft_args = SFTConfig(
        output_dir=out_dir,
        max_length=t["max_length"],
        num_train_epochs=t["epochs"],
        max_steps=args.max_steps or t.get("max_steps", -1),
        per_device_train_batch_size=t["per_device_batch_size"],
        per_device_eval_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        gradient_checkpointing=t.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=t["optim"] if on_gpu else "adamw_torch",
        learning_rate=t["learning_rate"],
        lr_scheduler_type=t["lr_scheduler"],
        warmup_steps=t["warmup_ratio"],  # float in [0,1) = ratio in transformers>=5
        weight_decay=t["weight_decay"],
        max_grad_norm=t["max_grad_norm"],
        bf16=on_gpu,
        eval_strategy="steps",
        eval_steps=t["eval_steps"],
        eval_on_start=t.get("eval_on_start", True),
        save_strategy="steps",
        save_steps=t["eval_steps"],
        save_total_limit=t.get("save_total_limit", 3),
        save_only_model=t.get("save_only_model", full),  # full FT: optimizer state is huge
        optim_args=t.get("optim_args"),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=t.get("logging_steps", 10),
        report_to=t.get("report_to", "tensorboard"),
        seed=t.get("seed", 42),
        completion_only_loss=True,  # labels already mask the prompt; keep TRL consistent
        dataset_kwargs={"skip_prepare_dataset": True},  # already tokenized + truncated
        # Batches of similar length waste less compute on padding (transformers>=5 name).
        train_sampling_strategy=t.get("train_sampling_strategy", "group_by_length"),
    )
    optimizers = (None, None)
    if t["optim"] == "adafactor" and t.get("adafactor_scale_parameter", False):
        # TranslateGemma trained with Kauldron/optax Adafactor, whose default
        # multiply_by_parameter_scale=True makes the LR *relative* to each weight's RMS.
        # transformers' optim="adafactor" hard-codes scale_parameter=False (absolute
        # steps), which at LR 1e-4 is 20-50x larger for typical weights and wrecked the
        # pilot model. Build the optax-equivalent optimizer here instead.
        from transformers.optimization import Adafactor

        opt = Adafactor([p for p in model.parameters() if p.requires_grad], lr=t["learning_rate"],
                        scale_parameter=True, relative_step=False, warmup_init=False,
                        clip_threshold=1.0, weight_decay=t.get("weight_decay", 0.0))
        optimizers = (opt, None)  # the Trainer still builds the LR schedule
        print("[train] Adafactor with parameter-scaled (relative) learning rate")
    trainer = SFTTrainer(model=model, args=sft_args, train_dataset=train_ds,
                         eval_dataset=eval_ds, processing_class=tok, optimizers=optimizers)
    trainer.train()

    # Best (lowest eval loss) weights are loaded at the end; save them + tokenizer + gen config.
    if full:
        model.to(torch.bfloat16)  # serve/eval in bf16, like the released checkpoints
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    model.generation_config.save_pretrained(out_dir)
    metrics = trainer.evaluate()
    json.dump({"final_eval": metrics, "config": cfg, "model_id": model_id},
              open(Path(out_dir) / "run_summary.json", "w"), indent=2, default=str)
    print(f"[train] best eval_loss={metrics.get('eval_loss'):.4f}; adapter saved to {out_dir}")


if __name__ == "__main__":
    main()
