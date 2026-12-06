"""Stage 6: merge the LoRA adapter into a bf16 base and save a standalone model.

gemma.ai/tuning: reload the base in bf16 (merging into 4-bit adds rounding error),
``merge_and_unload``, save with ``safe_serialization`` and small shards, and save the
processor next to it so vLLM / llama.cpp pick up ``chat_template.jinja``.

  python -m socialmt.merge --base google/gemma-4-E4B-it --adapter outputs/sft-e4b --out outputs/merged-e4b

Then, for example:
  vllm serve outputs/merged-e4b --dtype bfloat16 --max-model-len 4096
  # or keep the adapter separate:
  vllm serve google/gemma-4-E4B-it --enable-lora --max-lora-rank 32 --lora-modules social=outputs/sft-e4b
  # GGUF:
  python convert_hf_to_gguf.py outputs/merged-e4b --outfile social-f16.gguf --outtype f16
  llama-quantize social-f16.gguf social-q4_k_m.gguf Q4_K_M
Clients must stop on ``<turn|>`` as well as ``<eos>``.
"""

from __future__ import annotations

import argparse


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    from .modeling import load_tokenizer, stop_token_ids

    base = AutoModelForMultimodalLM.from_pretrained(args.base, dtype=torch.bfloat16,
                                                    low_cpu_mem_usage=True, device_map="auto")
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    tok = load_tokenizer(args.base)
    merged.generation_config.eos_token_id = stop_token_ids(tok, merged.generation_config.eos_token_id)
    # Translation wants deterministic output; the base -it config samples at T=1.0.
    merged.generation_config.do_sample = False
    for k in ("temperature", "top_p", "top_k"):
        setattr(merged.generation_config, k, None)
    merged.save_pretrained(args.out, safe_serialization=True, max_shard_size="2GB")
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.out)
    print(f"[merge] saved merged model to {args.out}")


if __name__ == "__main__":
    main()
