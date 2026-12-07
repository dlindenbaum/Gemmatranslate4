"""Translation backends sharing exactly the training prompt.

* ``HFTranslator``: local transformers model, optional LoRA adapter, batched greedy.
* ``OpenAITranslator``: any OpenAI-compatible server, e.g. ``vllm serve`` with
  ``--enable-lora`` (fast eval) or a hosted teacher (as an upper-bound reference).
"""

from __future__ import annotations

import asyncio
from typing import Sequence

from .prompt import build_messages, render_generation_prompt


class HFTranslator:
    def __init__(self, model_id: str, adapter: str | None = None, quantize_4bit: bool = False,
                 batch_size: int = 8, max_new_tokens: int = 512, chat_format: str = "gemma4"):
        import torch

        from .modeling import load_model, load_tokenizer, stop_token_ids

        self.torch = torch
        self.tok = load_tokenizer(model_id)  # the adapter never changes the tokenizer
        self.tok.padding_side = "left"
        self.model = load_model(model_id, quantize_4bit=quantize_4bit)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.stop_ids = stop_token_ids(self.tok, self.model.generation_config.eos_token_id)
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.chat_format = chat_format

    def _prompt(self, text: str, lang: str | None) -> str:
        if self.chat_format == "translategemma":
            # google/translategemma-*-it: structured content, the template writes the prompt.
            # Its language table lacks some base codes (fil) but has a regional one (fil-PH).
            if not hasattr(self, "_tg_codes"):
                import re

                self._tg_codes = set(re.findall(r'"([A-Za-z0-9-]+)":\s*"', self.tok.chat_template))
            if lang not in self._tg_codes:
                lang = next((c for c in sorted(self._tg_codes) if c.startswith(f"{lang}-")), lang)
            msgs = [{"role": "user", "content": [{"type": "text", "source_lang_code": lang,
                                                  "target_lang_code": "en", "text": text}]}]
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return render_generation_prompt(self.tok, build_messages(text, lang))

    def translate(self, texts: Sequence[str], langs: Sequence[str | None]) -> list[str]:
        prompts = [self._prompt(t, l) for t, l in zip(texts, langs)]
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        outs: list[str] = [""] * len(prompts)
        device = next(self.model.parameters()).device
        for s in range(0, len(order), self.batch_size):
            idx = order[s:s + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(device)
            with self.torch.inference_mode():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          eos_token_id=self.stop_ids, pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for i, ids in zip(idx, new):
                outs[i] = self.tok.decode(ids, skip_special_tokens=True).strip()
        return outs

    def unload(self):
        import gc

        del self.model
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


class OpenAITranslator:
    def __init__(self, base_url: str, model: str, api_key_env: str = "OPENAI_API_KEY",
                 max_concurrency: int = 32, max_new_tokens: int = 512, system_prompt: str | None = None):
        self.base_url, self.api_key_env, self.max_concurrency = base_url, api_key_env, max_concurrency
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.system_prompt = system_prompt

    async def _one(self, text, lang):
        msgs = build_messages(text, lang)
        if self.system_prompt:
            msgs = [{"role": "system", "content": self.system_prompt}] + msgs
        async with self.sem:
            r = await self.client.chat.completions.create(
                model=self.model, messages=msgs, temperature=0.0, max_tokens=self.max_new_tokens)
        return (r.choices[0].message.content or "").strip()

    def translate(self, texts, langs):
        import os

        from openai import AsyncOpenAI

        async def run():
            # Client and semaphore are bound to this event loop.
            self.client = AsyncOpenAI(base_url=self.base_url,
                                      api_key=os.environ.get(self.api_key_env) or "unused")
            self.sem = asyncio.Semaphore(self.max_concurrency)
            return await asyncio.gather(*(self._one(t, l) for t, l in zip(texts, langs)))
        return asyncio.run(run())

    def unload(self):
        pass
