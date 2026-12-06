"""Needs the Gemma 4 tokenizers from the Hugging Face Hub (skipped offline)."""
import pytest

from socialmt.prompt import END_OF_TURN
from socialmt.tokenization import tokenize_record

REC = {"task": "translate", "source": "jajaja no puedo más 😂 @ana", "source_lang": "es",
       "target": "hahaha I can't anymore 😂 @ana"}


def _tok(model_id):
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(model_id)
    except Exception as e:  # offline
        pytest.skip(f"tokenizer unavailable: {e}")


@pytest.mark.parametrize("model_id", ["google/gemma-4-E4B-it", "google/gemma-4-12B-it"])
def test_prefix_matches_inference_and_mask(model_id):
    tok = _tok(model_id)
    t = tokenize_record(REC, tok, max_length=1024)
    ids, mask = t["input_ids"], t["completion_mask"]
    gen_prompt = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    # Exactly one BOS, at position 0.
    assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
    # Masked part decodes to the inference prompt (incl. the empty thought block on 12B+).
    prompt_text = tok.decode(ids[: t["n_prompt_tokens"]])
    assert prompt_text.endswith(gen_prompt.split("x", 1)[1])
    if "12B" in model_id:
        assert prompt_text.endswith("<|channel>thought\n<channel|>")
    # Target ends with <turn|> and is the only trained span.
    assert ids[-1] == tok.convert_tokens_to_ids(END_OF_TURN)
    assert mask == [0] * t["n_prompt_tokens"] + [1] * t["n_completion_tokens"]
    assert tok.decode(ids[t["n_prompt_tokens"]:]) == REC["target"] + END_OF_TURN


def test_too_long_is_dropped_not_truncated():
    tok = _tok("google/gemma-4-E4B-it")
    assert tokenize_record(REC, tok, max_length=10) is None


def test_chat_replay_record():
    tok = _tok("google/gemma-4-E4B-it")
    rec = {"task": "chat", "messages": [{"role": "user", "content": "hi"},
                                        {"role": "assistant", "content": "Hello!"},
                                        {"role": "user", "content": "2+2?"},
                                        {"role": "assistant", "content": "4"}]}
    t = tokenize_record(rec, tok, 512)
    assert tok.decode(t["input_ids"][t["n_prompt_tokens"]:]) == "4" + END_OF_TURN
    assert "Hello!" in tok.decode(t["input_ids"][: t["n_prompt_tokens"]])
