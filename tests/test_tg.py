import random

from socialmt.languages import language_name
from socialmt.prompt import build_prompt, get_prompt_style, set_prompt_style
from socialmt.tg.collect import _even, doc_lines, good_unit, split_sentences
from socialmt.tg.langs import EXTRA_30, SYNTH_LANGS, WMT24PP_PAIRS


def test_translategemma_prompt_matches_released_template():
    # Rendered by google/translategemma-4b-it's chat template (source de, target en).
    expected = (
        "You are a professional German (de) to English (en) translator. Your goal is to accurately "
        "convey the meaning and nuances of the original German text while adhering to English grammar, "
        "vocabulary, and cultural sensitivities.\nProduce only the English translation, without any "
        "additional explanations or commentary. Please translate the following German text into "
        "English:\n\n\nHallo")
    assert build_prompt("Hallo", "de", style="translategemma") == expected
    assert "Central Khmer (km)" in build_prompt("x", "km", style="translategemma")


def test_prompt_style_switch():
    before = get_prompt_style()
    try:
        set_prompt_style("translategemma")
        assert "\nProduce only" in build_prompt("x", "fr")
    finally:
        set_prompt_style(before)
    assert "social media post" in build_prompt("x", "fr")


def test_every_replication_language_has_a_name():
    assert len(SYNTH_LANGS) == 80 and len(WMT24PP_PAIRS) == 55
    for code in SYNTH_LANGS + EXTRA_30 + ["ar-MA", "ber-Latn", "pcm", "fon"]:
        assert language_name(code)


def test_madlad_lines_and_filters():
    assert doc_lines("Erste Zei­le\\nZweite  Zeile") == ["Erste Zeile", "Zweite Zeile"]
    assert good_unit("Das ist ein ganz normaler Satz.", "de")
    assert not good_unit("Mehr unter https://example.com hier", "de")
    assert not good_unit("12 34 56 78 90 11 22", "de")
    assert not good_unit("This is English text only.", "ru")  # wrong script for Russian
    assert split_sentences("Eins. Zwei! Drei?") == ["Eins.", "Zwei!", "Drei?"]


def test_even_sampling_spreads_over_buckets():
    buckets = {0: list(range(100)), 1: list(range(100, 103)), 2: list(range(200, 300))}
    got = _even(buckets, 30, random.Random(0))
    assert len(got) == 30 and len(set(got)) == 30
    assert sum(100 <= x < 103 for x in got) == 3  # the short bucket is used up, not skipped


def test_metricx_dynamic_batching_keeps_order_and_budget():
    import torch
    from types import SimpleNamespace

    from socialmt.metricx import MetricX, _SCORE_TOKEN

    seen = []

    class Tok:
        eos_token_id, pad_token_id = 1, 0

        def __call__(self, texts, truncation=True, max_length=None):
            return {"input_ids": [[5] * len(t) + [1] for t in texts]}

    def model(input_ids, attention_mask, decoder_input_ids):
        seen.append(tuple(input_ids.shape))
        logits = torch.zeros(input_ids.shape[0], 1, _SCORE_TOKEN + 1)
        logits[:, 0, _SCORE_TOKEN] = attention_mask.sum(1).float() / 100  # score = length/100
        return SimpleNamespace(logits=logits)

    m = MetricX.__new__(MetricX)
    m.tokenizer, m.model, m.device, m.batch_size, m.max_batch = Tok(), model, "cpu", 2, 64
    hyps = ["x" * k for k in (400, 10, 400, 50, 10, 10, 10, 10, 10, 10)]
    scores = m.score_qe(["s"] * len(hyps), hyps)
    expect = [len(m._format("s", h, None)) / 100 for h in hyps]
    assert scores == [round(e, 2) for e in expect] or all(abs(a - b) < 1e-4 for a, b in zip(scores, expect))
    ref = seen[0][1]
    assert seen[0][0] == 2                      # longest inputs: configured batch size
    assert all(b * w * w <= 2 * ref * ref for b, w in seen)
    assert max(b for b, _ in seen) > 2          # short inputs batched together
