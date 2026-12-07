from socialmt.checks import check_translation, non_latin_letter_ratio


def test_good_translation_passes():
    r = check_translation("jajaja no puedo más con mi jefe 😂 @maria_g https://t.co/x1",
                          "hahaha I can't deal with my boss anymore 😂 @maria_g https://t.co/x1")
    assert r.hard_pass and r.n_soft_fail == 0


def test_dropped_mention_and_url_fail_hard():
    r = check_translation("@ana mira esto https://t.co/abc", "look at this")
    assert not r.mentions_ok and not r.urls_ok and not r.hard_pass


def test_commentary_detected():
    for out in ["Here is the translation: I'm so tired",
                "Translation: I'm so tired",
                "I'm so tired\n\nNote: the original uses slang.",
                "Sure! Here's the English version: I'm so tired"]:
        assert not check_translation("estoy re cansado", out).no_commentary, out


def test_answering_detected():
    r = check_translation("¿Me puedes ayudar con mi tarea de mates?", "I'd be happy to help! What is the problem?")
    assert not r.not_answering


def test_untranslated_cjk_detected():
    r = check_translation("今日はめっちゃ疲れた…早く寝たい", "今日はめっちゃ疲れた…早く寝たい")
    assert not r.translated
    ok = check_translation("今日はめっちゃ疲れた…早く寝たい", "So exhausted today... just wanna sleep")
    assert ok.translated and ok.length_ok


def test_emoji_and_lines_soft_checks():
    r = check_translation("hola 🔥🔥\n\nadios 👋", "hi\n\nbye")
    assert not r.emojis_ok and r.hard_pass
    r2 = check_translation("uno\n\ndos\n\ntres", "one\n\ntwo three")
    assert not r2.lines_ok


def test_weibo_emotes_ignored_by_script_check():
    assert non_latin_letter_ratio("so happy [哈哈][爱你]") == 0.0


def test_hashtags():
    r = check_translation("vamos #ElClásico 🙌", "let's go #ElClásico 🙌")
    assert r.hashtags_ok
    assert not check_translation("vamos #ElClásico", "let's go #TheClassic").hashtags_ok


def test_stop_ids_keep_existing():
    from socialmt.modeling import stop_token_ids

    class Tok:
        eos_token_id = 1

        def convert_tokens_to_ids(self, t):
            return 106

    assert stop_token_ids(Tok(), [1, 106, 50]) == [1, 50, 106]
    assert stop_token_ids(Tok()) == [1, 106]


def test_slash_alternatives_rejected():
    from socialmt.checks import check_translation
    assert not check_translation("Как-то размазанно все получилось.", "It came out kinda blurred/rambling.").no_commentary
    assert not check_translation("quelqu un peu lui expliquer", "can someone explain this to him/her").no_commentary
    # allowed: and/or, URLs, numbers, slashes already in the source
    assert check_translation("x ou y", "x and/or y").no_commentary
    assert check_translation("voir http://a.com/b/c", "see http://a.com/b/c").no_commentary
    assert check_translation("ouvert 24/7", "open 24/7").no_commentary
    assert check_translation("TCP/IP c'est quoi", "what is TCP/IP").no_commentary


def test_match_line_breaks():
    from socialmt.checks import match_line_breaks

    assert match_line_breaks("a\nb\nc", "A\n\nB\n\nC") == "A\nB\nC"
    assert match_line_breaks("a\n\nb", "A\n\nB") == "A\n\nB"  # source has paragraphs: keep
    assert match_line_breaks("one line", "One line") == "One line"
