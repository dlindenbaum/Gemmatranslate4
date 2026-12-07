"""Language coverage of the replication, from TranslateGemma (arXiv:2601.09012).

* ``WMT24PP_PAIRS``: the 55 WMT24++ pairs (Sec. 5.1). We use them reversed, xx->en.
* ``WMT_LANGS``: their 50 distinct source languages (base codes), which get synthetic
  MADLAD data (Sec. 2.1).
* ``EXTRA_30``: the 30 further languages TranslateGemma added synthetic data for
  (Appendix B).
* SMOL / GATITOS (Sec. 2.2) add human data for a long tail of about 200 more languages;
  those are discovered from the dataset files, not listed here.
"""

WMT24PP_PAIRS = [
    "en-ar_EG", "en-ar_SA", "en-bg_BG", "en-bn_IN", "en-ca_ES", "en-cs_CZ", "en-da_DK",
    "en-de_DE", "en-el_GR", "en-es_MX", "en-et_EE", "en-fa_IR", "en-fi_FI", "en-fil_PH",
    "en-fr_CA", "en-fr_FR", "en-gu_IN", "en-he_IL", "en-hi_IN", "en-hr_HR", "en-hu_HU",
    "en-id_ID", "en-is_IS", "en-it_IT", "en-ja_JP", "en-kn_IN", "en-ko_KR", "en-lt_LT",
    "en-lv_LV", "en-ml_IN", "en-mr_IN", "en-nl_NL", "en-no_NO", "en-pa_IN", "en-pl_PL",
    "en-pt_BR", "en-pt_PT", "en-ro_RO", "en-ru_RU", "en-sk_SK", "en-sl_SI", "en-sr_RS",
    "en-sv_SE", "en-sw_KE", "en-sw_TZ", "en-ta_IN", "en-te_IN", "en-th_TH", "en-tr_TR",
    "en-uk_UA", "en-ur_PK", "en-vi_VN", "en-zh_CN", "en-zh_TW", "en-zu_ZA",
]

WMT_LANGS = sorted({p.split("-", 1)[1].split("_")[0] for p in WMT24PP_PAIRS})

EXTRA_30 = ["hy", "haw", "fy", "co", "hmn", "mt", "tg", "sm", "mk", "mn", "gl", "sq", "uz",
            "ug", "be", "si", "eu", "ht", "bs", "ky", "kk", "km", "gd", "lo", "ga", "lb", "my",
            "su", "jv", "ms"]

SYNTH_LANGS = WMT_LANGS + EXTRA_30

# Scripts other than Latin: MADLAD lines in these languages that are mostly Latin
# letters are usually English boilerplate or transliteration, so they are dropped.
NON_LATIN = {"ar", "bg", "bn", "el", "fa", "gu", "he", "hi", "ja", "kn", "ko", "ml", "mr",
             "pa", "ru", "ta", "te", "th", "uk", "ur", "zh", "hy", "tg", "mk", "mn", "ug",
             "be", "si", "kk", "km", "ky", "lo", "my"}

assert len(WMT24PP_PAIRS) == 55 and len(WMT_LANGS) == 50 and len(EXTRA_30) == 30
