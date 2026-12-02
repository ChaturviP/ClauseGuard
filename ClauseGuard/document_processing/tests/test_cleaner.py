from tos_pipeline.text_cleaner import clean_text, detect_glyph_bullets, normalize_line


def test_trademark_and_ligatures_are_preserved_not_rewritten():
    out = clean_text("Netflix\u2122 and Spotify\u2120 \ufb01le")
    assert "\u2122" in out and "TM" not in out and "file" in out


def test_hyphen_join_keeps_real_compounds():
    out = clean_text("a non-\nexclusive, royalty-\nfree license, sub-\nlicensable and responsi-\nbility")
    assert "non-exclusive" in out and "royalty-free" in out
    assert "sublicensable" in out and "responsibility" in out


def test_lone_carriage_return_is_a_line_break():
    assert clean_text("one\rtwo") == "one\ntwo"


def test_symbol_font_bullets_need_consensus():
    lines = ["e Provide your name", "e Be accurate", "e Do not lie", "The e in the word"]
    assert detect_glyph_bullets(lines) == {"e"}
    assert clean_text("\n".join(lines)).count("\u2022 ") == 3
    assert clean_text("e Only one line starts like this") .startswith("e ")   # no consensus -> untouched


def test_cid_and_private_use_bullets():
    assert normalize_line("(cid:127) share it").startswith("\u2022 ")
    assert normalize_line("\uf0b7 item") == "\u2022 item"
    assert "(cid" not in normalize_line("text (cid:12) more")


def test_mojibake_repair():
    assert normalize_line("It\u00e2\u20ac\u2122s") == "It\u2019s"
