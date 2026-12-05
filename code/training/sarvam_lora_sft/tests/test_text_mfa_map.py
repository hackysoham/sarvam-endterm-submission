from sarvam_lora_sft.text_mfa_map import glue_punct, key, map_text_to_mfa


def _mfa(words, step=0.3):
    return [{"word": w, "start": round(i * step, 3), "end": round(i * step + 0.25, 3)} for i, w in enumerate(words)]


def test_one_to_one_keeps_punctuation_and_case():
    text = 'John Grant, said, "Rainbow taught kids."'
    res = map_text_to_mfa(text, _mfa("john grant said rainbow taught kids".split()))
    assert res["status"] == "ok" and res["stats"]["one_to_one"]
    assert [w["word"] for w in res["words"]] == text.split()
    assert res["words"][1] == {"word": "Grant,", "start": 0.3, "end": 0.55}


def test_time_and_abbreviation_take_the_spoken_words():
    text = "The earthquake struck at 7:09 a.m. local time."
    mfa = _mfa("the earthquake struck at seven oh nine a m local time".split())
    res = map_text_to_mfa(text, mfa)
    assert res["status"] == "ok"
    by = {w["word"]: w for w in res["words"]}
    assert (by["7:09"]["start"], by["7:09"]["end"]) == (mfa[4]["start"], mfa[6]["end"])
    assert (by["a.m."]["start"], by["a.m."]["end"]) == (mfa[7]["start"], mfa[8]["end"])
    assert res["text"] == text


def test_hyphenated_and_numbers_with_num2words():
    text = "On January 25 do-it-yourself shows cost $5 and 3.5% more."
    mfa = _mfa("on january twenty five do it yourself shows cost five dollars and three point five percent more".split())
    res = map_text_to_mfa(text, mfa)
    assert res["status"] == "ok"
    spans = {w["word"]: (w["start"], w["end"]) for w in res["words"]}
    assert spans["25"] == (mfa[2]["start"], mfa[3]["end"])
    assert spans["do-it-yourself"] == (mfa[4]["start"], mfa[6]["end"])
    assert spans["$5"] == (mfa[9]["start"], mfa[10]["end"])
    assert spans["3.5%"] == (mfa[12]["start"], mfa[15]["end"])
    assert res["stats"]["fuzzy"] == 0


def test_punctuation_only_tokens_are_glued():
    assert glue_punct(["Luna", "...", "my", "-", "first", "(", "manager", ")"]) == ["Luna...", "my-", "first", "(manager)"]
    res = map_text_to_mfa("Luna ... my first", _mfa("luna my first".split()))
    assert res["status"] == "ok" and res["text"] == "Luna... my first"


def test_every_text_word_has_a_positive_span_and_order():
    text = "Weighing over a thousand pounds at 17,500 mph, two-moon night."
    mfa = _mfa("weighing over a thousand pounds at seventeen thousand five hundred m p h two moon night".split())
    res = map_text_to_mfa(text, mfa)
    assert res["status"] == "ok"
    ws = res["words"]
    assert all(w["end"] > w["start"] for w in ws)
    assert all(a["end"] <= b["start"] for a, b in zip(ws, ws[1:]))
    assert ws[-1]["end"] == mfa[-1]["end"] and ws[0]["start"] == mfa[0]["start"]


def test_wrong_transcript_is_dropped_not_guessed():
    res = map_text_to_mfa("The cat sat on the mat today", _mfa("a completely different sentence was spoken here instead".split()))
    assert res["status"].startswith("drop")
    assert map_text_to_mfa("one two three", _mfa(["one"]))["status"] == "drop_more_text_words_than_mfa"


def test_key():
    assert key("Rock&Roll") == "rockandroll" and key("don’t") == "dont" and key("--") == ""


def test_accents_and_mixed_alphanumeric_tokens_match_exactly():
    text = "Mayor of São Paulo pressed Ctrl F4 on a Nikon Z6 from Tata 1MG by 8pm."
    mfa = _mfa("mayor of sao paulo pressed ctrl f four on a nikon z six from tata one mg by eight pm".split())
    res = map_text_to_mfa(text, mfa)
    assert res["status"] == "ok" and res["stats"]["fuzzy"] == 0
    spans = {w["word"]: (w["start"], w["end"]) for w in res["words"]}
    assert spans["1MG"] == (mfa[15]["start"], mfa[16]["end"])
    assert spans["8pm."] == (mfa[18]["start"], mfa[19]["end"])
