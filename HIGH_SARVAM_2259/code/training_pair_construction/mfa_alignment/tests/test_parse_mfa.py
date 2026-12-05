import json

from sarvam_mfa_alignment.pipeline import Pipeline


def test_parse_mfa_json_supports_tiers_mapping_and_entries(tmp_path):
    path = tmp_path / "clip.json"
    path.write_text(
        json.dumps(
            {
                "tiers": {
                    "words": {
                        "entries": [
                            {"start": 0.1, "end": 0.3, "label": "hello"},
                            {"start": 0.4, "end": 0.6, "label": "world"},
                        ]
                    },
                    "phones": {
                        "entries": [
                            {"begin": 0.1, "end": 0.2, "label": "HH"},
                            {"start": 0.2, "end": 0.3, "label": "AH"},
                        ]
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    words, phones = Pipeline._parse_mfa_json(path)

    assert [entry["word"] for entry in words] == ["hello", "world"]
    assert [entry["phone"] for entry in phones] == ["HH", "AH"]
    assert words[0] == {"word": "hello", "start": 0.1, "end": 0.3}


def test_parse_mfa_json_supports_tier_list_and_skips_empty_entries(tmp_path):
    path = tmp_path / "clip.json"
    path.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "name": "words",
                        "entries": [[0.0, 0.2, "hi"], [0.3, 0.4, "<eps>"]],
                    },
                    {"name": "phones", "entries": []},
                ]
            }
        ),
        encoding="utf-8",
    )

    words, phones = Pipeline._parse_mfa_json(path)

    assert words == [{"word": "hi", "start": 0.0, "end": 0.2}]
    assert phones == []
