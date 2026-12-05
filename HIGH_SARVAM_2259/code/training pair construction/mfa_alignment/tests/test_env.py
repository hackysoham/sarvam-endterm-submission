from pathlib import Path

from sarvam_mfa_alignment.env import find_env_file, load_tokens


def test_quoted_tokens_with_inline_comments_are_parsed(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        'HF_TOKEN1="hf_read_only_token"  # read token\n'
        'HF_TOKEN2="hf_write_token"      # write token\n',
        encoding="utf-8",
    )

    tokens = load_tokens(path)

    assert tokens.text == "hf_read_only_token"
    assert tokens.audio == "hf_write_token"
    assert "tf_" not in repr(tokens)


def test_missing_token_is_rejected(tmp_path):
    path = tmp_path / ".env"
    path.write_text("HF_TOKEN1=only-one\n", encoding="utf-8")

    try:
        load_tokens(path)
    except ValueError as exc:
        assert "HF_TOKEN1" in str(exc)
        assert "HF_TOKEN2" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_find_env_file_searches_parents(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("HF_TOKEN1=a\nHF_TOKEN2=b\n", encoding="utf-8")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    assert find_env_file() == (tmp_path / ".env").resolve()
    assert Path(find_env_file(tmp_path / ".env")).is_file()
