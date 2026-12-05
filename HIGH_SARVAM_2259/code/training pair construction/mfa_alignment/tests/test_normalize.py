from sarvam_mfa_alignment.normalize import normalize_text


def test_normalize_numbers_years_and_symbols():
    assert normalize_text("In 2024, 2.5% of 1,000 users paid $5 & left.") == (
        "in twenty twenty four two point five percent of one thousand users "
        "paid five dollars and left"
    )
    assert normalize_text("COVID-19 and thirty-seven") == "covid nineteen and thirty seven"


def test_normalize_bad_number_does_not_raise():
    assert normalize_text("call 007") == "call zero zero seven"
