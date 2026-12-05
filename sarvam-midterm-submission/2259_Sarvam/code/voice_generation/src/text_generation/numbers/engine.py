"""Pure-Python Hindi Number Engine (100% Devanagari Spoken Words, 0 Digits)."""
from __future__ import annotations

HINDI_0_TO_99 = [
    'शून्य', 'एक', 'दो', 'तीन', 'चार', 'पाँच', 'छह', 'सात', 'आठ', 'नौ',
    'दस', 'ग्यारह', 'बारह', 'तेरह', 'चौदह', 'पंद्रह', 'सोलह', 'सत्रह', 'अठारह', 'उन्नीस',
    'बीस', 'इक्कीस', 'बाईस', 'तेईस', 'चौबीस', 'पच्चीस', 'छब्बीस', 'सत्ताईस', 'अट्ठाईस', 'उनतीस',
    'तीस', 'इकतीस', 'बत्तीस', 'तैंतीस', 'चौंतीस', 'पैंतीस', 'छत्तीस', 'सैंतीस', 'अड़तीस', 'उनतालीस',
    'चालीस', 'इकतालीस', 'बयालीस', 'तैंतालीस', 'चवालीस', 'पैंतालीस', 'छियालीस', 'सैंतालीस', 'अड़तालीस', 'उनचास',
    'पचास', 'इक्यावन', 'बावन', 'तिरेपन', 'चौवन', 'पचपन', 'छप्पन', 'सत्तावन', 'अट्ठावन', 'उनसठ',
    'साठ', 'इकसठ', 'बासठ', 'तिरसठ', 'चौंसठ', 'पैंसठ', 'छियासठ', 'सरसठ', 'अड़सठ', 'उनहत्तर',
    'सत्तर', 'इकहत्तर', 'बहत्तर', 'तिहत्तर', 'चौहत्तर', 'पचहत्तर', 'छिहत्तर', 'सतहत्तर', 'अठहत्तर', 'उनासी',
    'अस्सी', 'इक्यासी', 'बयासी', 'तिरासी', 'चौरासी', 'पचासी', 'छियासी', 'सत्तासी', 'अट्ठासी', 'नवासी',
    'नब्बे', 'इक्यानवे', 'बानवे', 'तिरानवे', 'चौरानवे', 'पंचानवे', 'छियानवे', 'सत्तानवे', 'अट्ठानवे', 'निन्यानवे'
]


def hindi_num2words(n: int) -> str:
    """Converts an integer to pure Devanagari Hindi words recursively."""
    if n < 0:
        raise ValueError(f"hindi_num2words needs a non-negative integer, got {n}")
    if n < 100:
        return HINDI_0_TO_99[n]
    if n < 1000:
        h, r = divmod(n, 100)
        return (f"{HINDI_0_TO_99[h]} सौ " + (hindi_num2words(r) if r else "")).strip()
    if n < 100000:
        th, r = divmod(n, 1000)
        return (f"{hindi_num2words(th)} हज़ार " + (hindi_num2words(r) if r else "")).strip()
    if n < 10000000:
        lakh, r = divmod(n, 100000)
        return (f"{hindi_num2words(lakh)} लाख " + (hindi_num2words(r) if r else "")).strip()
    cr, r = divmod(n, 10000000)
    return (f"{hindi_num2words(cr)} करोड़ " + (hindi_num2words(r) if r else "")).strip()


def digits_to_words(digits_str: str) -> str:
    """Convert digit string to space-separated Hindi number words."""
    return " ".join(HINDI_0_TO_99[int(d)] for d in digits_str if d.isdigit())
