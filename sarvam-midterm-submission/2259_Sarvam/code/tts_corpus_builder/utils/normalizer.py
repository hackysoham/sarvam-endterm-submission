"""
utils/normalizer.py
───────────────────
Normalizes Hindi text to strictly adhere to Inter IIT Tech Meet 15.0 / Sarvam AI Problem Statement rules:
1. Zero Digits: Converts all integers, ordinals (1st, 2nd, 12th, 12वीं), currencies, and percentages into spoken Devanagari words.
2. Zero Latin: Converts English/Latin acronyms (UPSC, AI, NCERT, MCQ, etc.) and individual letters into Devanagari phonetics.
3. Proper Punctuation: Ensures sentence-final Purna Viram (।) or valid punctuation.
"""

import re
import unicodedata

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

ORDINALS_SPECIAL = {
    1: 'पहला',
    2: 'दूसरा',
    3: 'तीसरा',
    4: 'चौथा',
    5: 'पाँचवाँ',
    6: 'छठा',
    7: 'सातवाँ',
    8: 'आठवाँ',
    9: 'नौवाँ',
    10: 'दसवाँ',
}

def hindi_num2words(n: int) -> str:
    """Converts a non-negative integer to pure Devanagari Hindi words."""
    if n < 0:
        return ""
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


LATIN_ACRONYMS = {
    'UPSC': 'यूपीएससी', 'NCERT': 'एनसीईआरटी', 'MCQ': 'एमसीक्यू', 'MCQS': 'एमसीक्यू',
    'AI': 'एआई', 'GOOGLE': 'गूगल', 'GMAIL': 'जीमेल', 'WINDOWS': 'विंडोज', 'EXCEL': 'एक्सेल',
    'CHROME': 'क्रोम', 'MICROSOFT': 'माइक्रोसॉफ्ट', 'YOUTUBE': 'यूट्यूब', 'VIDEO': 'वीडियो',
    'VIDEOS': 'वीडियोज़', 'ONLINE': 'ऑनलाइन', 'APP': 'ऐप', 'APPS': 'ऐप्स',
    'WEBSITE': 'वेबसाइट', 'PDF': 'पीडीएफ', 'LINK': 'लिंक', 'OTP': 'ओटीपी', 'PIN': 'पिन',
    'PNR': 'पीएनआर', 'GST': 'जीएसटी', 'RBI': 'आरबीआई', 'SBI': 'एसबीआई', 'HDFC': 'एचडीएफसी',
    'ICICI': 'आईसीआईसीआई', 'AXIS': 'एक्सिस', 'PAN': 'पैन', 'KYC': 'केवाईसी', 'UPI': 'यूपीआई',
    'NEFT': 'एनईएफटी', 'RTGS': 'आरटीजीएस', 'IMPS': 'आईएमपीएस', 'SIP': 'एसआईपी', 'FD': 'एफडी',
    'RD': 'आरडी', 'IT': 'आईटी', 'CA': 'सीए', 'FRM': 'एफआरएम', 'MBA': 'एमबीए',
    'BTECH': 'बीटेक', 'MTECH': 'एमटेक', 'MBBS': 'एमबीबीएस', 'IPL': 'आईपीएल',
    'BCCI': 'बीसीसीआई', 'ICC': 'आईसीसी', 'GDP': 'जीडीपी', 'EV': 'ईवी', 'CNG': 'सीएनजी',
    'CEO': 'सीईओ', 'CFO': 'सीएफओ', 'CTO': 'सीटीओ', 'HR': 'एचआर', 'PR': 'पीआर',
    'TV': 'टीवी', 'PC': 'पीसी', 'SMS': 'एसएमएस', 'SIM': 'सिम', 'GB': 'जीबी', 'MB': 'एमबी',
    'KB': 'केबी', 'TB': 'टीबी', 'URL': 'यूआरएल', 'HTML': 'एचटीएमएल', 'CSS': 'सीएसएस',
    'JS': 'जेएस', 'SQL': 'एसक्यूएल', 'API': 'एपीआई', 'SDK': 'एसडीके', 'UI': 'यूआई',
    'UX': 'यूएक्स', 'ID': 'आईडी', 'AC': 'एसी', 'DC': 'डीसी', 'AM': 'एएम', 'PM': 'पीएम'
}

SINGLE_LATIN_LETTERS = {
    'A': 'ए', 'B': 'बी', 'C': 'सी', 'D': 'डी', 'E': 'ई', 'F': 'एफ', 'G': 'जी', 'H': 'एच',
    'I': 'आई', 'J': 'जे', 'K': 'के', 'L': 'एल', 'M': 'एम', 'N': 'एन', 'O': 'ओ', 'P': 'पी',
    'Q': 'क्यू', 'R': 'आर', 'S': 'एस', 'T': 'टी', 'U': 'यू', 'V': 'वी', 'W': 'डब्ल्यू',
    'X': 'एक्स', 'Y': 'वाई', 'Z': 'ज़ेड'
}


def normalize_to_ps_devanagari(text: str) -> str:
    """
    Transforms raw transcript text to strictly satisfy all PS rules:
    - Replaces all numerals with Hindi spoken words.
    - Replaces ordinals (12th -> बारहवीं, 1st -> पहली).
    - Replaces English acronyms and letters with Devanagari phonetics.
    - Strips any residual non-Devanagari characters.
    - Ensures valid sentence-final punctuation.
    """
    if not text:
        return ""

    t = unicodedata.normalize("NFKC", text)

    # 1. Ordinals: 1st, 2nd, 3rd, 12th, 10वीं, 12वें
    def _replace_ordinal(m):
        num = int(m.group(1))
        suffix = m.group(2).lower()
        if num in ORDINALS_SPECIAL and suffix in ('st', 'nd', 'rd', 'th'):
            return ORDINALS_SPECIAL[num]
        return hindi_num2words(num) + 'वीं'

    t = re.sub(r'(\d+)(st|nd|rd|th|वीं|वें)', _replace_ordinal, t, flags=re.IGNORECASE)

    # 2. Integers and digits
    def _replace_number(m):
        raw_num = m.group(0)
        # Year format e.g. 1947, 1857, 2024
        if len(raw_num) == 4 and (raw_num.startswith("19") or raw_num.startswith("18") or raw_num.startswith("20")):
            n = int(raw_num)
            c = n // 100
            y = n % 100
            if y == 0:
                return f"{hindi_num2words(c)} सौ"
            elif c == 20:
                return f"दो हज़ार {hindi_num2words(y)}"
            else:
                return f"{hindi_num2words(c)} सौ {hindi_num2words(y)}"
        return hindi_num2words(int(raw_num))

    t = re.sub(r'\b\d+\b', _replace_number, t)
    # Catch any stray single digits inside words
    t = re.sub(r'\d', lambda m: HINDI_0_TO_99[int(m.group(0))], t)

    # 3. Known Latin acronyms & words
    for lat, dev in LATIN_ACRONYMS.items():
        t = re.sub(r'\b' + lat + r'\b', dev, t, flags=re.IGNORECASE)

    # 4. Transliterate remaining individual Latin letters or short tokens
    def _replace_latin_token(m):
        token = m.group(0).upper()
        if token in LATIN_ACRONYMS:
            return LATIN_ACRONYMS[token]
        # Spell out letter by letter
        return " ".join(SINGLE_LATIN_LETTERS.get(ch, "") for ch in token if ch in SINGLE_LATIN_LETTERS)

    t = re.sub(r'[A-Za-z]+', _replace_latin_token, t)

    # 5. Clean up non-Devanagari punctuation & artifacts
    # Keep Devanagari block, standard punctuation (।, ?, !, ., ,, -, '), spaces
    t = re.sub(r'[^\u0900-\u097F\s।,?!.\-\'\"()]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()

    # 6. Sentence-final punctuation guarantee
    if t and t[-1] not in {'।', '?', '!', '.', '॥'}:
        t += '।'

    return t
