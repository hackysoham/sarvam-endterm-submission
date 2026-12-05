from __future__ import annotations

import re

# Mapping ASCII digits to Devanagari script numerals
DIGIT_MAP = {
    "0": "०",
    "1": "१",
    "2": "२",
    "3": "३",
    "4": "४",
    "5": "५",
    "6": "६",
    "7": "७",
    "8": "८",
    "9": "९",
}
DEVA_TO_ASCII = {v: k for k, v in DIGIT_MAP.items()}

DIGIT_PATTERN = re.compile(r"[0-9]")
SENTENCE_FINAL_PUNCT = ("।", "?", "!", ".", "॥")

HINDI_0_TO_99 = [
    "शून्य", "एक", "दो", "तीन", "चार", "पांच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सरसठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
]

ACRONYMS_AND_WORDS: dict[str, str] = {
    # Common Acronyms
    "OTP": "ओटीपी",
    "TV": "टीवी",
    "AC": "एसी",
    "ATM": "एटीएम",
    "KYC": "केवाईसी",
    "PAN": "पैन",
    "EMI": "ईएमआई",
    "EMIS": "ईएमआई",
    "SMS": "एसएमएस",
    "SIM": "सिम",
    "PIN": "पिन",
    "ID": "आईडी",
    "OK": "ओके",
    "APP": "ऐप",
    "APPS": "ऐप्स",
    "AI": "एआई",
    "IT": "आईटी",
    "PDF": "पीडीएफ",
    "URL": "यूआरएल",
    "JPG": "जेपीजी",
    "PNG": "पीएनजी",
    "USB": "यूएसबी",
    "GPS": "जीपीएस",
    "IP": "आईपी",
    "CPU": "सीपीयू",
    "RAM": "रैम",
    "UPI": "यूपीआई",
    "QR": "क्यूआर",
    "WIFI": "वाईफाई",
    # Common English words in Hinglish speech
    "HELLO": "हैलो",
    "HI": "हाय",
    "BYE": "बाय",
    "YES": "यस",
    "NO": "नो",
    "SIR": "सर",
    "MADAM": "मैडम",
    "CALL": "कॉल",
    "CALLS": "कॉल्स",
    "MESSAGE": "मैसेज",
    "MESSAGES": "मैसेजेस",
    "PHONE": "फोन",
    "PHONES": "फोन्स",
    "MOBILE": "मोबाइल",
    "NUMBER": "नंबर",
    "NUMBERS": "नंबर्स",
    "BANK": "बैंक",
    "BANKS": "बैंक",
    "ACCOUNT": "अकाउंट",
    "ACCOUNTS": "अकाउंट्स",
    "ONLINE": "ऑनलाइन",
    "OFFLINE": "ऑफलाइन",
    "PASSBOOK": "पासबुक",
    "CHEQUE": "चेक",
    "CASH": "कैश",
    "CARD": "कार्ड",
    "CARDS": "कार्ड्स",
    "OFFICE": "ऑफिस",
    "POLICE": "पुलिस",
    "STATION": "स्टेशन",
    "BUS": "बस",
    "CAR": "कार",
    "TRAIN": "ट्रेन",
    "TICKET": "टिकट",
    "TICKETS": "टिकट्स",
    "AUDIO": "ऑडियो",
    "VIDEO": "वीडियो",
    "VIDEOS": "वीडियो",
    "TIME": "टाइम",
    "DATE": "डेट",
    "NET": "नेट",
    "INTERNET": "इंटरनेट",
    "LINK": "लिंक",
    "LINKS": "लिंक्स",
    "CLICK": "क्लिक",
    "SUBMIT": "सबमिट",
    "CANCEL": "कैंसिल",
    "CONFIRM": "कन्फर्म",
    "UPDATE": "अपडेट",
    "UPDATES": "अपडेट्स",
    "DOWNLOAD": "डाउनलोड",
    "INSTALL": "इंस्टॉल",
    "PASSWORD": "पासवर्ड",
    "USER": "यूजर",
    "USERS": "यूजर्स",
    "LOGIN": "लॉगिन",
    "LOGOUT": "लॉगआउट",
    "GOOGLE": "गूगल",
    "WHATSAPP": "व्हाट्सएप",
    "YOUTUBE": "यूट्यूब",
    "FACEBOOK": "फेसबुक",
    "INSTAGRAM": "इंस्टाग्राम",
    "TWITTER": "ट्विटर",
    "AMAZON": "अमेज़न",
    "FLIPKART": "फ्लिपकार्ट",
    "PAYTM": "पेटीएम",
    "GPAY": "जीपे",
    "PHONEPE": "फोनपे",
    "UBER": "उबर",
    "OLA": "ओला",
    "ZOMATO": "ज़ोमैटो",
    "SWIGGY": "स्वीगी",
    "RECORD": "रिकॉर्ड",
    "RESULT": "रिजल्ट",
    "SCHOOL": "स्कूल",
    "COLLEGE": "कॉलेज",
    "HOSPITAL": "अस्पताल",
    "DOCTOR": "डॉक्टर",
    "MEDICINE": "दवा",
    "SHOP": "दुकान",
    "MARKET": "मार्केट",
    "MONEY": "मनी",
    "BALANCE": "बैलेंस",
    "PAYMENT": "पेमेंट",
    "TRANSACTION": "ट्रांजैक्शन",
    "TRANSFER": "ट्रांसफर",
    "FAILED": "फेल्ड",
    "SUCCESS": "सक्सेस",
    "PENDING": "पेंडिंग",
    "STATUS": "स्टेटस",
    "REPORT": "रिपोर्ट",
    "PROBLEM": "प्रॉब्लम",
    "ISSUE": "इश्यू",
    "HELP": "हेल्प",
    "CUSTOMER": "कस्टमर",
    "CARE": "केयर",
    "SERVICE": "सर्विस",
    "CENTER": "सेंटर",
    "FORM": "फॉर्म",
    "PHOTO": "फोटो",
    "COPY": "कॉपी",
    "PRINT": "प्रिंट",
    "SCAN": "स्कैन",
    "NAME": "नेम",
    "ADDRESS": "एड्रेस",
    "CITY": "सिटी",
    "STATE": "स्टेट",
    "INDIA": "इंडिया",
    "HINDI": "हिंदी",
    "ENGLISH": "इंग्लिश",
}

ENGLISH_LETTER_NAMES: dict[str, str] = {
    "A": "ए", "B": "बी", "C": "सी", "D": "डी", "E": "ई", "F": "एफ", "G": "जी",
    "H": "एच", "I": "आई", "J": "जे", "K": "के", "L": "एल", "M": "एम", "N": "एन",
    "O": "ओ", "P": "पी", "Q": "क्यू", "R": "आर", "S": "एस", "T": "टी", "U": "यू",
    "V": "वी", "W": "डब्लू", "X": "एक्स", "Y": "वाई", "Z": "ज़ेड",
}

PUNCT_PATTERN = re.compile(r"[।॥.,?!:;\"'—\(\)\[\]\{\}<>/\\|~@#\$%\^&\*_\+=`]+")


def to_devanagari_numerals(text: str) -> str:
    """Convert all Western Arabic digits (0-9) to Devanagari numerals (०-९)."""
    return DIGIT_PATTERN.sub(lambda m: DIGIT_MAP[m.group(0)], text)


def ensure_sentence_final_punctuation(text: str, default_punct: str = "।") -> str:
    """Ensure the text ends with sentence-final punctuation (। / ? / !)."""
    t = text.strip()
    if not t:
        return t
    if not t.endswith(SENTENCE_FINAL_PUNCT):
        t = f"{t}{default_punct}"
    return t


def normalize_indic_verbatim(text: str, ensure_final_punct: bool = False) -> str:
    """Normalize transcribed Hindi text adhering to Indic Level 1 verbatim standards:
    - Preserves all hesitation sounds & fillers (e.g., अह, उम, मतलब, हाँ).
    - Preserves repeated words as spoken (no deduplication).
    - Cleans up irregular whitespace while maintaining verbatim utterance.
    - Optionally ensures sentence-final punctuation is present.
    """
    if not text:
        return ""

    # Clean up dangling hyphens often inserted between compound words
    text = re.sub(r"-\s+", " ", text)

    # Normalize multiple whitespace characters to single space
    text = re.sub(r"[ \t]+", " ", text).strip()

    if ensure_final_punct:
        text = ensure_sentence_final_punctuation(text)

    return text


def strip_punctuation(text: str) -> str:
    """Strip sentence and clause punctuation and collapse whitespace.
    Used before VakyanshAligner so punctuation never maps to <unk> or sticks to words.
    """
    if not text:
        return ""
    t = re.sub(r"(?<=\s)-(?=\s)|^-|-$|-(?=\s)|(?<=\s)-", " ", text)
    t = PUNCT_PATTERN.sub(" ", t)
    return re.sub(r"[ \t]+", " ", t).strip()


def _int_to_hindi_words(n: int) -> str:
    if n < 0:
        return f"ऋण {_int_to_hindi_words(-n)}"
    if n < 100:
        return HINDI_0_TO_99[n]
    if n < 1000:
        h, rem = divmod(n, 100)
        res = f"{HINDI_0_TO_99[h]} सौ"
        return f"{res} {_int_to_hindi_words(rem)}" if rem else res
    if n < 100000:  # < 1 lakh
        th, rem = divmod(n, 1000)
        res = f"{_int_to_hindi_words(th)} हजार"
        return f"{res} {_int_to_hindi_words(rem)}" if rem else res
    if n < 10000000:  # < 1 crore
        lakh, rem = divmod(n, 100000)
        res = f"{_int_to_hindi_words(lakh)} लाख"
        return f"{res} {_int_to_hindi_words(rem)}" if rem else res
    if n < 1000000000:  # < 1 arab
        cr, rem = divmod(n, 10000000)
        res = f"{_int_to_hindi_words(cr)} करोड़"
        return f"{res} {_int_to_hindi_words(rem)}" if rem else res
    arab, rem = divmod(n, 1000000000)
    res = f"{_int_to_hindi_words(arab)} अरब"
    return f"{res} {_int_to_hindi_words(rem)}" if rem else res


def digits_to_hindi_words(text: str) -> str:
    """Convert ASCII 0-9 and Devanagari ०-९ integers and decimals into spoken Devanagari words.
    Ensures validate_part_a.py ([0-9०-९] check) never fails if ASR emits digits.
    """
    if not text:
        return ""

    # Normalize Devanagari numerals to ASCII digits first for uniform matching
    t = re.sub(r"[०-९]", lambda m: DEVA_TO_ASCII[m.group(0)], text)

    def _replace_num(match: re.Match) -> str:
        raw_num = match.group(0).replace(",", "")
        if "." in raw_num:
            parts = raw_num.split(".", 1)
            int_p, frac_p = parts[0], parts[1]
            int_val = int(int_p) if int_p else 0
            int_spoken = _int_to_hindi_words(int_val)
            frac_spoken = " ".join(HINDI_0_TO_99[int(d)] for d in frac_p if d.isdigit())
            return f"{int_spoken} दशमलव {frac_spoken}".strip()
        else:
            if len(raw_num) > 9:
                return " ".join(HINDI_0_TO_99[int(d)] for d in raw_num if d.isdigit())
            return _int_to_hindi_words(int(raw_num))

    # Match numbers with optional commas and decimals: e.g. 2.5, 8000, 2,50,000
    t = re.sub(r"\b\d+(?:,\d+)*(?:\.\d+)?\b|\b\d+\.\d+\b", _replace_num, t)
    # Catch any remaining isolated single digits
    t = re.sub(r"[0-9]", lambda m: HINDI_0_TO_99[int(m.group(0))], t)
    return re.sub(r"[ \t]+", " ", t).strip()


def _phonetic_convert(word: str) -> str:
    w = word.lower()
    subs = [
        ("tion", "शन"), ("sion", "शन"), ("ture", "चर"),
        ("ch", "च"), ("sh", "श"), ("th", "थ"), ("ph", "फ"),
        ("kh", "ख"), ("gh", "घ"), ("bh", "भ"), ("dh", "ध"),
        ("jh", "झ"), ("wh", "व"), ("qu", "क्व"), ("ck", "क"),
        ("ng", "ंग"), ("ee", "ी"), ("oo", "ू"), ("ai", "ऐ"),
        ("au", "औ"), ("ea", "ी"), ("ou", "ाउ"), ("oa", "ो"),
        ("b", "ब"), ("c", "क"), ("d", "ड"), ("f", "फ"),
        ("g", "ग"), ("h", "ह"), ("j", "ज"), ("k", "क"),
        ("l", "ल"), ("m", "म"), ("n", "न"), ("p", "प"),
        ("r", "र"), ("s", "स"), ("t", "ट"), ("v", "व"),
        ("w", "व"), ("x", "क्स"), ("y", "य"), ("z", "ज़"),
        ("a", "ा"), ("e", "े"), ("i", "ि"), ("o", "ो"), ("u", "ु"),
    ]
    res = ""
    i = 0
    while i < len(w):
        matched = False
        for pattern, repl in subs:
            if w.startswith(pattern, i):
                if pattern in ("a", "e", "i", "o", "u") and (i == 0 or res == "" or res[-1] in "आइईउऊएऐओऔािीुूेैोौ"):
                    init_vowels = {"a": "अ", "e": "ए", "i": "इ", "o": "ओ", "u": "उ"}
                    res += init_vowels.get(pattern, repl)
                else:
                    res += repl
                i += len(pattern)
                matched = True
                break
        if not matched:
            res += ENGLISH_LETTER_NAMES.get(w[i].upper(), "")
            i += 1
    res = re.sub(r"[A-Za-z]", "", res)
    return res or word


def transliterate_latin_to_devanagari(text: str) -> tuple[str, list[dict[str, str]]]:
    """Convert any stray Latin tokens ([A-Za-z]+) to clean Devanagari using an acronym/word
    dictionary + syllable/phonetic converter.
    Returns (cleaned_text, replacements) where replacements tracks all changes.
    Guarantees ZERO [A-Za-z] matches in cleaned_text.
    """
    if not text:
        return "", []

    replacements: list[dict[str, str]] = []

    def replace_token(match: re.Match) -> str:
        token = match.group(0)
        upper_token = token.upper()
        if upper_token in ACRONYMS_AND_WORDS:
            dev_token = ACRONYMS_AND_WORDS[upper_token]
        elif token.isupper() and len(token) <= 5:
            dev_token = "".join(ENGLISH_LETTER_NAMES.get(c, "") for c in token)
        else:
            dev_token = _phonetic_convert(token)
        dev_token = re.sub(r"[A-Za-z]", "", dev_token)
        if not dev_token:
            dev_token = "".join(ENGLISH_LETTER_NAMES.get(c.upper(), "") for c in token)
        replacements.append({"orig": token, "replaced": dev_token})
        return dev_token

    cleaned_text = re.sub(r"[A-Za-z]+", replace_token, text)
    return cleaned_text, replacements
