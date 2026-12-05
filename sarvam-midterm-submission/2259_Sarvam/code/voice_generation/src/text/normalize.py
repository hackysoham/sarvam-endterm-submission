"""Spelling normalisation, spoken-digit handling, and Whisper Devanagari normalization."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_DEV_DIG = str.maketrans("०१२३४५६७८९", "0123456789")
_MAPS = [
    ("\u093c", ""),  # nukta
    ("\u200d", ""),  # zero-width joiner
    ("\u200c", ""),  # zero-width non-joiner
    ("ँ", "ं"),
    ("ी", "ि"),
    ("ू", "ु"),
    ("ॉ", "ो"),
    ("ऑ", "ओ"),
    ("ई", "इ"),
    ("ऊ", "उ"),
    ("ौ", "ो"),
    ("औ", "ओ"),
    ("ण", "न"),
]
_TOKEN_FIX = {
    "लाक": "लाख",
    "बारा": "बारह",
    "रुपए": "रुपये",
    "रूपए": "रुपये",
    "रूपये": "रुपये",
    # Whisper's usual spelling of "rupees"; "रूपे" also lands here because _MAPS turns ू into ु.
    "रुपे": "रुपये",
    "रुबे": "रुपये",
    # Two spellings of 53 / 87 exist (the text generator uses the first); treat them as one word.
    "तिरेपन": "तिरपन",
    "सत्तासि": "सतासि",
    # Frequent Whisper spellings seen on real OmniVoice audio (written post-_MAPS)
    "सुभा": "सुबह",
    "सुभह": "सुबह",
    "फर्वरि": "फरवरि",
    "किजिये": "किजिए",
    "दिजिये": "दिजिए",
    "लिजिये": "लिजिए",
    "करोड": "करोड़",
    "हजार": "हज़ार",
    "नही": "नहीं",
    # Mappings post-_MAPS (norm applies _MAPS before _TOKEN_FIX)
    "नहि": "नहिं",
    "कहि": "कहिं",
    "यहि": "यहिं",
    "वहि": "वहिं",
    "गयि": "गइ",
    "हुयि": "हुइ",
    "नयि": "नइ",
    "गये": "गए",
    "हुये": "हुए",
    "आये": "आए",
    "किये": "किए",
    "लिये": "लिए",
    "दिये": "दिए",
    "चाहिये": "चाहिए",
    "क्युंकि": "क्योकि",
    "क्युं": "क्यो",
}
_PUNCT = re.compile(r"[।॥,.?!;:'\"“”‘’()\[\]{}\-–—/\\|…&@#%*+=_~`<>₹]")
# Every _MAPS entry is one code point -> one/zero code points and no output is
# another entry's input, so a single translate() equals the chained replace().
_MAPS_TABLE = str.maketrans({a: b for a, b in _MAPS})
# Stray non-Devanagari characters Whisper mixes into Hindi output: Urdu yeh/barree yeh stand for
# ी/े (ी is then unified to ि), ں is a nasal mark, Tamil ு/ூ stand for ु; U+FFFD and other
# Tamil characters are decoding debris.
_FOREIGN_TABLE = str.maketrans(
    {"\u06cc": "ि", "\u064a": "ि", "\u06d2": "े", "\ufffd": None, **{chr(c): None for c in range(0x0B80, 0x0C00)},
     "ں": "ं", "ு": "ु", "ூ": "ु"}
)
_NASAL_CLUSTER = re.compile(r"[ङञणनम]्(?=[क-ह])")
_NON_DIGIT = re.compile(r"\D")


@lru_cache(maxsize=65536)
def _norm(t: str) -> str:
    t = unicodedata.normalize("NFC", t).lower().translate(_DEV_DIG).translate(_MAPS_TABLE).translate(_FOREIGN_TABLE)
    t = _NASAL_CLUSTER.sub("ं", t)
    t = _PUNCT.sub(" ", t)
    # str.split() with no args splits on runs of whitespace and drops the ends,
    # matching the original re.sub(r"\s+", " ").strip() + split().
    return " ".join(_TOKEN_FIX.get(w, w) for w in t.split())


def norm(t: str) -> str:
    """Lower-case, strip nukta/ZW chars, unify vowel/nasal spellings, drop punctuation."""
    return _norm(t if type(t) is str else str(t))


def nosp(t: str) -> str:
    """Strip all whitespace."""
    # str.split() and the regex \s use the same Unicode whitespace definition.
    return "".join(t.split())


_DIGW_RAW = {
    "शून्य": "0", "ज़ीरो": "0", "जीरो": "0", "zero": "0",
    "एक": "1", "दो": "2", "तीन": "3", "चार": "4",
    "पाँच": "5", "पांच": "5", "छह": "6", "छः": "6", "छे": "6",
    "सात": "7", "आठ": "8", "नौ": "9",
}
DIGW = {norm(k): v for k, v in _DIGW_RAW.items()}


@lru_cache(maxsize=65536)
def _token_digits(tok: str) -> str:
    """Digit string for one normalized token: spoken digit word or the digits it contains."""
    return DIGW.get(tok) or _NON_DIGIT.sub("", tok)


def digits_only(t: str) -> str:
    """All digits in reading order, turning spoken digit words into numeric digits."""
    return "".join(_token_digits(tok) for tok in norm(t).split())


def _digit_word(tok: str) -> str | None:
    """The digit a raw token stands for when spoken ('नौ' -> '9'), else None."""
    return DIGW.get(norm(tok))


def collapse_digits(nt: str) -> str:
    """Merge runs of digit words / digit tokens so 'नौ आठ सात' == '987'."""
    out: list[str] = []
    buf = ""
    for tok in nt.split():
        d = _digit_word(tok)
        if d is not None:
            buf += d
        elif tok.isdigit():
            buf += tok
        else:
            if buf:
                out.append(buf)
                buf = ""
            out.append(tok)
    if buf:
        out.append(buf)
    return " ".join(out)


def chunk_digit_words(text: str, chunk_size: int = 5) -> str:
    """Insert a pause comma after every chunk_size spoken digits to improve TTS prosody."""
    if chunk_size <= 0:
        return text
    tokens = text.split()
    is_digit = [_digit_word(tok) is not None for tok in tokens]
    out = []
    digit_streak = 0
    last = len(tokens) - 1
    for i, tok in enumerate(tokens):
        out.append(tok)
        if is_digit[i]:
            digit_streak += 1
            if digit_streak == chunk_size and i < last and is_digit[i + 1]:
                if not tok.endswith(","):
                    out[-1] = tok + ","
                digit_streak = 0
        else:
            digit_streak = 0
    return " ".join(out)


UNITS_0_TO_99: dict[int, str] = {
    0: "शून्य", 1: "एक", 2: "दो", 3: "तीन", 4: "चार", 5: "पाँच",
    6: "छह", 7: "सात", 8: "आठ", 9: "नौ", 10: "दस",
    11: "ग्यारह", 12: "बारह", 13: "तेरह", 14: "चौदह", 15: "पंद्रह",
    16: "सोलह", 17: "सत्रह", 18: "अठारह", 19: "उन्नीस", 20: "बीस",
    21: "इक्कीस", 22: "बाईस", 23: "तेईस", 24: "चौबीस", 25: "पच्चीस",
    26: "छब्बीस", 27: "सत्ताईस", 28: "अट्ठाईस", 29: "उनतीस", 30: "तीस",
    31: "इकतीस", 32: "बत्तीस", 33: "तैंतीस", 34: "चौंतीस", 35: "पैंतीस",
    36: "छत्तीस", 37: "सैंतीस", 38: "अड़तीस", 39: "उनतालीस", 40: "चालीस",
    41: "इकतालीस", 42: "बयालीस", 43: "तैंतालीस", 44: "चवालीस", 45: "पैंतालीस",
    46: "छियालीस", 47: "सैंतालीस", 48: "अड़तालीस", 49: "उनचास", 50: "पचास",
    51: "इक्यावन", 52: "बावन", 53: "तिरपन", 54: "चौवन", 55: "पचपन",
    56: "छप्पन", 57: "सत्तावन", 58: "अट्ठावन", 59: "उनसठ", 60: "साठ",
    61: "इकसठ", 62: "बासठ", 63: "तिरसठ", 64: "चौंसठ", 65: "पैंसठ",
    66: "छियासठ", 67: "सरसठ", 68: "अड़सठ", 69: "उनहत्तर", 70: "सत्तर",
    71: "इकहत्तर", 72: "बहत्तर", 73: "तिहत्तर", 74: "चौहत्तर", 75: "पचहत्तर",
    76: "छिहत्तर", 77: "सतहत्तर", 78: "अठहत्तर", 79: "उनासी", 80: "अस्सी",
    81: "इक्यासी", 82: "बयासी", 83: "तिरासी", 84: "चौरासी", 85: "पचासी",
    86: "छियासी", 87: "सतासी", 88: "अट्ठासी", 89: "नवासी", 90: "नब्बे",
    91: "इक्यानवे", 92: "बानवे", 93: "तिरानवे", 94: "चौरानवे", 95: "पंचानवे",
    96: "छियानवे", 97: "सत्तानवे", 98: "अट्ठानवे", 99: "निन्यानवे"
}


def number_to_hindi(n: int) -> str:
    """Convert a positive integer into standard spoken Devanagari Hindi words."""
    if n < 0:
        return "माइनस " + number_to_hindi(abs(n))
    if n in UNITS_0_TO_99:
        return UNITS_0_TO_99[n]

    parts: list[str] = []
    crore = n // 10000000
    n %= 10000000
    if crore > 0:
        parts.append(number_to_hindi(crore) + " करोड़")

    lakh = n // 100000
    n %= 100000
    if lakh > 0:
        parts.append(number_to_hindi(lakh) + " लाख")

    thousand = n // 1000
    n %= 1000
    if thousand > 0:
        parts.append(number_to_hindi(thousand) + " हज़ार")

    hundred = n // 100
    n %= 100
    if hundred > 0:
        parts.append(number_to_hindi(hundred) + " सौ")

    if n > 0:
        parts.append(UNITS_0_TO_99[n])

    return " ".join(parts)


ALIAS_MAP: dict[str, str] = {
    # Numbers, Currency & Units
    "lakh": "लाख",
    "lakhs": "लाख",
    "crore": "करोड़",
    "crores": "करोड़",
    "thousand": "हज़ार",
    "thousands": "हज़ार",
    "hundred": "सौ",
    "hundreds": "सौ",
    "percent": "प्रतिशत",
    "percentage": "प्रतिशत",
    "rupee": "रुपये",
    "rupees": "रुपये",
    "rs": "रुपये",
    "inr": "रुपये",
    "zero": "शून्य",
    # Banking & Finance
    "hdfc": "एचडीएफसी",
    "sbi": "एसबीआई",
    "icici": "आईसीआईसीआई",
    "pnb": "पीएनबी",
    "bob": "बीओबी",
    "rbi": "आरबीआई",
    "lic": "एलआईसी",
    "npci": "एनपीसीआई",
    "sebi": "सेबी",
    "kotak": "कोटक",
    "axis": "एक्सिस",
    "canara": "केनरा",
    "paytm": "पेटीएम",
    "phonepe": "फोनपे",
    "bharatpe": "भारतपे",
    "cred": "क्रेड",
    "muthoot": "मुथूट",
    "bajaj": "बजाज",
    "bank": "बैंक",
    "otp": "ओटीपी",
    "pin": "पिन",
    "pincode": "पिन कोड",
    "ifsc": "आईएफएससी",
    "cvv": "सीवीवी",
    "uan": "यूएएन",
    "crn": "सीआरएन",
    "upi": "यूपीआई",
    "gst": "जीएसटी",
    "atm": "एटीएम",
    "rtgs": "आरटीजीएस",
    "neft": "एनईएफटी",
    "emi": "ईएमआई",
    "sip": "एसआईपी",
    # Tech & Telecom
    "jio": "जियो",
    "airtel": "एयरटेल",
    "bsnl": "बीएसएनएल",
    "vi": "वीआई",
    "vodafone": "वोडाफोन",
    "tcs": "टीसीएस",
    "infosys": "इंफोसिस",
    "google": "गूगल",
    "amazon": "अमेज़न",
    "flipkart": "फ्लिपकार्ट",
    "swiggy": "स्विगी",
    "zomato": "ज़ोमैटो",
    "zepto": "ज़ेप्टो",
    "blinkit": "ब्लिंकइट",
    "meesho": "मीशो",
    "myntra": "मिंत्रा",
    "nykaa": "नायका",
    "bigbasket": "बिगबास्केट",
    "sim": "सिम",
    "esim": "ई-सिम",
    "wifi": "वाई-फाई",
    "sms": "एसएमएस",
    "id": "आईडी",
    # Travel & Transport
    "pnr": "पीएनआर",
    "train": "ट्रेन",
    "flight": "फ्लाइट",
    "indigo": "इंडिगो",
    "spicejet": "स्पाइसजेट",
    "ola": "ओला",
    "uber": "उबर",
    "redbus": "रेडबस",
    "irctc": "आईआरसीटीसी",
    "dmrc": "डीएमआरसी",
    "fastag": "फास्टैग",
    # Healthcare
    "aiims": "एम्स",
    "apollo": "अपोलो",
    "fortis": "फोर्टिस",
    "medanta": "मेदांता",
    "max": "मैक्स",
    "opd": "ओपीडी",
    "icu": "आईसीयू",
    "mri": "एमआरआई",
    # Government, Education & Institutions
    "nta": "नेशनल टेस्टिंग एजेंसी",
    "rwa": "रेजिडेंट वेलफेयर एसोसिएशन",
    "epfo": "कर्मचारी भविष्य निधि संगठन",
    "pf": "पीएफ",
    "uidai": "भारतीय विशिष्ट पहचान प्राधिकरण",
    "aadhaar": "आधार",
    "aadhar": "आधार",
    "pan": "पैन",
    "kyc": "केवाईसी",
    "ekyc": "ई-केवाईसी",
    "ugc": "विश्वविद्यालय अनुदान आयोग",
    "cbse": "केंद्रीय माध्यमिक शिक्षा बोर्ड",
    "iit": "आईआईटी",
    "nit": "एनआईटी",
    "iim": "आईआईएम",
    "ignou": "इग्नू",
    "isro": "इसरो",
    "bcci": "बीसीसीआई",
    "ipl": "आईपीएल",
    "imd": "भारतीय मौसम विज्ञान विभाग",
    "fir": "एफआईआर",
    "esic": "ईएसआईसी",
    "nhai": "एनएचएआई",
    "dda": "डीडीए",
    "pib": "पीआईबी",
    "igl": "आईजीएल",
    "tata": "टाटा",
    # Conversational & Office Loanwords
    "meeting": "मीटिंग",
    "project": "प्रोजेक्ट",
    "deadline": "डेडलाइन",
    "office": "ऑफिस",
    "hospital": "हॉस्पिटल",
    "doctor": "डॉक्टर",
    "police": "पुलिस",
    "court": "कोर्ट",
    "case": "केस",
    "ticket": "टिकट",
    "booking": "बुकिंग",
    "station": "स्टेशन",
    "platform": "प्लेटफॉर्म",
    "card": "कार्ड",
    "debit": "डेबिट",
    "credit": "क्रेडिट",
    "account": "अकाउंट",
    "branch": "ब्रांच",
    "manager": "मैनेजर",
    "customer": "कस्टमर",
    "support": "सपोर्ट",
    "helpline": "हेल्पलाइन",
    "service": "सर्विस",
    "call": "कॉल",
    "message": "मैसेज",
    "email": "ईमेल",
    "mail": "मेल",
    "post": "पोस्ट",
    "speed": "स्पीड",
    "network": "नेटवर्क",
    "data": "डेटा",
    "recharge": "रिचार्ज",
    "plan": "प्लान",
    "pack": "पैक",
    "online": "ऑनलाइन",
    "offline": "ऑफलाइन",
    "website": "वेबसाइट",
    "portal": "पोर्टल",
    "app": "ऐप",
    "link": "लिंक",
    "download": "डाउनलोड",
    "upload": "अपलोड",
    "password": "पासवर्ड",
    "login": "लॉगिन",
    "status": "स्टेटस",
    "update": "अपडेट",
    "check": "चेक",
    "bill": "बिल",
    "meter": "मीटर",
    "gas": "गैस",
    "cylinder": "सिलेंडर",
    "agency": "एजेंसी",
    "tax": "टैक्स",
    "challan": "चालान",
    "license": "लाइसेंस",
    "passport": "पासपोर्ट",
    "insurance": "इंश्योरेंस",
    "policy": "पॉलिसी",
    "claim": "क्लेम",
    "agent": "एजेंट",
    "school": "स्कूल",
    "college": "कॉलेज",
    "university": "यूनिवर्सिटी",
    "exam": "एग्जाम",
    "result": "रिजल्ट",
    "admit": "एडमिट",
    "number": "नंबर",
    "covid": "कोविड",
    "corona": "कोरोना",
    "vaccine": "वैक्सीन",
    "dose": "डोज़",
    "certificate": "सर्टिफिकेट",
    "cheque": "चेक",
    "passbook": "पासबुक",
    "balance": "बैलेंस",
    "statement": "स्टेटमेंट",
    "payment": "पेमेंट",
    "transfer": "ट्रांसफर",
    "whatsapp": "व्हाट्सएप",
    "youtube": "यूट्यूब",
    # Additional high-frequency loanwords
    "mobile": "मोबाइल",
    "code": "कोड",
    "care": "केयर",
    "loan": "लोन",
    "deposit": "डिपॉजिट",
    "appointment": "अपॉइंटमेंट",
    "patient": "पेशेंट",
    "nurse": "नर्स",
    "test": "टेस्ट",
    "report": "रिपोर्ट",
    "driver": "ड्राइवर",
    "order": "ऑर्डर",
    "cancel": "कैंसिल",
    "refund": "रिफंड",
    "ok": "ठीक",
    "please": "कृपया",
    "sir": "सर",
    "blood": "ब्लड",
    "fee": "फीस",
    "fees": "फीस",
    "charge": "चार्ज",
    "charges": "चार्ज",
}


_RE_SLASH_DASH = re.compile(r"/\s*-")
_RE_CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})\b(\s*बजे)?")
_RE_CUR_PREFIX = re.compile(r"(?:₹|\b(?:rs\.?|inr|rupees?)\b)\s*(\d+(?:,\d+)*(?:\.\d+)?)", re.IGNORECASE)
_RE_CUR_SUFFIX = re.compile(r"(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:₹|\b(?:rs\.?|inr|rupees?)\b)", re.IGNORECASE)
_RE_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_RE_RUPEE_AMOUNT = re.compile(r"(\d+(?:,\d+)*(?:\.\d+)?)\s*रुपये")
_RE_COMMA_DECIMAL = re.compile(r"\b\d{1,3}(?:,\d+)+\.\d+\b")
_RE_COMMA_INT = re.compile(r"\b\d{1,3}(?:,\d+)+\b")
_RE_DECIMAL = re.compile(r"\b\d+\.\d+\b")
_RE_INT = re.compile(r"\b\d+\b")
_RE_NON_WORD = re.compile(r"[^\w]")


def _spell_digits(digits: str) -> str:
    """'905' -> 'नौ शून्य पाँच' (raises on non-digits, like the original inline code)."""
    return " ".join(UNITS_0_TO_99[int(d)] for d in digits)


def _decimal_words(int_raw: str, dec_raw: str, mode: str) -> str:
    """Spoken form of <int_raw>.<dec_raw>, digit-by-digit for the int part in 'digits' mode."""
    int_part = int(int_raw) if int_raw else 0
    int_words = _spell_digits(str(int_part)) if mode == "digits" else number_to_hindi(int_part)
    return f"{int_words} दशमलव {_spell_digits(dec_raw)}"


def _repl_clock(m: re.Match) -> str:
    """'9:00 बजे' -> '9 बजे', '5:30' -> '5 बजकर 30 मिनट' (digits are spelled out by later steps)."""
    hh, mm = m.group(1), m.group(2)
    if int(mm) == 0:
        return f"{int(hh)} बजे"
    return f"{int(hh)} बजकर {int(mm)} मिनट"


def _repl_amount(m: re.Match, mode: str) -> str:
    raw = m.group(1).replace(",", "")
    try:
        if "." in raw:
            parts = raw.split(".")
            return f"{_decimal_words(parts[0], parts[1], mode)} रुपये".strip()
        if mode == "digits":
            return _spell_digits(raw) + " रुपये"
        return number_to_hindi(int(raw)) + " रुपये"
    except Exception:
        return m.group()


def _repl_decimal(m: re.Match, mode: str) -> str:
    # Covers both "1,50,000.50" and "7.5": commas are dropped from the integer part.
    parts = m.group().split(".")
    try:
        return _decimal_words(parts[0].replace(",", ""), parts[1], mode).strip()
    except Exception:
        return m.group()


def _repl_commas(m: re.Match, mode: str) -> str:
    raw = m.group().replace(",", "")
    try:
        return _spell_digits(raw) if mode == "digits" else number_to_hindi(int(raw))
    except Exception:
        return m.group()


def _repl_int(m: re.Match, mode: str) -> str:
    raw = m.group()
    try:
        # 'digits' mode, and 10+ digit phone/account numbers in 'compound' mode, go digit by digit;
        # otherwise 1-9 digits become cardinal words (25000 -> पच्चीस हज़ार).
        if mode == "digits" or len(raw) >= 10:
            return _spell_digits(raw)
        return number_to_hindi(int(raw))
    except Exception:
        return m.group()


@lru_cache(maxsize=32768)
def normalize_whisper_to_devanagari(text: str, mode: str = "compound") -> str:
    """Normalize Whisper hypothesis by converting Arabic/Devanagari numerals to spoken

    Devanagari Hindi words, currency markers to रुपये, percentages to प्रतिशत,
    plain digit sequences (PINs, OTPs, PNRs, accounts) to digit-by-digit words,
    and common Latin acronyms to phonetic Devanagari.
    Prevents false CER inflation caused by script/numeral mismatches.

    mode:
      - 'compound': converts cardinal amounts (up to 9 digits, e.g. 25000 -> पच्चीस हज़ार),
        and >=10 digits to digit-by-digit (phone numbers).
      - 'digits': converts all numbers digit-by-digit (e.g. 25000 -> दो पाँच शून्य शून्य शून्य).
    """
    if not text:
        return ""

    # Translate Devanagari numerals to ASCII digits first
    t = text.translate(_DEV_DIG)

    # Clean standalone or trailing currency slashes (e.g. 500/- or रुपये/-)
    t = _RE_SLASH_DASH.sub("", t)

    # 0. Clock times (5:30, 9:00 बजे) -> spoken "H बजकर MM मिनट" / "H बजे"
    t = _RE_CLOCK.sub(_repl_clock, t)

    # 1. Currency symbols/prefixes/suffixes (₹15,000, Rs. 15,000, INR 15000, 500 rupees) -> "<n> रुपये"
    t = _RE_CUR_PREFIX.sub(r"\1 रुपये", t)
    t = _RE_CUR_SUFFIX.sub(r"\1 रुपये", t)

    # 2. Percentage symbol (% -> प्रतिशत)
    t = _RE_PERCENT.sub(r"\1 प्रतिशत", t)

    # 3. Amounts qualified with रुपये ("50000 रुपये" -> "पचास हज़ार रुपये")
    t = _RE_RUPEE_AMOUNT.sub(lambda m: _repl_amount(m, mode), t)
    # 4. Commas AND decimals (1,50,000.50) -> must run before plain comma integers
    t = _RE_COMMA_DECIMAL.sub(lambda m: _repl_decimal(m, mode), t)
    # 5. Commas (Indian/Western grouping, 1,50,000 or 66,000)
    t = _RE_COMMA_INT.sub(lambda m: _repl_commas(m, mode), t)
    # 6. Plain decimals (7.5 -> सात दशमलव पाँच)
    t = _RE_DECIMAL.sub(lambda m: _repl_decimal(m, mode), t)
    # 7. Standalone integers (cardinal vs digit-by-digit)
    t = _RE_INT.sub(lambda m: _repl_int(m, mode), t)

    # 8. Common English brand/bank acronyms and loanwords -> Devanagari (keeping trailing punctuation)
    return " ".join(_alias_token(tok) for tok in t.split())


@lru_cache(maxsize=65536)
def _alias_token(tok: str) -> str:
    """Devanagari form of a Latin brand/loanword token (keeping trailing punctuation), else tok."""
    clean_tok = _RE_NON_WORD.sub("", tok).lower()
    alias = ALIAS_MAP.get(clean_tok)
    if alias is None:
        return tok
    trail = tok[len(clean_tok):] if tok.lower().startswith(clean_tok) else ""
    return alias + trail
