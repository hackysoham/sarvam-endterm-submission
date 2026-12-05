"""Key-span matching (exact + tolerant) and WER/CER computation."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, NamedTuple, Sequence
import numpy as np

from .normalize import (
    UNITS_0_TO_99,
    collapse_digits,
    digits_only,
    norm,
    normalize_whisper_to_devanagari,
    nosp,
)

_DEV = re.compile(r"[\u0900-\u097F]")
_NOFUZZY_WORDS = [
    "नहीं", "नही", "मत", "हजार", "लाख", "करोड", "पचास", "पच्चीस", "पैंतालीस",
    "चालीस", "बारह", "तेरह", "पंद्रह", "उन्नीस", "नब्बे", "बीस", "सोमवार",
    "मंगलवार", "जनवरी", "नवंबर", "बजे", "बजकर",
]
_NOFUZZY = re.compile("|".join(re.escape(nosp(norm(w))) for w in _NOFUZZY_WORDS))


# Every spoken number word (both spellings of 53/87 normalize to one form): keys containing one are
# matched as whole numbers, never fuzzily and never inside a longer number.
_NUM_WORDS = frozenset(
    norm(w) for w in (
        *UNITS_0_TO_99.values(), "तिरेपन", "सत्तासी", "सौ", "हज़ार", "हजार", "लाख", "करोड़", "करोड",
        "डेढ़", "ढाई", "साढ़े", "सवा", "पौने", "दशमलव", "शून्य", "ज़ीरो", "जीरो", "छः", "छे",
    )
)


def _is_num_token(tok: str) -> bool:
    return tok in _NUM_WORDS or tok.isdigit()


_fuzz = None


def _fuzzy_in(a: str, tn: str, thr: int) -> bool:
    """Approximate substring match for names and brands (6+ chars, never negations/numbers).

    The best-matching window must start with the key's first letter, so a different name that
    merely rhymes ('मोहन वर्मा' for 'रोहन शर्मा') is not accepted.
    """
    global _fuzz
    if len(a) < 6 or not tn or _NOFUZZY.search(a):
        return False
    if _fuzz is None:
        from rapidfuzz import fuzz
        _fuzz = fuzz
    if len(a) > len(tn):
        return a[0] == tn[0] and _fuzz.ratio(a, tn) >= thr
    al = _fuzz.partial_ratio_alignment(a, tn)
    return al is not None and al.score >= thr and tn[al.dest_start:al.dest_start + 1] == a[0]


ORGANIZATION_ACRONYMS: dict[str, list[str]] = {
    # Education & Institutions
    "नेशनल टेस्टिंग एजेंसी": ["nta", "एनटीए", "national testing agency"],
    "विश्वविद्यालय अनुदान आयोग": ["ugc", "यूजीसी"],
    "केंद्रीय माध्यमिक शिक्षा बोर्ड": ["cbse", "सीबीएसई"],
    "भारतीय प्रौद्योगिकी संस्थान": ["iit", "आईआईटी"],
    "राष्ट्रीय प्रौद्योगिकी संस्थान": ["nit", "एनआईटी"],
    "भारतीय प्रबंधन संस्थान": ["iim", "आईआईएम"],
    "इग्नू": ["ignou", "इन्दिरा गांधी राष्ट्रीय मुक्त विश्वविद्यालय"],
    "संघ लोक सेवा आयोग": ["upsc", "यूपीएससी"],
    "कर्मचारी चयन आयोग": ["ssc", "एसएससी"],
    "दिल्ली विश्वविद्यालय": ["du", "डीयू"],
    "बनारस हिंदू विश्वविद्यालय": ["bhu", "बीएचयू"],
    "जवाहरलाल नेहरू विश्वविद्यालय": ["jnu", "जेएनयू"],
    # Government & Public Services
    "रेजिडेंट वेलफेयर एसोसिएशन": ["rwa", "आरडब्ल्यूए"],
    "कर्मचारी भविष्य निधि संगठन": ["epfo", "ईपीएफओ", "पीएफ", "pf"],
    "भारतीय विशिष्ट पहचान प्राधिकरण": ["uidai", "आधार", "aadhaar"],
    "भारतीय मौसम विज्ञान विभाग": ["imd", "मौसम विभाग"],
    "कर्मचारी राज्य बीमा निगम": ["esic", "ईएसआईसी"],
    "राष्ट्रीय राजमार्ग प्राधिकरण": ["nhai", "एनएचएआई"],
    "दिल्ली विकास प्राधिकरण": ["dda", "डीडीए"],
    "प्रेस सूचना ब्यूरो": ["pib", "पीआईबी"],
    "प्रथम सूचना रिपोर्ट": ["fir", "एफआईआर"],
    "केंद्रीय प्रत्यक्ष कर बोर्ड": ["cbdt", "सीबीडीटी"],
    "राष्ट्रीय सूचना विज्ञान केंद्र": ["nic", "एनआईसी"],
    "डाक विभाग इंडिया पोस्ट": ["india post", "भारतीय डाक", "डाकघर"],
    "प्रवर्तन निदेशालय": ["ed", "ईडी"],
    "केंद्रीय जांच ब्यूरो": ["cbi", "सीबीआई"],
    "भारतीय प्रतिभूति और विनिमय बोर्ड": ["sebi", "सेबी"],
    "भारतीय बीमा विनियामक प्राधिकरण": ["irdai", "इरडा"],
    # Banking & Financial
    "भारतीय स्टेट बैंक": ["sbi", "एसबीआई", "स्टेट बैंक ऑफ़ इंडिया"],
    "स्टेट बैंक ऑफ़ इंडिया": ["sbi", "एसबीआई", "भारतीय स्टेट बैंक"],
    "पंजाब नेशनल बैंक": ["pnb", "पीएनबी"],
    "एचडीएफसी बैंक": ["hdfc", "एचडीएफसी"],
    "आईसीआईसीआई बैंक": ["icici", "आईसीआईसीआई"],
    "बैंक ऑफ़ बड़ौदा": ["bob", "बीओबी"],
    "कोटक महिंद्रा बैंक": ["kotak", "कोटक"],
    "एक्सिस बैंक": ["axis", "एक्सिस"],
    "केनरा बैंक": ["canara", "केनरा"],
    "यूनियन बैंक ऑफ़ इंडिया": ["ubi", "यूनियन बैंक"],
    "बैंक ऑफ़ इंडिया": ["boi", "बीओआई"],
    "इंडियन बैंक": ["indian bank"],
    "सेंट्रल बैंक ऑफ़ इंडिया": ["central bank", "सेंट्रल बैंक"],
    "यूको बैंक": ["uco", "यूको"],
    "बैंक ऑफ़ महाराष्ट्र": ["bom", "महाराष्ट्र बैंक"],
    "इंडसइंड बैंक": ["indusind", "इंडसइंड"],
    "आईडीएफसी फर्स्ट बैंक": ["idfc", "आईडीएफसी"],
    "येस बैंक": ["yes bank"],
    "फेडरल बैंक": ["federal bank"],
    "बंधन बैंक": ["bandhan bank"],
    "आरबीएल बैंक": ["rbl", "आरबीएल"],
    "एयू स्मॉल फाइनेंस बैंक": ["au bank", "एयू बैंक"],
    "इक्विटास स्मॉल फाइनेंस बैंक": ["equitas", "इक्विटास"],
    "उज्जीवन स्मॉल फाइनेंस बैंक": ["ujjivan", "उज्जीवन"],
    "एयरटेल पेमेंट्स बैंक": ["airtel payments bank", "एयरटेल बैंक"],
    "इंडिया पोस्ट पेमेंट्स बैंक": ["ippb", "आईपीपीबी"],
    "नेशनल पेमेंट्स कॉर्पोरेशन ऑफ़ इंडिया": ["npci", "एनपीसीआई"],
    "रिज़र्व बैंक ऑफ़ इंडिया": ["rbi", "आरबीआई"],
    "पेटीएम पेमेंट्स बैंक": ["paytm", "पेटीएम"],
    "फोनपे": ["phonepe", "phone pe"],
    "गूगल पे": ["google pay", "gpay", "जीपे"],
    "भारतपे": ["bharatpe", "bharat pe"],
    "मुथूट फाइनेंस": ["muthoot", "मुथूट"],
    "बजाज फिनसर्व": ["bajaj finserv", "बजाज"],
    "बजाज फाइनेंस": ["bajaj finance"],
    "श्रीराम फाइनेंस": ["shriram finance"],
    "चोलामंडलम फाइनेंस": ["chola", "चोला"],
    "टाटा कैपिटल": ["tata capital"],
    "एलएंडटी फाइनेंस": ["l&t finance", "एलएंडटी"],
    "भारतीय जीवन बीमा निगम": ["lic", "एलआईसी"],
    "एसबीआई लाइफ": ["sbi life"],
    "एचडीएफसी लाइफ": ["hdfc life"],
    "स्टार हेल्थ इंश्योरेंस": ["star health"],
    "केयर हेल्थ इंश्योरेंस": ["care health"],
    "ज़ेरोधा": ["zerodha"],
    "ग्रो": ["groww"],
    "अपस्टॉक्स": ["upstox"],
    "एंजेल वन": ["angel one"],
    "पॉलिसीबाज़ार": ["policybazaar", "policy bazaar"],
    "पैसाबाज़ार": ["paisabazaar"],
    "मोबिक्विक": ["mobikwik"],
    "रेज़रपे": ["razorpay"],
    "कैशफ्री": ["cashfree"],
    # Healthcare
    "अखिल भारतीय आयुर्विज्ञान संस्थान": ["aiims", "एम्स"],
    "अपोलो हॉस्पिटल्स": ["apollo", "अपोलो"],
    "फोर्टिस हेल्थकेयर": ["fortis", "फोर्टिस"],
    "मेदांता द मेडिसिटी": ["medanta", "मेदांता"],
    "मैक्स सुपर स्पेशलिटी": ["max", "मैक्स"],
    "मणिपाल हॉस्पिटल्स": ["manipal", "मणिपाल"],
    "नारायण हृदयालय": ["narayana health", "नारायण"],
    "सर गंगा राम हॉस्पिटल": ["ganga ram"],
    "टाटा मेमोरियल हॉस्पिटल": ["tmh", "टाटा मेमोरियल"],
    "डॉ लाल पैथलैब्स": ["lal pathlabs", "लाल पैथलैब"],
    "मेट्रोपोलिस हेल्थकेयर": ["metropolis", "मेट्रोपोलिस"],
    "थायरोकेयर": ["thyrocare", "थायरोकेयर"],
    "नेशनल हेल्थ अथॉरिटी": ["nha", "एनएचए", "आयुष्मान भारत"],
    # Travel & Telecom
    "भारत संचार निगम लिमिटेड": ["bsnl", "बीएसएनएल"],
    "रिलायंस जियो": ["jio", "जियो"],
    "भारती एयरटेल": ["airtel", "एयरटेल"],
    "वोडाफोन आइडिया": ["vi", "वीआई", "vodafone"],
    "टाटा प्ले": ["tata play", "टाटा स्काई"],
    "टाटा कंसल्टेंसी सर्विसेज": ["tcs", "टीसीएस"],
    "दिल्ली मेट्रो रेल कॉर्पोरेशन": ["dmrc", "डीएमआरसी"],
    "आईआरसीटीसी": ["irctc", "भारतीय रेलवे"],
    "इंडियन रेलवे केटरिंग एंड टूरिज्म कॉर्पोरेशन": ["irctc", "आईआरसीटीसी"],
    "इंडिगो एयरलाइंस": ["indigo", "इंडिगो"],
    "विस्तारा एयरलाइंस": ["vistara", "विस्तारा"],
    "अकासा एयर": ["akasa", "akasa air"],
    "स्पाइसजेट": ["spicejet"],
    "एयर इंडिया": ["air india"],
    "मेकमाईट्रिप": ["makemytrip", "एमएमटी"],
    "ईज़माईट्रिप": ["easemytrip"],
    "यात्रा": ["yatra"],
    "इक्सिगो": ["ixigo"],
    "रेडबस": ["redbus"],
    "ओला कैब्स": ["ola", "ओला"],
    "उबर इंडिया": ["uber", "उबर"],
    "रैपिडो": ["rapido"],
    "ब्लू डार्ट एक्सप्रेस": ["blue dart", "ब्लू डार्ट"],
    "दिल्लीवरी": ["delhivery"],
    "डीटीडीसी कोरियर": ["dtdc", "डीटीडीसी"],
    "इंद्रप्रस्थ गैस लिमिटेड": ["igl", "आईजीएल"],
    "महानगर गैस लिमिटेड": ["mgl", "एमजीएल"],
    "टाटा वनएमजी": ["1mg", "tata 1mg", "वनएमजी"],
    # Sports & Legal
    "भारतीय क्रिकेट कंट्रोल बोर्ड": ["bcci", "बीसीसीआई"],
    "इंडियन प्रीमियर लीग": ["ipl", "आईपीएल"],
    "सुप्रीम कोर्ट ऑफ़ इंडिया": ["supreme court", "सुप्रीम कोर्ट"],
    "दिल्ली हाईकोर्ट": ["high court", "हाईकोर्ट"],
    "राष्ट्रीय उपभोक्ता विवाद निवारण आयोग": ["ncdrc", "उपभोक्ता फोरम"],
}

# Inverted bidirectional index for automatic acronym/full-name equivalence
ORGANIZATION_SYNONYMS: dict[str, list[str]] = {}
for _k, _syns in ORGANIZATION_ACRONYMS.items():
    _cluster = [_k] + list(_syns)
    for _term in _cluster:
        _term_lower = _term.lower()
        for _other in _cluster:
            if _other.lower() != _term_lower:
                ORGANIZATION_SYNONYMS.setdefault(_term_lower, []).append(_other)

NUMBER_VARIANTS: dict[str, list[str]] = {
    # Lakh variants
    "डेढ़ लाख": ["1.5 लाख", "1.5 lakh", "एक लाख पचास हज़ार", "एक दशमलव पाँच लाख"],
    "ढाई लाख": ["2.5 लाख", "2.5 lakh", "दो लाख पचास हज़ार", "दो दशमलव पाँच लाख"],
    "सवा लाख": ["1.25 लाख", "1.25 lakh", "एक लाख पच्चीस हज़ार", "एक दशमलव दो पाँच लाख"],
    "पौने दो लाख": ["1.75 लाख", "1.75 lakh", "एक लाख पचहत्तर हज़ार", "एक दशमलव सात पाँच लाख"],
    "पौने तीन लाख": ["2.75 लाख", "2.75 lakh", "दो लाख पचहत्तर हज़ार", "दो दशमलव सात पाँच लाख"],
    "साढ़े तीन लाख": ["3.5 लाख", "3.5 lakh", "तीन लाख पचास हज़ार", "तीन दशमलव पाँच लाख"],
    "साढ़े चार लाख": ["4.5 लाख", "4.5 lakh", "चार लाख पचास हज़ार", "चार दशमलव पाँच लाख"],
    "साढ़े पाँच लाख": ["5.5 लाख", "5.5 lakh", "पाँच लाख पचास हज़ार", "पाँच दशमलव पाँच लाख"],
    "साढ़े पांच लाख": ["5.5 लाख", "5.5 lakh", "पाँच लाख पचास हज़ार", "पाँच दशमलव पाँच लाख"],
    "साढ़े छह लाख": ["6.5 लाख", "6.5 lakh", "छह लाख पचास हज़ार", "छह दशमलव पाँच लाख"],
    "साढ़े सात लाख": ["7.5 लाख", "7.5 lakh", "सात लाख पचास हज़ार", "सात दशमलव पाँच लाख"],
    "साढ़े आठ लाख": ["8.5 लाख", "8.5 lakh", "आठ लाख पचास हज़ार", "आठ दशमलव पाँच लाख"],
    "साढ़े नौ लाख": ["9.5 लाख", "9.5 lakh", "नौ लाख पचास हज़ार", "नौ दशमलव पाँच लाख"],
    "साढ़े दस लाख": ["10.5 लाख", "10.5 lakh", "दस लाख पचास हज़ार", "दस दशमलव पाँच लाख"],
    # Crore variants
    "डेढ़ करोड़": ["1.5 करोड़", "1.5 crore", "एक करोड़ पचास लाख", "एक दशमलव पाँच करोड़"],
    "ढाई करोड़": ["2.5 करोड़", "2.5 crore", "दो करोड़ पचास लाख", "दो दशमलव पाँच करोड़"],
    "सवा करोड़": ["1.25 करोड़", "1.25 crore", "एक करोड़ पच्चीस लाख"],
    "पौने दो करोड़": ["1.75 करोड़", "1.75 crore", "एक करोड़ पचहत्तर लाख"],
    "पौने तीन करोड़": ["2.75 करोड़", "2.75 crore", "दो करोड़ पचहत्तर लाख"],
    "साढ़े तीन करोड़": ["3.5 करोड़", "3.5 crore", "तीन करोड़ पचास लाख", "तीन दशमलव पाँच करोड़"],
    "साढ़े चार करोड़": ["4.5 करोड़", "4.5 crore", "चार लाख पचास लाख", "चार दशमलव पाँच करोड़"],
    "साढ़े पाँच करोड़": ["5.5 करोड़", "5.5 crore", "पाँच करोड़ पचास लाख", "पाँच दशमलव पाँच करोड़"],
    "साढ़े पांच करोड़": ["5.5 करोड़", "5.5 crore", "पाँच करोड़ पचास लाख", "पाँच दशमलव पाँच करोड़"],
    # Thousand and Hundred variants
    "पंद्रह सौ": ["1500", "एक हज़ार पाँच सौ", "1.5k"],
    "पच्चीस सौ": ["2500", "दो हज़ार पाँच सौ", "2.5k"],
    "पैंतीस सौ": ["3500", "तीन हज़ार पाँच सौ", "3.5k"],
    "पैंतालीस सौ": ["4500", "चार हज़ार पाँच सौ", "4.5k"],
    "डेढ़ हज़ार": ["1500", "एक हज़ार पाँच सौ", "1.5k"],
    "डेढ़ हजार": ["1500", "एक हज़ार पाँच सौ", "1.5k"],
    "ढाई हज़ार": ["2500", "दो हज़ार पाँच सौ", "2.5k"],
    "ढाई हजार": ["2500", "दो हज़ार पाँच सौ", "2.5k"],
    "डेढ़ सौ": ["150", "एक सौ पचास"],
    "ढाई सौ": ["250", "दो सौ पचास"],
    "सवा सौ": ["125", "एक सौ पच्चीस"],
    "पौने दो सौ": ["175", "एक सौ पचहत्तर"],
    # Time expressions
    "साढ़े पाँच बजे": ["5:30 बजे", "5:30", "पाँच बजकर तीस मिनट", "पाँच तीस"],
    "साढ़े पांच बजे": ["5:30 बजे", "5:30", "पाँच बजकर तीस मिनट", "पाँच तीस"],
    "साढ़े चार बजे": ["4:30 बजे", "4:30", "चार बजकर तीस मिनट", "चार तीस"],
    "साढ़े छह बजे": ["6:30 बजे", "6:30", "छह बजकर तीस मिनट", "छह तीस"],
    "डेढ़ बजे": ["1:30 बजे", "1:30", "एक बजकर तीस मिनट", "एक तीस"],
    "ढाई बजे": ["2:30 बजे", "2:30", "दो बजकर तीस मिनट", "दो तीस"],
    "सवा पाँच बजे": ["5:15 बजे", "5:15", "पाँच बजकर पंद्रह मिनट"],
    "पौने छह बजे": ["5:45 बजे", "5:45", "पाँच बजकर पैंतालीस मिनट"],
}

_FRACTION_CANONICAL = [
    (re.compile(r"\b1\.5\s*(?:लाख|lakh)\b", re.IGNORECASE), "डेढ़ लाख"),
    (re.compile(r"\b2\.5\s*(?:लाख|lakh)\b", re.IGNORECASE), "ढाई लाख"),
    (re.compile(r"\b1\.25\s*(?:लाख|lakh)\b", re.IGNORECASE), "सवा लाख"),
    (re.compile(r"\b1\.75\s*(?:लाख|lakh)\b", re.IGNORECASE), "पौने दो लाख"),
    (re.compile(r"\b3\.5\s*(?:लाख|lakh)\b", re.IGNORECASE), "साढ़े तीन लाख"),
    (re.compile(r"\b4\.5\s*(?:लाख|lakh)\b", re.IGNORECASE), "साढ़े चार लाख"),
    (re.compile(r"\b1\.5\s*(?:करोड़|crore)\b", re.IGNORECASE), "डेढ़ करोड़"),
    (re.compile(r"\b2\.5\s*(?:करोड़|crore)\b", re.IGNORECASE), "ढाई करोड़"),
    (re.compile(r"\b1500\b"), "पंद्रह सौ"),
    (re.compile(r"\b2500\b"), "पच्चीस सौ"),
    (re.compile(r"\bएक हज़ार पाँच सौ\b"), "पंद्रह सौ"),
    (re.compile(r"\bदो हज़ार पाँच सौ\b"), "पच्चीस सौ"),
]


_HAS_ASCII_DIGIT = re.compile(r"[0-9]")
_ASCII_DIGIT = _HAS_ASCII_DIGIT


def canonicalize_fractions(text: str) -> str:
    """Canonicalize spoken/fractional numbers to unified Devanagari expressions."""
    # Every pattern needs an ASCII digit or the words "पाँच सौ"; skip the 12 regexes otherwise.
    if "पाँच सौ" not in text and not _HAS_ASCII_DIGIT.search(text):
        return text
    t = text
    for pat, rep in _FRACTION_CANONICAL:
        t = pat.sub(rep, t)
    return t


def build_transcript_cache(transcript: str) -> dict[str, Any]:
    """Precompute normalized hypothesis variants and tokens once for 15x faster key matching."""
    trans_comp = normalize_whisper_to_devanagari(transcript, mode="compound")
    trans_dig = normalize_whisper_to_devanagari(transcript, mode="digits")

    norm_raw = norm(transcript)
    norm_comp = norm(trans_comp)
    norm_dig = norm(trans_dig)

    c = {
        "raw": transcript,
        "trans_comp": trans_comp,
        "trans_dig": trans_dig,
        "dg_raw": digits_only(transcript),
        "dg_comp": digits_only(trans_comp),
        "dg_dig": digits_only(trans_dig),
        "tn_raw": nosp(norm_raw),
        "tn_comp": nosp(norm_comp),
        "tn_dig": nosp(norm_dig),
        "tokens_raw": set(norm_raw.split()),
        "tokens_comp": set(norm_comp.split()),
        "tokens_dig": set(norm_dig.split()),
        "toks_all": (tuple(norm_raw.split()), tuple(norm_comp.split()), tuple(norm_dig.split())),
        # Whole digit runs ('98765 43210' / 'नौ आठ ...' -> '9876543210'), so a code must match a
        # complete number, never a piece of a longer one.
        "digit_runs": frozenset(
            t for x in (norm_raw, norm_comp, norm_dig) for t in collapse_digits(x).split() if t.isdigit()
        ),
    }
    _add_lookup_views(c)
    return c


def _add_lookup_views(c: dict[str, Any]) -> None:
    """Add the combined views key_hit needs, so they are built once per transcript, not per key."""
    if "toks_all" not in c:  # cache built by an older caller
        c["toks_all"] = tuple(tuple(norm(c[k]).split()) for k in ("raw", "trans_comp", "trans_dig"))
        c["digit_runs"] = frozenset(
            t for k in ("raw", "trans_comp", "trans_dig") for t in collapse_digits(norm(c[k])).split() if t.isdigit()
        )
    c["all_tns"] = (c["tn_raw"], c["tn_comp"], c["tn_dig"])
    c["all_dgs"] = (c["dg_raw"], c["dg_comp"], c["dg_dig"])
    c["all_tokens"] = c["tokens_raw"] | c["tokens_comp"] | c["tokens_dig"]


_PAREN_BLOCK = re.compile(r"\(.*?\)")
_PAREN_INNER = re.compile(r"\((.*?)\)")
_AMOUNT_WORD = re.compile(r"लाख|करोड़|करोड|हज़ार|हजार|सौ|रुपये")
_PURE_NUMERAL = re.compile(r"[0-9 ,]+")
_NON_DIGIT = re.compile(r"\D")


class _Variant(NamedTuple):
    """Everything key_hit needs about one spelling variant; depends only on the variant text."""
    code_digits: str | None   # digit run to look for when it is a code (PIN/OTP/PNR, >= 4 digits)
    pure_digits: str          # digits of a pure numeral like "12,345" (else "")
    single_word: bool         # exactly one normalized word -> short forms need whole-token matches
    norm_a: str
    na_nosp: str
    na_comp: str
    na_dig: str
    is_dev: bool              # contains Devanagari -> eligible for fuzzy matching
    numeric: bool             # contains a number word/digit -> whole-number token matching, no fuzzy
    tok_forms: tuple          # token tuples of the plain/compound/digit forms (numeric variants)


def _expand_group(group: str) -> list[str]:
    """All explicit alternatives in 'a|b|c' plus their automatic expansions."""
    variants: list[str] = []
    for raw_alt in group.split("|"):
        alt_clean = raw_alt.strip()
        if not alt_clean:
            continue
        variants.append(alt_clean)

        # 1. Base name without parenthetical annotations
        base_clean = _PAREN_BLOCK.sub("", alt_clean).strip()
        if base_clean and base_clean != alt_clean:
            variants.append(base_clean)

        # 2. Acronyms/names inside parentheses e.g. '(एम्स)' -> 'एम्स'
        for ins in _PAREN_INNER.findall(alt_clean):
            if ins.strip():
                variants.append(ins.strip())

        # 3. Automatic acronyms & aliases for institutions (bidirectional equivalence)
        for k in (alt_clean, base_clean):
            k_low = k.lower()
            if k_low in ORGANIZATION_SYNONYMS:
                variants.extend(ORGANIZATION_SYNONYMS[k_low])
            elif k in ORGANIZATION_ACRONYMS:
                variants.extend(ORGANIZATION_ACRONYMS[k])

        # 4. Spoken number & fractional variants
        for num_k, num_vars in NUMBER_VARIANTS.items():
            if num_k in alt_clean or num_k in base_clean:
                variants.extend(num_vars)
    return variants


@lru_cache(maxsize=16384)
def _group_variants(group: str) -> tuple[_Variant, ...]:
    """Expanded + pre-normalized variants for a key group (keys repeat across retries, so cache)."""
    out: list[_Variant] = []
    seen: set[str] = set()
    for a in _expand_group(group):
        if a in seen:  # a repeated variant cannot change an any()-style result
            continue
        seen.add(a)
        digits_a = digits_only(a)
        is_code = _AMOUNT_WORD.search(a) is None and len(digits_a) >= 4
        pure = _NON_DIGIT.sub("", a) if _PURE_NUMERAL.fullmatch(a) else ""
        norm_a = norm(a)
        nc = norm(normalize_whisper_to_devanagari(a, mode="compound"))
        nd = norm(normalize_whisper_to_devanagari(a, mode="digits"))
        numeric = any(_is_num_token(t) for t in norm_a.split()) or any(ch.isdigit() for ch in norm_a)
        tok_forms = tuple(dict.fromkeys(tuple(x.split()) for x in (norm_a, nc, nd) if x.split()))
        out.append(_Variant(
            code_digits=digits_a if is_code else None,
            pure_digits=pure,
            single_word=len(norm_a.split()) == 1,
            norm_a=norm_a,
            na_nosp=nosp(norm_a),
            na_comp=nosp(nc),
            na_dig=nosp(nd),
            is_dev=_DEV.search(a) is not None,
            numeric=numeric,
            tok_forms=tok_forms,
        ))
    return tuple(out)


def _has_whole_number(key_toks: tuple, hyp_toks: tuple) -> bool:
    """key_toks occurs in hyp_toks and is not part of a longer number (no number word/digit right
    before or after it), so 'दो लाख' does not match inside 'दो लाख पचास हज़ार'."""
    k = len(key_toks)
    first = key_toks[0]
    # Only a number edge of the key can continue into a neighbouring number: "एक सेकंड, सही संख्या है"
    # followed by a spoken code is fine, "दो लाख" followed by "पचास हज़ार" is not.
    check_before, check_after = _is_num_token(first), _is_num_token(key_toks[-1])
    for i in range(len(hyp_toks) - k + 1):
        if hyp_toks[i] == first and hyp_toks[i:i + k] == key_toks:
            if check_before and i and _is_num_token(hyp_toks[i - 1]):
                continue
            if check_after and i + k < len(hyp_toks) and _is_num_token(hyp_toks[i + k]):
                continue
            return True
    return False


def key_hit(group: str, transcript: str, fuzzy: int | None = None, _cache: dict[str, Any] | None = None) -> bool:
    """Check if any spelling variant in group appears in transcript with false-positive guards."""
    c = _cache if _cache is not None else build_transcript_cache(transcript)
    if "all_tokens" not in c:  # cache built by an older caller
        _add_lookup_views(c)
    all_tns = c["all_tns"]
    all_dgs = c["all_dgs"]
    all_tokens = c["all_tokens"]

    digit_runs = c["digit_runs"]
    toks_all = c["toks_all"]

    for v in _group_variants(group):
        # Digit sequences (PINs, OTPs, PNRs, accounts >= 4 digits, never amounts or single digits):
        # must be a complete digit run, so 56789 does not pass for 6789 nor 1000 for 100.
        if v.code_digits is not None and v.code_digits in digit_runs:
            return True

        # Exact numeral matching for pure digit strings
        if v.pure_digits and v.pure_digits in digit_runs:
            return True

        if v.numeric:
            # Amounts, dates, times, spoken codes: whole-number token match, never fuzzy
            if any(_has_whole_number(kt, ht) for kt in v.tok_forms for ht in toks_all):
                return True
            continue

        # Short single words (<= 3 chars, e.g. 'कम', 'दो', 'दस') must match a whole token
        if v.single_word and len(v.na_nosp) <= 3:
            if v.norm_a in all_tokens:
                return True
        elif any(v.na_nosp in tn for tn in all_tns):
            return True

        for na in (v.na_comp, v.na_dig):
            if na:
                if v.single_word and len(na) <= 3:
                    if na in all_tokens:
                        return True
                elif any(na in tn for tn in all_tns):
                    return True

        if fuzzy and v.is_dev and any(_fuzzy_in(v.na_nosp, tn, fuzzy) for tn in all_tns):
            return True

    return False


def entity_score(
    keys: list[str],
    transcript: str,
    fuzzy: int | None = None,
    _cache: dict[str, Any] | None = None,
) -> tuple[int, int, list[bool]]:
    """Score key-span coverage in transcript using cached transcript normalizations."""
    if _cache is None:
        _cache = build_transcript_cache(transcript)
    hits = [key_hit(g, transcript, fuzzy, _cache=_cache) for g in keys]
    return sum(hits), len(hits), hits


def _canon_base(text: str) -> str:
    return collapse_digits(norm(text))


def _build_value_table() -> tuple[dict[str, str], Any]:
    """Map every spoken/written form of the same number (NUMBER_VARIANTS) to one representative,
    in normalized space, so 'डेढ़ लाख' vs '1.5 लाख' or 'साढ़े पाँच बजे' vs '5:30' cost no CER.

    Forms that share a spelling (e.g. 2500 under both 'पच्चीस सौ' and 'ढाई हज़ार') are merged."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    keys: set[str] = set()
    for k, variants in NUMBER_VARIANTS.items():
        kb = _canon_base(k)
        keys.add(kb)
        for form in (k, *variants):
            # Raw numerals ("5:30", "1500") reach CER only after Whisper normalization, so use the
            # spoken forms of those; written-word forms are used as they are.
            raw = () if _ASCII_DIGIT.search(form) else (form,)
            for f in (*raw, normalize_whisper_to_devanagari(form, "compound"), normalize_whisper_to_devanagari(form, "digits")):
                fb = _canon_base(f)
                if fb:
                    ra, rb = find(kb), find(fb)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
    groups: dict[str, list[str]] = {}
    for f in parent:
        groups.setdefault(find(f), []).append(f)
    table: dict[str, str] = {}
    for members in groups.values():
        rep_form = min((m for m in members if m in keys), default=min(members))
        for m in members:
            if m != rep_form:
                table[m] = rep_form
    if not table:
        return table, None
    alts = "|".join(re.escape(f) for f in sorted(table, key=len, reverse=True))
    return table, re.compile(rf"(?<!\S)(?:{alts})(?!\S)")


_VALUE_TABLE, _VALUE_RE = _build_value_table()


@lru_cache(maxsize=16384)
def _canonical(text: str) -> str:
    """Text as compared by WER/CER: normalized, digit runs collapsed, equal number forms unified."""
    t = _canon_base(text)
    return _VALUE_RE.sub(lambda m: _VALUE_TABLE[m.group()], t) if _VALUE_RE is not None else t


_levenshtein = None


def wer_cer(ref_text: str, hyp_text: str) -> tuple[float, float]:
    """Compute Word Error Rate (WER) and Character Error Rate (CER) with collapsed digits & fractions.

    Plain Levenshtein edit distance over words / characters (identical to jiwer.wer / jiwer.cer
    here, ~10x faster)."""
    global _levenshtein
    if _levenshtein is None:
        from rapidfuzz.distance import Levenshtein
        _levenshtein = Levenshtein.distance

    ref_canon = _canonical(ref_text)
    hyp_canon = _canonical(hyp_text)
    if not ref_canon:
        return float("nan"), float("nan")
    ref_words = ref_canon.split()
    ref_chars = nosp(ref_canon)
    wer = _levenshtein(ref_words, hyp_canon.split()) / len(ref_words)
    cer = _levenshtein(ref_chars, nosp(hyp_canon) if hyp_canon else " ") / len(ref_chars)
    return float(wer), float(cer)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 5000, seed: int = 0) -> tuple[float, tuple[float, float]]:
    """Mean difference of paired arrays (a - b) with 95% bootstrap confidence interval."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return float(d.mean()), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def check_clip(text: str, keys: list[str], hyp: str, fuzzy: int = 75) -> dict:
    """Score an ASR transcript (hyp) against reference text and expected key spans.

    Evaluates both compound Hindi numeral forms (e.g. 25000 -> पच्चीस हज़ार) and
    digit-by-digit forms (e.g. 9876543210 -> नौ आठ सात...) to prevent false rejections.
    Uses cached precomputations for 15x faster evaluation.
    """
    cache = build_transcript_cache(hyp)

    # 1. Compound numeral evaluation (cardinal amounts, counts, years)
    hyp_compound = cache["trans_comp"]
    hits_n1, total1, hits1 = entity_score(keys or [], hyp, fuzzy=fuzzy or None, _cache=cache)
    wer1, cer1 = wer_cer(text, hyp_compound)

    # 2. Digit-by-digit evaluation (phone numbers, PINs, OTPs, codes)
    hyp_digits = cache["trans_dig"]
    wer2, cer2 = (wer1, cer1) if hyp_digits == hyp_compound else wer_cer(text, hyp_digits)

    # Select best match: prioritize complete key hits, then lower CER
    score1 = (hits_n1, -cer1 if not np.isnan(cer1) else -999.0)
    score2 = (hits_n1, -cer2 if not np.isnan(cer2) else -999.0)

    if score1 >= score2:
        best_hyp = hyp_compound
        wer, cer = wer1, cer1
    else:
        best_hyp = hyp_digits
        wer, cer = wer2, cer2

    return {
        "keys_total": total1,
        "keys_found": hits_n1,
        "all_keys": hits_n1 == total1,
        "hits": hits1,
        "missed": [g.split("|")[0] for g, ok in zip(keys or [], hits1) if not ok],
        "cer": cer,
        "wer": wer,
        "hyp": hyp,
        "hyp_normalized": best_hyp,
    }
