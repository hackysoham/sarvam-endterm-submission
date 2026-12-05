"""
Multi-template pools for organic Hindi sentence generation.
108 unique syntactic frames across 8 archetypes with varied conversational
tones, word orders, and speech acts.

Each archetype has 12 templates (disfluent has 8 per repair mode × 3 = 24).
Combined with entity randomization (230+ companies, 120 names, 50 cities,
10^7+ number permutations), this produces >10^15 unique surface sentences.
"""
from __future__ import annotations

# ─────────────────────────────────────────────────────────────
# 1. PNR / BOOKING / TRANSACTION  (Travel / Railway / IRCTC)
#    Keys: org, city, dest_city, name, pnr_num, amount, train_no, product
# ─────────────────────────────────────────────────────────────
PNR_BOOKING_TEMPLATES = [
    # 1 — Standard first-person complaint
    "मैंने {org} से {city} से {dest_city} के लिए {product} बुक किया था। "
    "हमारा पीएनआर नंबर {pnr_num} है और कुल किराया {amount} कटा है। "
    "कृपया पुष्टि करें कि {name} का टिकट कन्फर्म हुआ है या अभी प्रतीक्षा सूची में है।",

    # 2 — Urgent worried tone
    "भाई साहब, {name} की {city} से {dest_city} वाली ट्रेन का पीएनआर {pnr_num} चेक करके बताइए। "
    "{org} से बुकिंग की थी और {amount} कटे हैं खाते से। "
    "अभी तक कन्फर्मेशन नहीं आया है, कल ट्रेन निकलनी है।",

    # 3 — Third-person narrative
    "{name} ने {org} की वेबसाइट से {city} से {dest_city} का {product} बुक करवाया था। "
    "पीएनआर {pnr_num} बताया गया है और टिकट का किराया {amount} काटा गया। "
    "लेकिन अभी तक कोई मैसेज नहीं आया कि सीट कन्फर्म है या नहीं।",

    # 4 — Result-first (topicalized)
    "टिकट अभी तक कन्फर्म नहीं हुआ है {city} से {dest_city} वाला। "
    "{org} से बुकिंग की थी, पीएनआर {pnr_num} है। "
    "{name} के खाते से {amount} कट गए हैं लेकिन कोई अपडेट नहीं मिला।",

    # 5 — Polite self-introduction
    "नमस्ते, मैं {name} बोल रहा हूँ। {org} से {city} से {dest_city} की {product} के लिए "
    "पीएनआर {pnr_num} पर बुकिंग करवाई थी। {amount} का भुगतान हो चुका है, क्या मेरी सीट पक्की हो गई है?",

    # 6 — Frustrated follow-up
    "देखिए, तीसरी बार फोन कर रहा हूँ। {org} से {city} से {dest_city} का पीएनआर {pnr_num} है। "
    "{amount} कट चुके हैं {name} के खाते से, लेकिन न टिकट आया न कोई मैसेज। "
    "कब तक इंतज़ार करना पड़ेगा?",

    # 7 — Condition-then-action
    "अगर {org} से {city} से {dest_city} की बुकिंग कन्फर्म नहीं होती तो {name} को बस से जाना पड़ेगा। "
    "पीएनआर {pnr_num} है और {amount} पहले ही कट चुके हैं। "
    "कृपया आज शाम तक स्थिति बता दीजिए।",

    # 8 — Casual conversational
    "हाँ तो बात ये है कि {name} को {city} से {dest_city} जाना है। "
    "{org} से {product} बुक किया, पीएनआर नंबर {pnr_num} मिला और {amount} भी कट गए। "
    "अब पता नहीं चल रहा कि बर्थ मिलेगी या नहीं।",

    # 9 — Escalation / anger
    "{org} की सेवा से बहुत निराशा हुई है। {city} से {dest_city} का पीएनआर {pnr_num} है "
    "और {name} के खाते से {amount} काटे गए। "
    "न रिफंड मिल रहा है न टिकट, अब शिकायत दर्ज करवानी पड़ेगी।",

    # 10 — With train number emphasis
    "ट्रेन नंबर {train_no} में {city} से {dest_city} की यात्रा के लिए {org} से {product} कराया था। "
    "{name} का पीएनआर {pnr_num} है और भुगतान {amount} हो चुका है। "
    "बर्थ की स्थिति बताइए, यात्रा की तारीख नज़दीक आ रही है।",

    # 11 — Refund inquiry
    "मुझे जानकारी चाहिए {org} की बुकिंग के बारे में। {name} ने {city} से {dest_city} का {product} लिया था, "
    "पीएनआर {pnr_num} है। {amount} काटे जा चुके हैं, "
    "क्या रिफंड मिलेगा अगर अभी कैंसल करें?",

    # 12 — Timeline narrative
    "पिछले हफ्ते {name} ने {org} से {city} से {dest_city} की {product} बुक की थी। "
    "पीएनआर नंबर {pnr_num} आया था और {amount} तुरंत कट गए। "
    "लेकिन अभी तक कोई पुष्टि संदेश नहीं मिला है, कृपया स्थिति बताएं।",
]

# ─────────────────────────────────────────────────────────────
# 2. BANKING / OTP / TRANSFER  (Financial / UPI)
#    Keys: org, city, name, otp_num, account_num, amount, product
# ─────────────────────────────────────────────────────────────
BANKING_OTP_TEMPLATES = [
    # 1 — Standard transfer stuck
    "मैंने {org} {city} शाखा से {name} को {amount} भेजने का प्रयास किया था। "
    "मोबाइल पर ओटीपी {otp_num} आया, लेकिन खाता {account_num} पर लेनदेन अटक गया। "
    "कृपया यह राशि शीघ्र रीकंसाइल करके खाते में वापस जमा करें।",

    # 2 — Frustrated complaint
    "अरे भाई, {org} {city} ब्रांच से {name} को पैसे भेज रहा था। "
    "ओटीपी {otp_num} डाला, {amount} कटे खाता {account_num} से, लेकिन उधर पहुँचे ही नहीं। "
    "ये कैसी सेवा है, तुरंत ठीक करो।",

    # 3 — Third-person narrative
    "{name} ने {org} {city} शाखा में अपने खाता {account_num} से {amount} का ट्रांसफर किया था। "
    "ओटीपी {otp_num} सही डाला गया था लेकिन पैसे कटने के बावजूद प्राप्तकर्ता को राशि नहीं मिली। "
    "इसकी जाँच करवा दीजिए।",

    # 4 — Result-first
    "लेनदेन विफल हो गया है {org} {city} में। {name} ने खाता {account_num} से {amount} भेजे, "
    "ओटीपी {otp_num} भी सही डाला, फिर भी पैसे अटके हुए हैं। "
    "कब तक वापस आएँगे बताइए?",

    # 5 — Polite
    "नमस्कार, मैं {name} बोल रहा हूँ, मेरा खाता {org} {city} शाखा में है। "
    "मेरे खाता {account_num} से {amount} का भुगतान करते समय ओटीपी {otp_num} डालने के बाद "
    "स्क्रीन पर त्रुटि आ गई। कृपया स्थिति बताएं।",

    # 6 — Urgent
    "तुरंत मदद चाहिए। {org} {city} के खाता {account_num} से {name} को {amount} भेजे थे। "
    "ओटीपी {otp_num} भी वेरीफाई हो गया था मगर राशि न इधर है न उधर। "
    "ये बहुत ज़रूरी पैसे हैं, जल्दी कीजिए।",

    # 7 — Condition-result
    "अगर {org} {city} शाखा से {amount} का लेनदेन सफल नहीं होता तो {name} को बड़ी परेशानी होगी। "
    "खाता {account_num} से ओटीपी {otp_num} डालकर ट्रांसफर किया था लेकिन राशि लटकी हुई है। "
    "आज शाम तक ठीक कर दीजिए।",

    # 8 — Timeline narrative
    "कल दोपहर को {name} ने {org} {city} शाखा से {amount} ट्रांसफर किए थे। "
    "ओटीपी {otp_num} तुरंत आया और डाल भी दिया। खाता {account_num} से पैसे कटे "
    "लेकिन अभी तक सामने वाले के खाते में क्रेडिट नहीं हुआ।",

    # 9 — Escalation
    "{org} {city} की सेवा बेहद खराब है। {name} का खाता {account_num} से {amount} कटे, "
    "ओटीपी {otp_num} से वेरीफाई भी हुआ, फिर भी ट्रांसफर फेल दिखा रहा है। "
    "अब बैंकिंग लोकपाल में शिकायत करनी पड़ेगी।",

    # 10 — Casual conversational
    "हाँ तो सुनिए, {org} {city} वाले खाते से {name} को {amount} भेजने थे। "
    "ओटीपी {otp_num} आया, मैंने डाल दिया, खाता नंबर {account_num} से पैसे कट गए "
    "लेकिन ट्रांज़ैक्शन पेंडिंग बता रहा है।",

    # 11 — Formal written complaint
    "मैं {org} {city} शाखा के विरुद्ध शिकायत दर्ज करना चाहता हूँ। {name} के खाता {account_num} से "
    "{amount} की धनराशि स्थानांतरित करते समय ओटीपी {otp_num} प्रविष्ट करने के पश्चात प्रणाली में त्रुटि आई। "
    "कृपया संज्ञान लें।",

    # 12 — Verification / double-check
    "एक बार कन्फर्म कर लेना चाहता हूँ। {org} {city} से {name} को {amount} ट्रांसफर किए हैं। "
    "ओटीपी {otp_num} था और खाता {account_num} से कटे हैं। "
    "क्या सामने वाले को पैसे मिल गए?",
]

# ─────────────────────────────────────────────────────────────
# 3. E-COMMERCE / ORDER / PINCODE
#    Keys: org, city, name, pincode, amount, day, product
# ─────────────────────────────────────────────────────────────
ECOMMERCE_ORDER_TEMPLATES = [
    # 1 — Standard delayed delivery
    "हमने {org} से {city} में अपने पते पर {amount} का {product} ऑर्डर किया था। "
    "डिलीवरी का पिन कोड {pincode} है और ट्रैकिंग में इसे {day} तक पहुँचना दिखाया गया है। "
    "कृपया एजेंट {name} से कहकर पार्सल तुरंत भिजवा दें।",

    # 2 — Frustrated non-delivery
    "अरे भाई, {org} से {product} मँगवाया था {city} में, {amount} दिए। "
    "पिन कोड {pincode} सही दिया था फिर भी {day} निकल गया, सामान नहीं आया। "
    "{name} से बात करवाइए ज़रा, बहुत परेशानी हो रही है।",

    # 3 — Third-person narrative
    "{name} ने {org} से {city} के पिन कोड {pincode} पर {product} का ऑर्डर दिया था। "
    "कुल {amount} का भुगतान हो चुका है और डिलीवरी {day} तक होनी थी। "
    "लेकिन अभी तक पार्सल नहीं पहुँचा, कृपया जाँच करें।",

    # 4 — Result-first
    "ऑर्डर अभी तक नहीं आया {city} में। {org} से {product} लिया था {amount} का, "
    "पिन कोड {pincode} डाला था। {day} तक आने वाला था, "
    "{name} ने फॉलो अप किया पर कोई जवाब नहीं मिला।",

    # 5 — Polite inquiry
    "नमस्ते, मैं {name} बोल रहा हूँ {city} से। {org} पर {amount} का {product} ऑर्डर किया था, "
    "मेरा पिन कोड {pincode} है। {day} तक डिलीवरी बताई गई थी, "
    "क्या कोई अपडेट है कि कब तक मिलेगा?",

    # 6 — Conditional refund threat
    "अगर {org} का {product} {day} तक {city} में पिन कोड {pincode} पर नहीं पहुँचा "
    "तो {name} को पूरा {amount} रिफंड चाहिए। "
    "हर बार ट्रैकिंग में 'डिस्पैच' दिखता है लेकिन सामान आता नहीं।",

    # 7 — Casual tone
    "सुनो, {org} से {product} मँगवाया था {city} के लिए, {amount} का था। "
    "पिन कोड {pincode} सही है, {name} ने खुद चेक किया। "
    "{day} को आना चाहिए था मगर कुछ पता नहीं चल रहा।",

    # 8 — Return / defective product
    "{org} से जो {product} आया है {city} में वो खराब निकला। {amount} दिए थे "
    "और पिन कोड {pincode} पर {day} को मिला। "
    "{name} रिटर्न करना चाहता है, पिकअप कब भेजेंगे?",

    # 9 — Wrong item received
    "गलत सामान भेज दिया {org} ने। {city} में पिन कोड {pincode} पर {name} ने "
    "{product} मँगवाया था {amount} का। {day} को कुछ और ही आ गया, "
    "सही प्रोडक्ट कब मिलेगा?",

    # 10 — Tracking stuck
    "{org} के ऐप में {product} की ट्रैकिंग {day} से अपडेट नहीं हुई। "
    "{city} में पिन कोड {pincode} पर डिलीवरी होनी है "
    "और {name} के खाते से {amount} कट चुके हैं। स्टेटस बताइए।",

    # 11 — Repeated escalation
    "तीन बार शिकायत कर चुका हूँ {org} पर। {city} के पिन कोड {pincode} पर {product} की "
    "डिलीवरी {day} को होनी थी। {name} ने {amount} दिए और अभी तक सामान नहीं आया। "
    "अब सीधे रिफंड ही कर दीजिए।",

    # 12 — Misdelivered to neighbor
    "{org} का {product} {city} में गलत पते पर डिलीवर हो गया। पिन कोड {pincode} सही था "
    "लेकिन {name} के बजाय पड़ोसी को दे दिया। {amount} का सामान है "
    "और {day} को आया था, कृपया तुरंत हल निकालिए।",
]

# ─────────────────────────────────────────────────────────────
# 4. HEALTHCARE / APPOINTMENT / BILL
#    Keys: org, city, name, amount, date_str, time_str, product
# ─────────────────────────────────────────────────────────────
HEALTHCARE_APPOINTMENT_TEMPLATES = [
    # 1 — Standard appointment + bill inquiry
    "मैंने {org} {city} में डॉक्टर {name} के साथ {date_str} को {time_str} "
    "{product} का समय लिया है। अस्पताल का परामर्श शुल्क और बिल {amount} बताया गया है। "
    "क्या यह खर्च हमारी कैशलेस बीमा पॉलिसी में कवर हो जाएगा?",

    # 2 — Concerned family member
    "{name} की तबीयत ठीक नहीं है, {org} {city} में {date_str} को {time_str} "
    "डॉक्टर से मिलने का समय लिया है। {product} के लिए {amount} का अनुमानित खर्च बताया गया है। "
    "कृपया बताएं कि पेमेंट कैसे और कब करना होगा।",

    # 3 — Frustrated with billing
    "अरे भाई, {org} {city} में {name} का {product} हुआ था {date_str} को। "
    "बिल {amount} आया है जो बहुत ज़्यादा लग रहा है। {time_str} अपॉइंटमेंट थी, "
    "इतना खर्च कैसे हो गया, ज़रा समझाइए।",

    # 4 — Insurance coverage query
    "{org} {city} में {name} का {product} {date_str} को {time_str} शेड्यूल है। "
    "कुल लागत {amount} बताई गई है। मेरी बीमा कंपनी कह रही है कि यह कवर नहीं होगा, "
    "कृपया अस्पताल से बात करवाइए।",

    # 5 — Follow-up appointment
    "डॉक्टर {name} ने {org} {city} में अगली मुलाकात {date_str} को {time_str} रखी है। "
    "पिछली बार {product} का बिल {amount} आया था। "
    "क्या इस बार भी इतना ही लगेगा या कोई छूट मिलेगी?",

    # 6 — Result-first (high bill shock)
    "बिल बहुत ज़्यादा आया है {org} {city} का। {name} का {product} {date_str} को हुआ था, "
    "{time_str} अपॉइंटमेंट थी। {amount} माँग रहे हैं, "
    "क्या कोई किस्त या छूट की व्यवस्था हो सकती है?",

    # 7 — Polite appointment confirmation
    "नमस्ते, मैं {name} बोल रहा हूँ। {org} {city} में {date_str} को {time_str} "
    "मेरी {product} की अपॉइंटमेंट है। कुल शुल्क {amount} है, "
    "क्या मैं ऑनलाइन भुगतान कर सकता हूँ या काउंटर पर करना होगा?",

    # 8 — Emergency tone
    "{name} को तुरंत {org} {city} ले जाना है। {product} की ज़रूरत है, "
    "{date_str} से पहले नहीं रुक सकते। {time_str} का स्लॉट मिल जाए तो बहुत अच्छा रहेगा, "
    "{amount} तक का खर्च तैयार है।",

    # 9 — Reschedule request
    "{org} {city} में डॉक्टर {name} के पास {date_str} को {time_str} "
    "{product} की अपॉइंटमेंट थी। {amount} का अग्रिम भुगतान कर दिया है, "
    "क्या तारीख बदली जा सकती है?",

    # 10 — Cost comparison
    "दूसरे अस्पताल में {product} का खर्च कम बता रहे हैं लेकिन "
    "{org} {city} में डॉक्टर {name} से ही इलाज करवाना है। "
    "{date_str} को {time_str} अपॉइंटमेंट है और अनुमानित लागत {amount} है।",

    # 11 — Report collection
    "{name} की {product} रिपोर्ट {org} {city} से {date_str} को {time_str} के बाद मिलेगी। "
    "अभी तक का बिल {amount} है। "
    "क्या रिपोर्ट ऑनलाइन भी मिल सकती है या खुद आना पड़ेगा?",

    # 12 — Family discussion tone
    "देखो, {name} को {org} {city} में {product} के लिए {date_str} को {time_str} ले जाना है। "
    "डॉक्टर ने {amount} का अनुमान बताया है, "
    "तो पैसों का इंतज़ाम पहले से कर लेना चाहिए।",
]

# ─────────────────────────────────────────────────────────────
# 5. GOVT / PF / AADHAAR / PENSION
#    Keys: org, city, name, uan_num, amount, day, product
# ─────────────────────────────────────────────────────────────
GOVT_PF_AADHAAR_TEMPLATES = [
    # 1 — Standard application
    "{org} {city} कार्यालय में मैंने {name} के {product} का आवेदन जमा करवा दिया है। "
    "हमारा पहचान संख्या {uan_num} है और स्वीकृत राशि {amount} तय हुई है। "
    "अगर आगामी {day} तक राशि नहीं आई, तो शिकायत दर्ज करानी होगी।",

    # 2 — Frustrated
    "अरे भाई, {org} {city} में {name} का {product} कितने दिनों से लटका है। "
    "पहचान संख्या {uan_num} है, {amount} मंजूर हो चुके हैं फिर भी पैसे नहीं आए। "
    "{day} तक नहीं आए तो ऊपर शिकायत करूँगा।",

    # 3 — Third-person formal
    "{name} ने {org} {city} में {product} हेतु आवेदन प्रस्तुत किया है। "
    "उनकी पहचान संख्या {uan_num} है एवं स्वीकृत धनराशि {amount} है। "
    "{day} तक भुगतान न होने पर विभागीय स्तर पर शिकायत की जाएगी।",

    # 4 — Result-first
    "पैसे अभी तक नहीं आए {org} {city} से। {name} का {product} मंजूर हो चुका है, "
    "पहचान संख्या {uan_num} है। {amount} आने चाहिए थे {day} तक, "
    "लेकिन खाते में कुछ नहीं दिख रहा।",

    # 5 — Polite self-intro
    "नमस्कार, {name} बोल रहा हूँ {city} से। {org} में मेरा {product} का आवेदन लंबित है, "
    "पहचान संख्या {uan_num} है। {amount} की स्वीकृत राशि {day} तक मिलने की उम्मीद थी, "
    "कृपया अपडेट दीजिए।",

    # 6 — Agent / middleman reference
    "{org} {city} के एजेंट ने कहा था कि {name} का {product} {day} तक पूरा हो जाएगा। "
    "पहचान संख्या {uan_num} है और {amount} मंजूर हो चुके हैं। "
    "लेकिन अभी तक कोई अपडेट नहीं दिया, क्या करें?",

    # 7 — Status check
    "मुझे {org} {city} से {name} के {product} की स्थिति जाननी है। "
    "पहचान संख्या {uan_num} है, {amount} स्वीकृत हो चुके हैं। "
    "{day} की अंतिम तिथि बताई गई थी, क्या कोई प्रगति हुई?",

    # 8 — Escalation / corruption allegation
    "{org} {city} में काम बहुत धीमा चल रहा है। {name} का {product} कई हफ्तों से रुका है, "
    "पहचान संख्या {uan_num} है। {amount} पास हो चुके हैं मगर {day} गुज़र गया "
    "और पैसे नहीं आए।",

    # 9 — Helpline call
    "हेल्पलाइन पर कॉल कर रहा हूँ {org} {city} के बारे में। {name} की पहचान संख्या "
    "{uan_num} है, {product} के लिए {amount} मंजूर थे। "
    "{day} की डेडलाइन निकल गई, कब मिलेंगे पैसे?",

    # 10 — Document follow-up
    "{org} {city} कार्यालय में {name} ने सारे कागज़ात जमा कर दिए हैं {product} के लिए। "
    "पहचान संख्या {uan_num} और राशि {amount} स्वीकृत है। "
    "{day} तक प्रक्रिया पूरी होगी या और इंतज़ार करना पड़ेगा?",

    # 11 — Comparison with others
    "सब लोगों के {product} का पैसा आ गया लेकिन {org} {city} में {name} का अभी तक नहीं आया। "
    "पहचान संख्या {uan_num} सही है, {amount} भी मंजूर हैं। "
    "{day} तक आना चाहिए था, ये भेदभाव क्यों?",

    # 12 — Advice-seeking
    "कोई बताए कि {org} {city} में {name} का {product} कैसे जल्दी मिलेगा। "
    "पहचान संख्या {uan_num} है, {amount} तो पास हो चुके हैं। "
    "{day} का वादा था पर अभी तक कुछ नहीं हुआ।",
]

# ─────────────────────────────────────────────────────────────
# 6. TELECOM / BROADBAND / BILL
#    Keys: org, city, name, meter_num, amount, time_str, product
# ─────────────────────────────────────────────────────────────
TELECOM_BROADBAND_TEMPLATES = [
    # 1 — Standard outage + bill
    "हमारे {org} {city} कनेक्शन का मासिक बिल {amount} भर दिया गया है। "
    "उपभोक्ता आईडी {meter_num} पर {product} सेवा ठप है। "
    "कल {time_str} तक समाधान न मिलने पर हम कनेक्शन रद्द करवाएंगे।",

    # 2 — Frustrated long outage
    "अरे {org} {city} वालों, तीन दिन से {product} बंद पड़ा है। "
    "उपभोक्ता आईडी {meter_num} चेक करो, बिल {amount} हर महीने समय पर भरता हूँ। "
    "{time_str} तक ठीक करो वरना नियामक प्राधिकरण में शिकायत करूँगा।",

    # 3 — Third-person
    "{name} का {org} {city} कनेक्शन पिछले कई दिनों से काम नहीं कर रहा। "
    "उपभोक्ता आईडी {meter_num} है और मासिक शुल्क {amount} नियमित रूप से भरा जा रहा है। "
    "{time_str} तक कोई तकनीशियन नहीं भेजा गया।",

    # 4 — Speed complaint
    "{org} {city} की {product} की गति बहुत कम आ रही है। "
    "उपभोक्ता आईडी {meter_num} पर चेक करवाइए, बिल {amount} पूरा भरा है। "
    "{time_str} के बाद से और खराब हो गई है, {name} काम नहीं कर पा रहा।",

    # 5 — Polite
    "नमस्ते, मेरा {org} {city} का कनेक्शन ठीक से नहीं चल रहा। "
    "मेरी उपभोक्ता आईडी {meter_num} है, {product} सेवा रुक-रुक कर आ रही है। "
    "{amount} का बिल तो भर दिया है, {time_str} तक देख लीजिए।",

    # 6 — Bill dispute
    "{org} {city} ने गलत बिल भेजा है। उपभोक्ता आईडी {meter_num} पर {amount} आया है "
    "जबकि हमारा प्लान इतना महँगा नहीं है। {product} भी ठीक से काम नहीं कर रहा, "
    "{name} बहुत परेशान है।",

    # 7 — New connection issues
    "हफ्ते भर पहले {org} {city} में {product} का नया कनेक्शन लिया था। "
    "उपभोक्ता आईडी {meter_num} मिली और {amount} जमा करवाए। "
    "लेकिन {time_str} के बाद से कनेक्शन ठीक से चल ही नहीं रहा।",

    # 8 — Cancellation threat
    "बस, अब बहुत हो गया {org} {city} से। उपभोक्ता आईडी {meter_num} पर {product} इतना "
    "खराब चलता है और बिल {amount} माँगते हैं। {time_str} तक ठीक नहीं हुआ तो "
    "{name} का कनेक्शन काट दो, दूसरा ले लेंगे।",

    # 9 — Technician reference
    "{org} {city} का तकनीशियन {name} आया था लेकिन {product} अभी भी ठीक नहीं हुआ। "
    "उपभोक्ता आईडी {meter_num} है, बिल {amount} भरा हुआ है। "
    "{time_str} तक दोबारा भेजिए, इस बार अनुभवी कारीगर भेजें।",

    # 10 — Competitor comparison
    "दूसरी कंपनी में इतने {amount} में बेहतर {product} मिल रहा है। "
    "{org} {city} वालों की सेवा बहुत खराब है, उपभोक्ता आईडी {meter_num} चेक कर लो। "
    "{time_str} तक ठीक करो वरना {name} पोर्ट करवा लेगा।",

    # 11 — Equipment issue
    "{org} {city} का राउटर खराब हो गया है। उपभोक्ता आईडी {meter_num} है, "
    "{product} {time_str} से बंद है। बिल {amount} भर रखा है, "
    "नया उपकरण कब मिलेगा {name} को?",

    # 12 — Multiple simultaneous issues
    "{org} {city} में दो समस्याएँ हैं। पहली, {product} {time_str} से ठप है। "
    "दूसरी, बिल {amount} गलत आया है। उपभोक्ता आईडी {meter_num} पर "
    "{name} के नाम से कनेक्शन है, कृपया जाँच करें।",
]

# ─────────────────────────────────────────────────────────────
# 7. LEGAL / PROPERTY / TAX
#    Keys: org, city, name, case_num, amount, date_str, product
# ─────────────────────────────────────────────────────────────
LEGAL_PROPERTY_TEMPLATES = [
    # 1 — Standard court case
    "{org} {city} में {name} के मामले में हमने {amount} का {product} शुल्क जमा करवा दिया है। "
    "वाद संख्या {case_num} है और अगली सुनवाई आगामी {date_str} को तय हुई है। "
    "अनुपस्थिति में न्यायालय द्वारा एकपक्षीय आदेश पारित होगा।",

    # 2 — Worried client
    "वकील साहब, {org} {city} में हमारा {product} मामला कहाँ तक पहुँचा? "
    "वाद संख्या {case_num} है, {amount} तो जमा कर दिए हैं। "
    "{name} को {date_str} को कोर्ट जाना होगा क्या?",

    # 3 — Third-person formal
    "{name} का {product} सम्बन्धी प्रकरण {org} {city} में विचाराधीन है। "
    "वाद संख्या {case_num} दर्ज है एवं {amount} का शुल्क भुगतान किया जा चुका है। "
    "अगली तिथि {date_str} नियत की गई है।",

    # 4 — Result-first (next hearing)
    "अगली सुनवाई {date_str} को है {org} {city} में। "
    "{name} के {product} का वाद संख्या {case_num} चल रहा है। "
    "{amount} का भुगतान हो चुका है, तैयारी करके आना ज़रूरी है।",

    # 5 — Urgent preparation
    "बहुत ज़रूरी है, {org} {city} में {name} का {product} वाला मामला {date_str} को आ रहा है। "
    "वाद संख्या {case_num} है, {amount} फीस है। "
    "समय पर सारे कागज़ात तैयार रखने होंगे।",

    # 6 — Tax overdue / penalty warning
    "{org} {city} में {name} के नाम पर {product} का {amount} बकाया है। "
    "वाद संख्या {case_num} दर्ज हो चुकी है। "
    "{date_str} से पहले भुगतान न करने पर ज़ुर्माना लगेगा।",

    # 7 — Date confirmation inquiry
    "मुझे {org} {city} से जानकारी चाहिए। {name} का {product} मामला वाद संख्या {case_num} पर दर्ज है। "
    "{amount} जमा हो चुके हैं, "
    "{date_str} वाली तारीख पक्की है या बदलने की संभावना है?",

    # 8 — Property dispute
    "{org} {city} में {name} का {product} ज़मीन विवाद से जुड़ा है। "
    "वाद संख्या {case_num} है और {amount} कोर्ट फीस भरी है। "
    "{date_str} को दोनों पक्षों को बुलाया गया है।",

    # 9 — Lawyer consultation
    "हमारे वकील के अनुसार {org} {city} में {name} के {product} का वाद संख्या {case_num} "
    "अगली बार {date_str} को लगेगा। {amount} की अतिरिक्त फीस भी "
    "जमा करनी पड़ सकती है, पैसे तैयार रखिए।",

    # 10 — Appeal
    "{org} {city} के फैसले के खिलाफ {name} अपील दायर करना चाहता है। "
    "{product} का वाद संख्या {case_num} था, {amount} पहले ही खर्च हो चुके हैं। "
    "{date_str} तक अपील की याचिका दाखिल करनी होगी।",

    # 11 — Settlement offer
    "{org} {city} में {name} का {product} मामला वाद संख्या {case_num} पर समझौते की दिशा में बढ़ रहा है। "
    "{amount} का प्रस्ताव रखा गया है। "
    "{date_str} को अंतिम निर्णय होगा।",

    # 12 — Document submission follow-up
    "{name} ने {org} {city} में {product} के लिए सारे दस्तावेज़ जमा कर दिए हैं। "
    "वाद संख्या {case_num} है, {amount} का शुल्क भी भर दिया। "
    "{date_str} को सुनवाई होगी, सभी को तैयार रहना होगा।",
]

# ─────────────────────────────────────────────────────────────
# 8. DISFLUENT / SELF-REPAIR / DELAYS
#    Three sub-pools, one per repair mode.
# ─────────────────────────────────────────────────────────────

# 8a. Amount self-repair
#     Keys: org, city, name, product, filler_0, filler_1, repair_cue,
#           trap_amount, final_amount
DISFLUENT_AMOUNT_TEMPLATES = [
    # 1 — Standard repair
    "{filler_0}, हमने {org} {city} में {product} के लिए आवेदन किया था। "
    "शुरू में फीस {trap_amount} बताई थी, {repair_cue}, कुल फीस {final_amount} थी। "
    "{name} से कन्फर्म करवा लीजिए कि अंतिम भुगतान कितना करना है।",

    # 2 — Questioning the difference
    "देखिए {filler_0}, {org} {city} में {name} ने {product} का बिल माँगा। "
    "पहले {trap_amount} बोला, {repair_cue}, असल में {final_amount} है। "
    "ये अंतर क्यों आया, समझाइए ज़रा।",

    # 3 — Confused tone
    "{filler_0}, {org} {city} वाले {product} का दाम {trap_amount} बता रहे थे। "
    "{filler_1}, {repair_cue}, सही दाम {final_amount} निकला। "
    "{name} काफी परेशान है, क्या कोई लिखित अनुमान दे सकते हैं?",

    # 4 — Narrative self-correction
    "मैंने {org} {city} से {product} लेने की सोची थी, {filler_0}। "
    "कीमत {trap_amount} बताई, {repair_cue}, बाद में {final_amount} माँगने लगे। "
    "{name} ने कहा ये तो सही नहीं है।",

    # 5 — Inquiry to third party
    "{filler_0}, {name} ने {org} {city} में {product} के लिए पूछा। "
    "बोले {trap_amount} लगेगा, {filler_1} {repair_cue}, {final_amount} बताया अब। "
    "सही राशि कौन सी है, कोई बताए तो?",

    # 6 — Informal storytelling
    "अरे {filler_0}, {org} {city} की बात बताता हूँ। "
    "{product} का खर्च {trap_amount} बताया था {name} ने। "
    "{repair_cue}, दरअसल {final_amount} पड़ रहा है, ये तो बहुत फर्क हो गया।",

    # 7 — Counter-based correction
    "{org} {city} में {product} के लिए गए थे, {filler_0}। "
    "काउंटर पर {trap_amount} का बिल बना, {repair_cue}, {final_amount} देना पड़ा। "
    "{name} बोला ये ज़्यादा है, कुछ करो।",

    # 8 — Comparative frustration
    "हाँ {filler_0}, {name} {org} {city} गया था {product} के लिए। "
    "{trap_amount} का कोटेशन मिला था, {repair_cue}, {filler_1} {final_amount} हो गया। "
    "इतना बढ़ कैसे गया भई, कोई तो बताए।",
]

# 8b. Date/time self-repair
#     Keys: org, city, name, product, filler_0, filler_1, repair_cue,
#           trap_time, final_time
DISFLUENT_TIME_TEMPLATES = [
    # 1 — Standard time correction
    "{filler_0}, {org} {city} ने {product} के लिए {trap_time} बुलाया था। "
    "{repair_cue}, {final_time} का समय पक्का किया गया। "
    "{name} को सही समय पर पहुँचना ज़रूरी है।",

    # 2 — Questioning the change
    "देखिए {filler_0}, {name} को {org} {city} में {product} के लिए जाना है। "
    "पहले {trap_time} बोला, {repair_cue}, {filler_1} {final_time} तय हुआ। "
    "भ्रम मत फैलाइए, सही समय बताइए।",

    # 3 — Quick update to someone
    "{filler_0}, {org} {city} में {product} का टाइम बदल गया। "
    "{trap_time} था, {repair_cue}, अब {final_time} कर दिया। "
    "{name} को जल्दी बताना पड़ेगा वरना देर हो जाएगी।",

    # 4 — Confusion expressed
    "अरे {filler_0}, {org} {city} वाले {product} के लिए {trap_time} बोल रहे थे। "
    "{repair_cue}, {final_time} है सही समय। "
    "{name} पूरा कन्फ्यूज़ हो गया इन लोगों की वजह से।",

    # 5 — Complaint about time change
    "{name} ने {org} {city} से {product} के लिए {trap_time} का टाइम लिया था, {filler_0}। "
    "{repair_cue}, {filler_1} {final_time} बताया अब। "
    "दो-दो बार बदलते हैं ये लोग, ये कोई तरीका है?",

    # 6 — Passing information
    "हाँ {filler_0}, {org} {city} में {product} का समय {trap_time} बताया गया। "
    "{repair_cue}, असल समय {final_time} है। "
    "{name} को फोन करके तुरंत बता दो।",

    # 7 — Self-talk planning
    "{filler_0}, {org} {city} जाना है {product} के लिए। "
    "{name} ने {trap_time} नोट किया था, {repair_cue}, {final_time} है सही वाला। "
    "जल्दी निकलना पड़ेगा नहीं तो लेट हो जाएँगे।",

    # 8 — Casual re-telling
    "पहले {org} {city} ने {trap_time} कहा {product} के लिए, {filler_0}। "
    "{repair_cue}, {filler_1} {final_time} कर दिया बाद में। "
    "{name} को भी बताना है, वरना भटकता रहेगा।",
]

# 8c. Code / OTP self-repair
#     Keys: org, city, name, product, filler_0, filler_1, repair_cue,
#           trap_code, final_code
DISFLUENT_CODE_TEMPLATES = [
    # 1 — Standard code correction
    "{filler_0}, {org} {city} से {product} के लिए कोड {trap_code} भेजा गया। "
    "{repair_cue}, सही कोड {final_code} है। "
    "{name} को ये वाला कोड इस्तेमाल करने बोलिए।",

    # 2 — Warning about wrong code
    "अरे {filler_0}, {name} को {org} {city} से {product} का कोड {trap_code} मिला। "
    "{repair_cue}, {filler_1} {final_code} है सही कोड। "
    "गलत वाला मत डालना, खाता ब्लॉक हो जाएगा।",

    # 3 — After wrong attempt
    "{filler_0}, {org} {city} में {product} के लिए पहले कोड {trap_code} बताया। "
    "{repair_cue}, दरअसल कोड {final_code} है। "
    "{name} ने गलत वाला डाल दिया था, अब दोबारा करना होगा।",

    # 4 — Re-sent code
    "देखिए {filler_0}, {org} {city} से {product} का वेरीफिकेशन कोड {trap_code} आया था। "
    "{repair_cue}, {final_code} भेजा दोबारा। "
    "{name} से कहो ये वाला नया कोड डाले।",

    # 5 — Failed first attempt
    "{name} ने {org} {city} में {product} के लिए कोड {trap_code} डाला, {filler_0}। "
    "काम नहीं हुआ, {repair_cue}, {filler_1} {final_code} है सही। "
    "दोबारा कोशिश करो इससे।",

    # 6 — Old code expired
    "हाँ {filler_0}, {org} {city} वाले {product} का कोड {trap_code} था जो ग़लत निकला। "
    "{repair_cue}, {final_code} है नया कोड। "
    "{name} जल्दी कर लो, ये भी समय-सीमित है।",

    # 7 — Two codes received
    "{filler_0}, {org} {city} ने {product} के लिए दो कोड भेजे। "
    "पहला {trap_code} था, {repair_cue}, {filler_1} {final_code} सही वाला है। "
    "{name} को बता दो कि दूसरा वाला डालना है।",

    # 8 — Confused between codes
    "बड़ी उलझन है {filler_0}, {org} {city} से {product} का कोड {trap_code} मिला। "
    "{repair_cue}, अब {final_code} नया आया। {name} को समझ नहीं आ रहा "
    "कि कौन सा डालें, कृपया सही वाला बता दीजिए।",
]

# ─────────────────────────────────────────────────────────────
# Master routing dict for template selection
# ─────────────────────────────────────────────────────────────
TEMPLATE_POOLS = {
    "PNR_BOOKING_TRANSACTION": PNR_BOOKING_TEMPLATES,
    "BANKING_OTP_TRANSFER": BANKING_OTP_TEMPLATES,
    "ECOMMERCE_ORDER_PINCODE": ECOMMERCE_ORDER_TEMPLATES,
    "HEALTHCARE_APPOINTMENT_BILL": HEALTHCARE_APPOINTMENT_TEMPLATES,
    "GOVT_PF_AADHAAR_PENSION": GOVT_PF_AADHAAR_TEMPLATES,
    "TELECOM_BROADBAND_BILL": TELECOM_BROADBAND_TEMPLATES,
    "LEGAL_PROPERTY_TAX": LEGAL_PROPERTY_TEMPLATES,
}

DISFLUENT_POOLS = {
    "amount": DISFLUENT_AMOUNT_TEMPLATES,
    "date_time": DISFLUENT_TIME_TEMPLATES,
    "code": DISFLUENT_CODE_TEMPLATES,
}

# ─────────────────────────────────────────────────────────────
# 9. LONG DURATION / MULTI-CLAUSE TEMPLATES (30-50s Audio Yield)
#    Word count calibration: 65 to 110 words
#    Rich subordinate clauses, temporal sequences, discourse connectors
# ─────────────────────────────────────────────────────────────

# 9a. PNR / Booking Long Templates
LONG_PNR_BOOKING_TEMPLATES = [
    # 1 — Standard booking confirmation & waiting list concern
    "मैंने {org} के माध्यम से {city} से {dest_city} की यात्रा हेतु {product} आरक्षित करवाया था, जिसके लिए हमारे खाते से {amount} की राशि काटी गई थी, परंतु जब मैंने पोर्टल पर पीएनआर संख्या {pnr_num} की स्थिति जांची, तो वहां कोई पुष्ट विवरण प्रदर्शित नहीं हुआ। चूंकि {name} को आगामी {day} को ट्रेन नंबर {train_no} से समय पर पहुंचना अनिवार्य है, इसलिए यदि समय रहते हमारा आरक्षण सत्यापित नहीं हुआ, तो हमें भारी कठिनाई का सामना करना पड़ेगा। अतः आपसे विनम्र अनुरोध है कि इस आरक्षण की अद्यतन स्थिति शीघ्र स्पष्ट करें ताकि हम अपनी यात्रा निश्चित कर सकें।",

    # 2 — Tatkal booking status with departure timing
    "{name} ने {city} से {dest_city} जाने के लिए {org} पर तत्काल {product} बुक करने का प्रयास किया था, जहां भुगतान प्रक्रिया पूरी होते ही खाते से {amount} काट लिए गए, यद्यपि प्रणाली द्वारा पीएनआर {pnr_num} जारी तो किया गया किंतु आरक्षण स्थिति अब भी अनिश्चित दर्शाई जा रही है। चूंकि ट्रेन नंबर {train_no} का प्रस्थान {time_str} निर्धारित है और परिवार के अन्य सदस्यों की टिकटें पहले ही पक्की हो चुकी हैं, इसलिए यदि इस टिकट का समाधान तत्काल नहीं निकाला गया, तो पूरी योजना व्यर्थ हो जाएगी। कृपया संबंधित चार्ट तैयार होने से पूर्व इस विषय पर त्वरित संज्ञान लें।",

    # 3 — Portal glitch & confirmation message missing
    "जब हमने {org} के आधिकारिक पोर्टल से {city} से {dest_city} के सफर हेतु {product} का पंजीकरण कराया, तब पीएनआर {pnr_num} प्राप्त हुआ था और निर्धारित किराया {amount} भी ऑनलाइन माध्यम से जमा हो गया था। इसके बावजूद हमें अब तक आरक्षण की अंतिम पुष्टि का कोई आधिकारिक संदेश प्राप्त नहीं हुआ है, जिससे {name} की आगामी {day} की यात्रा पर संशय उत्पन्न हो गया है। अगर ट्रेन संख्या {train_no} में बर्थ सुनिश्चित नहीं हो पाती है, तो हमें वैकल्पिक व्यवस्था करनी होगी, इसलिए विभाग द्वारा यथाशीघ्र स्थिति स्पष्ट की जानी चाहिए।",

    # 4 — Waiting list complaint & refund threat
    "हमारी शिकायत {org} द्वारा संचालित {product} सेवा के संबंध में है, जिसमें {city} से {dest_city} के सफर के लिए पीएनआर {pnr_num} दर्ज करते हुए {amount} की धनराशि चुकाई गई थी। हालांकि बैंक खाते से पूरी राशि कट चुकी है, फिर भी आरक्षण प्रणाली में स्थिति प्रतीक्षारत दिखाई दे रही है, जिसके कारण {name} को ट्रेन नंबर {train_no} में अपनी यात्रा को लेकर गंभीर चिंता बनी हुई है। यदि अगले कुछ घंटों में हमारी सीट कन्फर्म नहीं की जाती है, तो हमें यात्रा निरस्त कर संपूर्ण रिफंड का दावा करना पड़ेगा।",

    # 5 — Polite self-inquiry before charting
    "नमस्ते, मैं {name} बोल रहा हूँ, और मैंने {city} से {dest_city} की यात्रा के लिए {org} के जरिए {product} बुक कराया था जिसमें ट्रेन नंबर {train_no} शामिल है। यद्यपि मेरे खाते से {amount} की कटौती सफलतापूर्वक हो चुकी है और पीएनआर नंबर {pnr_num} भी आवंटित हो चुका है, तथापि पोर्टल पर वर्तमान स्थिति स्पष्ट नहीं की जा रही है। चूंकि यह यात्रा अत्यंत आवश्यक कार्य हेतु की जा रही है, इसलिए मैं यह सुनिश्चित करना चाहता हूँ कि चार्टिंग के समय किसी प्रकार का व्यवधान न आए और समय रहते समाधान उपलब्ध कराया जाए।",

    # 6 — Rescheduled train timing inquiry
    "कृपया ध्यान दें कि {name} द्वारा {org} के काउंटर से {city} से {dest_city} के मार्ग पर {product} का आरक्षण कराया गया था, जिसके अंतर्गत पीएनआर {pnr_num} पर कुल {amount} का भुगतान किया गया। परंतु ट्रेन नंबर {train_no} के प्रस्थान समय में परिवर्तन की सूचना मिलने के पश्चात जब हमने टिकट की स्थिति दोबारा देखी, तो वहां विवरण अनुपलब्ध बताया जा रहा था। ऐसी परिस्थिति में यदि समय पर सहायता नहीं मिलती है, तो हमें भारी मानसिक और आर्थिक क्षति उठानी पड़ेगी, अतः इस मामले की तत्काल जांच आवश्यक है।",

    # 7 — Technical cancellation & refund dispute
    "यदि {org} की प्रणाली में तकनीकी खराबी के चलते {city} से {dest_city} के बीच चलने वाली ट्रेन नंबर {train_no} का पीएनआर {pnr_num} निरस्त हुआ है, तो {name} के खाते से काटे गए {amount} तुरंत वापस लौटाए जाने चाहिए। हमने {product} के लिए समय रहते पूरा भुगतान किया था, इसके बावजूद न तो हमें सीट आवंटित की गई और न ही किसी वैकल्पिक सुविधा का प्रस्ताव दिया गया। हम चाहते हैं कि आगामी {day} से पहले या तो हमारा टिकट बहाल किया जाए अथवा संपूर्ण धनराशि की वापसी सुनिश्चित की जाए।",

    # 8 — Chart preparation timeline urgency
    "पिछले सप्ताह {name} ने {org} के माध्यम से {city} से {dest_city} के बीच {product} का आरक्षण सुनिश्चित करने हेतु पीएनआर {pnr_num} के तहत आवेदन किया था और नियमानुसार {amount} की अग्रिम राशि का भुगतान भी कर दिया था। विडंबना यह है कि ट्रेन संख्या {train_no} के निर्धारित समय के इतने समीप आने पर भी आरक्षण सूची में नाम शामिल नहीं किया गया है। चूंकि हमें समय पर गंतव्य पर पहुंचना अनिवार्य है, इसलिए प्रशासन से आग्रह है कि तत्काल हस्तक्षेप कर इस आरक्षण को अंतिम रूप प्रदान करें।",
]

# 9b. Banking / OTP Long Templates
LONG_BANKING_OTP_TEMPLATES = [
    # 1 — Online transfer stuck after OTP
    "मैंने {org} {city} शाखा में संचालित अपने खाता {account_num} से {name} के पक्ष में {amount} की राशि स्थानांतरित करने हेतु ऑनलाइन बैंकिंग प्रणाली का उपयोग किया था, जिसके प्रमाणीकरण के लिए मोबाइल पर ओटीपी {otp_num} भी सफलतापूर्वक प्रविष्ट कर दिया गया था। परंतु सर्वर में तकनीकी व्यवधान आने के कारण लेनदेन विफल प्रदर्शित हुआ, जबकि खाते से धनराशि तत्काल काट ली गई। चूंकि यह भुगतान अत्यंत आवश्यक था और प्राप्तकर्ता को अब तक कोई राशि नहीं मिली है, इसलिए इस कटे हुए धन का त्वरित समाधान किया जाना अनिवार्य है।",

    # 2 — UPI / Mobile screen freeze complaint
    "अरे भाई, {org} {city} शाखा से जुड़ी सेवाओं में निरंतर समस्याएं आ रही हैं, क्योंकि जब {name} ने अपने बचत खाता {account_num} से {amount} का तत्काल भुगतान करने का प्रयास किया, तो पोर्टल पर ओटीपी {otp_num} दर्ज करने के बाद स्क्रीन अचानक बंद हो गई। इसके परिणामस्वरूप हमारे खाते से पैसा कट चुका है लेकिन सामने वाले व्यापारी के पास कोई रसीद नहीं पहुंची है। यदि आगामी {day} तक यह पूरी धनराशि हमारे मूल खाते में वापस नहीं भेजी गई, तो हमें बैंक के उच्चाधिकारियों के समक्ष औपचारिक शिकायत दर्ज करानी पड़ेगी।",

    # 3 — Polite inquiry about deduction after rejection
    "नमस्कार, मैं {name} बात कर रहा हूँ और मेरा बचत खाता {account_num} {org} {city} शाखा में पंजीकृत है, जहां से मैंने {product} के अंतर्गत {amount} का इलेक्ट्रॉनिक हस्तांतरण आरंभ किया था। यद्यपि मेरे पंजीकृत मोबाइल पर सुरक्षा कोड ओटीपी {otp_num} प्राप्त हुआ और मैंने उसे निर्धारित समय सीमा में दर्ज भी कर दिया, तथापि लेन-देन अस्वीकृत दर्शाया गया और शेष राशि कम हो गई। चूंकि यह भुगतान समय पर पहुंचना अति आवश्यक था, इसलिए कृपया जांच कर बताएं कि यह राशि कब तक स्वतः वापस जमा की जाएगी।",

    # 4 — RTGS delayed for four business days
    "{name} ने {org} {city} शाखा में अपने चालू खाता {account_num} से व्यापारिक देनदारी चुकाने हेतु {amount} का आरटीजीएस माध्यम से भुगतान किया था, जिसमें सुरक्षा सत्यापन के तौर पर ओटीपी {otp_num} दर्ज किया गया। विडंबना यह है कि चार कार्यदिवस बीत जाने के उपरांत भी लाभार्थी के खाते में धनराशि जमा नहीं हुई, जबकि हमारे विवरण में लेनदेन सफल दिखाई दे रहा है। यदि बैंक प्रशासन द्वारा इस तकनीकी विसंगति का तत्काल निवारण नहीं किया गया, तो हमें वित्तीय नुकसान की भरपाई हेतु उपभोक्ता मंच की शरण लेनी होगी।",

    # 5 — Unauthorized withdrawal & security breach investigation
    "हमारा विनम्र निवेदन है कि {org} {city} शाखा में खोले गए खाता {account_num} से हाल ही में किए गए {amount} के अनधिकृत आहरण की निष्पक्ष जांच कराई जाए। हालांकि उपयोगकर्ता {name} के फोन पर सत्यापन हेतु ओटीपी {otp_num} प्राप्त हुआ था, परंतु किसी भी प्रकार की स्वीकृति दिए बिना ही खाते से रकम निकाल ली गई। चूंकि यह मामला गंभीर वित्तीय सुरक्षा में चूक से संबंधित है, इसलिए तत्काल प्रभाव से संबंधित खाते पर लेन-देन रोकते हुए पूरी राशि का त्वरित रिफंड सुनिश्चित किया जाए।",

    # 6 — Network error during service activation payment
    "जब {name} द्वारा {org} {city} के डिजिटल पोर्टल पर {product} सेवा हेतु खाता {account_num} से {amount} का भुगतान किया जा रहा था, तब सत्यापन कोड ओटीपी {otp_num} प्रविष्ट करने के तुरंत बाद नेटवर्क त्रुटि का संदेश आया। इसके चलते न तो सेवा सक्रिय हो पाई और न ही बैंक खाते में काटी गई धनराशि वापस दिखाई दी। यदि बैंक की तकनीकी टीम द्वारा अगले चौबीस घंटों में इस अटके हुए लेनदेन का समाधान नहीं निकाला गया, तो हमें विवश होकर विनियामक लोकपाल से संपर्क करना पड़ेगा।",

    # 7 — Repeated timeout before upcoming due date
    "{org} {city} के खाता संख्या {account_num} से जुड़ी हमारी इस समस्या का संज्ञान लीजिए, जिसमें {name} को {amount} के भुगतान के दौरान बार-बार विफल लेनदेन का सामना करना पड़ा। हालांकि सुरक्षा ओटीपी {otp_num} सही तरीके से दर्ज किया गया था, फिर भी सर्वर टाइमआउट होने के कारण प्रक्रिया अधूरी रह गई और खाते से शेष राशि घट गई। चूंकि आगामी {day} को अन्य महत्वपूर्ण भुगतानों की देय तिथि है, इसलिए हम आग्रह करते हैं कि इस राशि को तत्काल हमारे खाते में पुनः अंतरित किया जाए।",

    # 8 — Emergency medical transfer stuck
    "पिछले कार्यदिवस को {name} ने {org} {city} में अपने खाता {account_num} से परिवार के चिकित्सा व्यय हेतु {amount} की आपातकालीन राशि हस्तांतरित करने का प्रयास किया था, जिसमें बैंक द्वारा भेजा गया ओटीपी {otp_num} भी प्रविष्ट किया गया। अफसोस की बात यह है कि तकनीकी खराबी के चलते भुगतान प्रक्रिया बीच में ही लटक गई और आज तक न तो प्राप्तकर्ता को राशि मिली और न ही हमें कोई स्पष्टीकरण प्राप्त हुआ। अतः अनुरोध है कि इस लेन-देन को तुरंत पूरा करें अथवा राशि वापस लौटाएं।",
]

# 9c. E-commerce / Pincode Long Templates
LONG_ECOMMERCE_ORDER_TEMPLATES = [
    # 1 — Courier delay despite full payment
    "हमने {org} के माध्यम से {city} स्थित अपने आवासीय पते पर {amount} मूल्य का {product} ऑनलाइन ऑर्डर किया था, जिसकी डिलीवरी हमारे स्थानीय पिन कोड {pincode} पर आगामी {day} तक सुनिश्चित की गई थी। परंतु जब हमने आज कूरियर ट्रैकिंग प्रणाली में पार्सल की स्थिति जांची, तो वहां बिना किसी स्पष्ट कारण के डिलीवरी स्थगित दर्शाई जा रही थी। चूंकि {name} को इस सामग्री की तत्काल आवश्यकता है और इसका पूरा भुगतान पहले ही ऑनलाइन माध्यम से किया जा चुका है, इसलिए कृपया संबंधित डिलीवरी केंद्र को निर्देश देकर आज ही पार्सल भिजवाने की व्यवस्था करें।",

    # 2 — Stuck in transit & cancellation threat
    "अरे भाई, {org} की डिलीवरी सेवा दिन-प्रतिदिन खराब होती जा रही है, क्योंकि {city} के पिन कोड {pincode} पर {name} द्वारा मंगाया गया {product} जिसका कुल मूल्य {amount} था, पिछले कई दिनों से पारगमन में अटका हुआ है। यद्यपि आवेदन करते समय {day} तक निश्चित सुपुर्दगी का वादा किया गया था, तथापि अब तक न तो कोई कूरियर कर्मी पहुंचा और न ही ट्रैकिंग स्थिति में कोई अद्यतन दिखाई दे रहा है। यदि आज शाम तक पार्सल नहीं पहुंचता है, तो हम इस ऑर्डर को रद्द कर पूर्ण रिफंड की मांग करेंगे।",

    # 3 — Damaged/wrong item delivered on prepaid order
    "{name} ने {org} के अधिकृत एप्लिकेशन से {city} में पिन कोड {pincode} के लिए {amount} का {product} आर्डर किया था, जिसका विवरण प्रणाली में {day} को डिलीवर होना तय किया गया था। विडंबना यह है कि जब पार्सल प्राप्त हुआ, तो उसमें मूल सामग्री के स्थान पर कोई अन्य ही क्षतिग्रस्त उत्पाद निकला, जिसके कारण हमें भारी असुविधा का सामना करना पड़ा। चूंकि हमने पूरी राशि का अग्रिम भुगतान किया था, इसलिए हम आग्रह करते हैं कि तत्काल इस उत्पाद का पिकअप कराकर सही सामग्री की पुनः डिलीवरी सुनिश्चित की जाए।",

    # 4 — Wrong address tag on tracking page
    "नमस्ते, मैं {name} बोल रहा हूँ और मेरा यह निवेदन {org} पर दर्ज किए गए {product} के हालिया ऑर्डर के संदर्भ में है, जिसकी कुल लागत {amount} थी। हमारे शहर {city} के पिन कोड {pincode} पर यह खेप {day} तक पहुंचनी तय हुई थी, लेकिन ट्रैकिंग पेज पर लगातार गलत पता दर्शाया जा रहा है, जबकि हमारा पता पूरी तरह सही है। चूंकि यह सामान एक महत्वपूर्ण पारिवारिक आयोजन के लिए मंगाया गया है, इसलिए कृपया स्थानीय कूरियर प्रबंधक से संपर्क कर इस खेप को तुरंत सही पते पर डिलीवर करवाएं।",

    # 5 — Consumer protection warning on repeated delay
    "यदि {org} द्वारा {city} के पिन कोड {pincode} पर {product} की आपूर्ति समय पर नहीं की जा सकती, तो {name} के खाते से काटे गए {amount} अविलंब वापस किए जाने चाहिए। हमने {day} की तय समय सीमा पर भरोसा करके यह खरीद की थी, परंतु कूरियर साझेदार द्वारा बिना किसी पूर्व सूचना के डिलीवरी की तारीख बार-बार आगे बढ़ाई जा रही है। हम यह स्पष्ट कर देना चाहते हैं कि यदि अगले चौबीस घंटों में सामान हमारे द्वार पर नहीं पहुंचा, तो हम उपभोक्ता संरक्षण प्राधिकरण में वाद दायर करेंगे।",

    # 6 — False delivered status investigation
    "हमारी शिकायत {org} की दोषपूर्ण रसद व्यवस्था के विरुद्ध है, जिसमें {city} क्षेत्र के पिन कोड {pincode} पर {name} के नाम से {amount} की लागत वाला {product} भेजा जाना था। ट्रैकिंग विवरण में यह दर्शाया गया है कि पार्सल {day} को ही वितरित कर दिया गया, जबकि वास्तव में हमें कोई भी पैकेट प्राप्त नहीं हुआ है और न ही किसी सुरक्षा कोड का आदान-प्रदान हुआ। अतः आपसे अनुरोध है कि संबंधित डिलीवरी प्रतिनिधि से पूछताछ कर हमारे सामान की वास्तविक स्थिति स्पष्ट करें अथवा राशि वापस लौटाएं।",

    # 7 — Customer support repeated empty promises
    "पिछले सप्ताह {name} ने {org} से {city} के पिन कोड {pincode} पर घरेलू उपयोग हेतु {amount} का {product} मंगवाया था, जिसके लिए {day} की डिलीवरी तिथि निर्धारित की गई थी। इसके बावजूद आज तक लॉजिस्टिक्स केंद्र से पार्सल आगे नहीं बढ़ा है और कस्टमर सपोर्ट द्वारा भी केवल आश्वासन दिया जा रहा है। चूंकि इस अप्रत्याशित देरी के कारण हमारा नियमित कार्य प्रभावित हो रहा है, इसलिए हम चाहते हैं कि इस मामले को उच्च प्राथमिकता पर रखकर आज ही खेप की डिलीवरी सुनिश्चित की जाए।",

    # 8 — Warehouse glitch & alternative arrangement request
    "{org} के संबंधित अधिकारियों से निवेदन है कि {city} में पिन कोड {pincode} पर लंबित {product} के प्रेषण में तेजी लाई जाए, क्योंकि {name} ने इसके लिए {amount} का पूरा भुगतान डिजिटल माध्यम से संपन्न कर दिया है। पोर्टल पर यह प्रदर्शित हो रहा था कि सामान {day} की दोपहर तक प्राप्त हो जाएगा, किंतु गोदाम में तकनीकी व्यवधान के कारण डिलीवरी रुकी हुई है। यदि सामान की त्वरित आपूर्ति संभव नहीं है, तो कृपया हमें स्पष्ट सूचना दें ताकि हम स्थानीय बाजार से अन्य व्यवस्था कर सकें।",
]

# 9d. Healthcare / Billing Long Templates
LONG_HEALTHCARE_APPOINTMENT_TEMPLATES = [
    # 1 — Cashless insurance inquiry before admission
    "मैंने {org} {city} में विशेषज्ञ चिकित्सक के परामर्श हेतु {name} के लिए आगामी {date_str} को {time_str} {product} का समय निर्धारित करवाया है, जिसके अंतर्गत अस्पताल प्रशासन द्वारा कुल अनुमानित चिकित्सा व्यय {amount} सूचित किया गया है। चूंकि हमारे पास राष्ट्रीय स्वास्थ्य बीमा योजना का सक्रिय कार्ड उपलब्ध है, इसलिए हम यह जानना चाहते हैं कि क्या यह संपूर्ण प्रक्रिया कैशलेस सुविधा के दायरे में आएगी अथवा हमें आरंभ में यह धनराशि नकद जमा करानी होगी। कृपया प्रवेश से पूर्व आवश्यक दस्तावेजों की सूची भी स्पष्ट करें ताकि अस्पताल पहुंचने पर किसी प्रकार का विलंब न हो।",

    # 2 — Discharge bill shock & review request
    "अरे भाई, {org} {city} के बिलिंग विभाग की कार्यप्रणाली समझ से परे है, क्योंकि जब {name} का {product} उपचार {date_str} को {time_str} संपन्न हुआ था, तब हमें प्रारंभिक अनुमान केवल सामान्य खर्च का दिया गया था, किंतु अंतिम डिस्चार्ज के समय अचानक {amount} का भारी भरकम बिल थमा दिया गया। जब हमने विभिन्न मदों के विस्तृत विवरण की मांग की, तो संबंधित कर्मियों द्वारा कोई संतोषजनक उत्तर नहीं दिया गया। चूंकि यह राशि हमारे बजट से बहुत अधिक है, इसलिए इस बिल की निष्पक्ष समीक्षा की जानी चाहिए।",

    # 3 — Emergency slot & installment request
    "{name} की गंभीर स्वास्थ्य स्थिति को देखते हुए हमने {org} {city} में {date_str} को {time_str} {product} हेतु आपातकालीन स्लॉट आरक्षित किया है, जिसके लिए अग्रिम शुल्क के रूप में {amount} का भुगतान करने का निर्देश दिया गया है। चूंकि मरीज को निरंतर चिकित्सकीय निगरानी की आवश्यकता है और परिवार आर्थिक रूप से सीमित संसाधनों वाला है, इसलिए हम अस्पताल प्रबंधन से अनुरोध करते हैं कि यदि संभव हो तो इस उपचार शुल्क में कुछ रियायत प्रदान की जाए अथवा इसे आसान मासिक किस्तों में चुकाने की अनुमति दी जाए।",

    # 4 — Polite reschedule without penalty
    "नमस्ते, मैं {name} बात कर रहा हूँ और मैंने {org} {city} में अपनी माताजी के {product} उपचार के लिए {date_str} को {time_str} की अग्रिम अपॉइंटमेंट ली थी, जिसका कुल पैकेज {amount} निर्धारित किया गया था। परंतु पारिवारिक अपरिहार्य कारणों से हमें उस निर्धारित तिथि पर यात्रा करने में असमर्थता हो रही है, इसलिए हम यह जानना चाहते हैं कि क्या बिना किसी अतिरिक्त जुर्माने के इस परामर्श की तारीख को आगे बढ़ाया जा सकता है। कृपया पुनर्निर्धारण की सरल प्रक्रिया से हमें शीघ्र अवगत कराने की कृपा करें।",

    # 5 — TPA pre-authorization delay warning
    "यदि {org} {city} में तृतीय पक्ष बीमा प्रशासक द्वारा {product} हेतु प्रस्तुत कैशलेस दावे को समय रहते मंजूरी नहीं मिलती है, तो {name} के आगामी {date_str} को {time_str} होने वाले ऑपरेशन में अनावश्यक देरी हो जाएगी। अस्पताल द्वारा उपचार की कुल अनुमानित लागत {amount} बताई गई है और यदि पूर्व-स्वीकृति पत्र समय पर प्राप्त नहीं हुआ, तो हमें तत्काल नकद पैसों का प्रबंध करना पड़ेगा जो हमारे लिए अत्यधिक कठिन होगा। अतः अस्पताल के बीमा डेस्क से आग्रह है कि वे बीमा कंपनी के साथ समन्वय स्थापित कर प्रक्रिया में तेजी लाएं।",

    # 6 — Diagnostic lab report delay
    "हमारा यह पत्र {org} {city} में हाल ही में संपन्न हुए {product} की प्रयोगशाला जांच रिपोर्ट के संदर्भ में है, जिसके लिए {name} ने {date_str} को {time_str} रक्त के नमूने जमा करवाए थे और कुल {amount} की फीस का भुगतान किया था। यद्यपि कर्मचारियों ने आश्वासन दिया था कि जांच परिणाम चौबीस घंटे के भीतर डिजिटल पोर्टल पर उपलब्ध करा दिए जाएंगे, तथापि अब तक कोई रिपोर्ट जारी नहीं की गई है। चूंकि डॉक्टर को अगली दवाइयां लिखने के लिए इन परिणामों की तुरंत आवश्यकता है, इसलिए रिपोर्ट शीघ्र प्रेषित करें।",

    # 7 — Original discharge summary & reimbursement bill follow-up
    "पिछले माह {org} {city} में {name} का {product} संबंधी सफल उपचार संपन्न हुआ था, जिसके लिए हमारे परिवार ने कुल {amount} का पूर्ण भुगतान किया था, परंतु बीमा क्लेम की प्रतिपूर्ति हेतु आवश्यक मूल मेडिकल डिस्चार्ज समरी और रसीदें अब तक अस्पताल से प्राप्त नहीं हुई हैं। यद्यपि हमने {date_str} को {time_str} प्रशासनिक काउंटर पर जाकर सभी औपचारिकताएं पूरी कर ली थीं, फिर भी फाइल आगे नहीं बढ़ाई गई है। अतः आपसे विनम्र प्रार्थना है कि आवश्यक प्रमाणित कागजात शीघ्र जारी करें ताकि क्लेम प्रक्रिया पूरी हो सके।",

    # 8 — OPD excessive waiting time complaint
    "{org} {city} के चिकित्सा अधीक्षक से निवेदन है कि अस्पताल के ओपीडी विभाग में {product} परामर्श के लिए प्रतीक्षा समय को कम करने हेतु ठोस कदम उठाए जाएं, क्योंकि {name} ने {date_str} को {time_str} का निश्चित समय लिया था और {amount} की परामर्श पर्ची भी कटवाई थी। इसके बावजूद वरिष्ठ चिकित्सक के कक्ष के बाहर वृद्ध मरीजों को तीन घंटे से अधिक समय तक बिना किसी बुनियादी सुविधा के बैठना पड़ा। आशा है कि भविष्य में इस प्रकार की अव्यवस्था की पुनरावृत्ति रोकने हेतु उचित प्रबंध किए जाएंगे।",
]

# 9e. Govt / Pension / Aadhaar Long Templates
LONG_GOVT_PF_AADHAAR_TEMPLATES = [
    # 1 — Retirement PF withdrawal delay
    "मैंने {org} {city} क्षेत्रीय कार्यालय में {name} के भविष्य निधि और {product} निकासी हेतु औपचारिक आवेदन प्रस्तुत किया था, जिसमें हमारा सार्वभौमिक खाता संख्या यूएएन {uan_num} दर्ज है और इसके तहत कुल स्वीकृत धनराशि {amount} निर्धारित की गई है। यद्यपि विभाग द्वारा सभी आवश्यक दस्तावेजों और आधार प्रमाणीकरण का सत्यापन संपन्न हो चुका है और राशि आगामी {day} तक खाते में अंतरित करने का वचन दिया गया था, तथापि अब तक कोई भुगतान प्राप्त नहीं हुआ है। चूंकि सेवा से सेवानिवृत्ति के बाद यह हमारी आजीविका का एकमात्र सहारा है, इसलिए कृपया इस पेंशन राशि का त्वरित निपटान करें।",

    # 2 — Grievance redressal warning on welfare fund delay
    "अरे भाई, {org} {city} के जनसेवा केंद्र पर सरकारी योजनाओं के क्रियान्वयन में घोर लापरवाही बरती जा रही है, क्योंकि जब {name} ने पहचान पत्र संख्या {uan_num} के माध्यम से {product} हेतु ऑनलाइन क्लेम फॉर्म जमा किया था, तो स्वीकृत राशि {amount} का भुगतान लंबित रख दिया गया। अधिकारी हर बार आगामी {day} तक समाधान होने का झूठा भरोसा देते हैं, जबकि पोर्टल पर आवेदन की स्थिति में कोई प्रगति नहीं दिखती। यदि गरीब नागरिकों के हक का पैसा इस प्रकार महीनों अटकाया जाएगा, तो हमें लोक शिकायत निवारण पोर्टल पर सीधा वाद दर्ज कराना पड़ेगा।",

    # 3 — Direct benefit transfer inquiry
    "नमस्कार, मैं {name} {city} से बोल रहा हूँ और मेरा यह निवेदन {org} में लंबित {product} संबंधी संवितरण के बारे में है, जिसमें मेरी पहचान संख्या {uan_num} पंजीकृत है। विभागीय स्तर पर कुल {amount} की सहायता राशि स्वीकृत हो चुकी है और क्षेत्रीय नोडल अधिकारी द्वारा {day} तक बैंक खाते में प्रत्यक्ष लाभ अंतरण करने का निर्देश दिया गया था। परंतु हमारे बैंक खाते में अब तक यह राशि जमा नहीं हुई है, जिसके चलते परिवार का दैनिक भरण-पोषण अत्यधिक संकट में पड़ गया है। कृपया संबंधित फाइल का अविलंब निस्तारण कर राशि जारी करवाएं।",

    # 4 — Biometric discrepancy roadblock
    "{name} ने {org} {city} शाखा में अपने सामाजिक सुरक्षा खाते के अंतर्गत पहचान क्रमांक {uan_num} प्रस्तुत करके {product} का नया आवेदन दर्ज कराया था, जिसमें नियमानुसार {amount} का अंशदान स्वीकृत हुआ था। विडंबना यह है कि सभी डिजिटल हस्ताक्षर और बैंक पासबुक संलग्न होने के बावजूद पोर्टल पर बायोमेट्रिक विसंगति का आक्षेप लगाकर प्रक्रिया रोक दी गई है। चूंकि आगामी {day} तक इस त्रुटि का समाधान होना अनिवार्य है, इसलिए हम सक्षम प्राधिकारी से अनुरोध करते हैं कि वे स्वयं हस्तक्षेप कर इस प्रशासनिक रुकावट को दूर करने का आदेश दें।",

    # 5 — Local verification committee pending order
    "यदि {org} {city} कार्यालय द्वारा पहचान संख्या {uan_num} से जुड़े {product} के क्लेम का समयबद्ध निस्तारण नहीं किया जाता है, तो {name} को मिलने वाली {amount} की वैध राशि बिना किसी कारण के अवरुद्ध रहेगी। हमने स्थानीय सत्यापन समिति के समक्ष उपस्थित होकर सभी मूल प्रमाण पत्र प्रस्तुत कर दिए थे और हमें आश्वासन दिया गया था कि आगामी {day} को अंतिम आदेश पारित हो जाएगा। अतः संबंधित अनुभाग अधिकारी से प्रार्थना है कि इस मामले को अनावश्यक रूप से लंबित न रखें और भुगतान आदेश शीघ्र जारी करें।",

    # 6 — Ministry rule violation & legal notice warning
    "हमारी शिकायत {org} {city} के पेंशन एवं भविष्य निधि प्रभाग के विरुद्ध है, जहां पहचान संख्या {uan_num} के अंतर्गत {name} के {product} संवितरण में अकारण विलंब किया जा रहा है। यद्यपि श्रम मंत्रालय के नियमों के अनुसार संपूर्ण {amount} की देनदारी का भुगतान आवेदन के बीस दिनों के भीतर होना अनिवार्य है, फिर भी निर्धारित तिथि {day} बीत जाने के बाद भी कोई प्रगति नहीं हुई है। यदि इस सप्ताह के अंत तक हमारे खाते में यह राशि जमा नहीं होती है, तो हम विधिक नोटिस भेजकर हर्जाने की मांग करेंगे।",

    # 7 — Rejection reconsideration request
    "पिछले वित्तीय वर्ष में {name} द्वारा {org} {city} में पहचान पत्र क्रमांक {uan_num} के आधार पर {product} योजना का लाभ प्राप्त करने हेतु पंजीकरण कराया गया था, जिसके तहत कुल {amount} की अनुदान राशि स्वीकृत की गई थी। परंतु जब हमने हाल ही में पोर्टल पर स्थिति जांची, तो बिना किसी पूर्व चेतावनी के आवेदन को अस्वीकृत दर्शाया गया, जबकि आगामी {day} को राशि जारी होने वाली थी। अतः आपसे आग्रह है कि इस निरस्तीकरण के ठोस कारणों से हमें अवगत कराएं अथवा आवेदन पर पुनर्विचार कर न्याय प्रदान करें।",

    # 8 — Senior citizen pension priority appeal
    "{org} {city} के प्रशासनिक अधिकारियों से सविनय निवेदन है कि वे वरिष्ठ नागरिक {name} के पहचान पत्र {uan_num} से जुड़े {product} के लंबित भुगतान को सर्वोच्च प्राथमिकता दें, क्योंकि स्वीकृत राशि {amount} का भुगतान महीनों से रुका पड़ा है। विभाग के लिपिकों द्वारा बार-बार नए शपथ पत्र मांगे जा रहे हैं, जबकि पूर्व में {day} को ही सभी औपचारिकताएं पूर्ण कर ली गई थीं। चूंकि यह पेंशन राशि वृद्धावस्था में दवाइयों और आवश्यक खर्चों के लिए अत्यंत महत्वपूर्ण है, इसलिए कृपया इसे अविलंब बैंक खाते में अंतरित करें।",
]

# 9f. Telecom / Broadband Long Templates
LONG_TELECOM_BROADBAND_TEMPLATES = [
    # 1 — Fiber outage despite timely bill payment
    "हमारे {org} {city} फाइबर ब्रॉडबैंड कनेक्शन की मासिक बिल राशि {amount} का भुगतान हमने नियत समय पर पूरा कर दिया था, इसके बावजूद हमारी उपभोक्ता संख्या {meter_num} पर {product} सेवा पिछले अड़तालीस घंटों से पूरी तरह ठप पड़ी हुई है। जब हमने कस्टमर केयर पर शिकायत दर्ज कराई, तो हमें आश्वासन दिया गया कि कल {time_str} तक खराबी सुधार ली जाएगी, परंतु अब तक न कोई सिग्नल बहाल हुआ और न कोई तकनीशियन पहुंचा। चूंकि घर से कार्य करना कठिन हो गया है, इसलिए कृपया इस समस्या का तत्काल निवारण करें।",

    # 2 — Speed drops & optical cable repair demand
    "अरे भाई, {org} {city} ब्रॉडबैंड ऑपरेटरों की मनमानी असहनीय हो चुकी है, क्योंकि उपभोक्ता आईडी {meter_num} पर हर महीने {amount} का अत्यधिक शुल्क वसूलने के बाद भी {product} की नेटवर्क गति लगातार गिरती जा रही है। विशेषकर {time_str} के आसपास इंटरनेट कनेक्शन बार-बार कट जाता है, जिसके कारण {name} को अपनी महत्वपूर्ण व्यावसायिक बैठकों में भारी व्यवधान का सामना करना पड़ता है। यदि आज शाम तक हमारी लाइन की जांच कर दोषपूर्ण ऑप्टिकल फाइबर केबल नहीं बदली गई, तो हम अपना यह कनेक्शन तुरंत रद्द करवाकर अन्य प्रतिस्पर्धी कंपनी की सेवा ले लेंगे।",

    # 3 — Polite engineer dispatch request for red light
    "नमस्कार, मैं {name} बोल रहा हूँ और मेरा यह निवेदन {org} {city} के उपभोक्ता क्रमांक {meter_num} के अंतर्गत आने वाले {product} कनेक्शन के संबंध में है, जहां राउटर पर लाल बत्ती जलने से डेटा संचरण बंद हो गया है। यद्यपि हमारे खाते से मासिक सदस्यता शुल्क {amount} अग्रिम रूप से काटा जा चुका है और हेल्पलाइन द्वारा {time_str} तक खराबी दूर करने का वादा किया गया था, तथापि जमीनी स्तर पर कोई प्रगति नहीं हुई है। चूंकि ऑनलाइन शिक्षा और बैंकिंग के सभी कार्य बाधित हो चुके हैं, इसलिए कृपया वरिष्ठ अभियंता को तुरंत भेजकर कनेक्शन चालू करवाएं।",

    # 4 — New installation server authentication glitch
    "{name} ने {org} {city} शाखा से अपने व्यावसायिक प्रतिष्ठान हेतु हाई-स्पीड {product} का नया कनेक्शन लगवाया था, जिसके लिए प्रारंभिक इंस्टालेशन और उपकरण शुल्क के रूप में कुल {amount} की धनराशि जमा कराई गई थी। विडंबना यह है कि उपभोक्ता आईडी {meter_num} आवंटित होने के बावजूद प्रणाली में बार-बार सर्वर प्रमाणीकरण विफलता का संदेश आ रहा है और {time_str} के बाद से इंटरनेट पूरी तरह निष्क्रिय पड़ा है। अतः कंपनी के तकनीकी प्रबंधक से विनम्र अनुरोध है कि वे आज ही किसी कुशल कारीगर को भेजकर राउटर का विन्यास ठीक करवाएं ताकि व्यापार सुचारू हो सके।",

    # 5 — Unjustified bill surcharge dispute
    "यदि {org} {city} द्वारा उपभोक्ता संख्या {meter_num} पर भेजी गई विवादित बिलिंग विसंगति को तत्काल सुधारा नहीं जाता है, तो {name} कड़ा विरोध करेगा। हमारे नियमित प्लान का किराया सीमित था, परंतु इस बिल में बिना कारण कुल {amount} की अतिरिक्त रकम जोड़ दी गई है और {product} सेवा भी {time_str} से बंद कर दी गई है। जब तक इस अनुचित मांग को निरस्त कर संशोधित बिल नहीं दिया जाता, तब तक हम कोई अतिरिक्त भुगतान नहीं करेंगे।",

    # 6 — Area outage vs competitor comparison
    "हमारी यह लिखित शिकायत {org} {city} के उपभोक्ता सेवा केंद्र के विरुद्ध है, जहां उपभोक्ता आईडी {meter_num} के अंतर्गत दर्ज {product} नेटवर्क विफलता की समस्या को लगातार नजरअंदाज किया जा रहा है। हमने {amount} का संपूर्ण भुगतान समय सीमा से पहले संपन्न कर दिया था, इसके बावजूद {time_str} से हमारे क्षेत्र में ब्रॉडबैंड सिग्नल पूरी तरह गायब हैं। चूंकि पड़ोस के अन्य घरों में दूसरी कंपनियों का इंटरनेट निर्बाध रूप से चल रहा है, इसलिए यह स्पष्ट है कि विफलता केवल आपकी प्रणाली में है, अतः तत्काल इस केबल लाइन को ठीक किया जाए।",

    # 7 — Downtime refund & compensation request
    "पिछले तीन दिनों से {org} {city} का ब्रॉडबैंड कनेक्शन बाधित रहने के कारण {name} को भारी आर्थिक और पेशेवर नुकसान उठाना पड़ा है, जबकि हमारी उपभोक्ता आईडी {meter_num} पर {product} सेवा का नियमित मासिक किराया {amount} पहले ही जमा हो चुका है। सहायता केंद्र के प्रतिनिधियों ने दावा किया था कि {time_str} तक लाइन की मरम्मत पूरी कर ली जाएगी, परंतु राउटर में अब भी कोई इंटरनेट लिंक स्थापित नहीं हो पा रहा है। अतः कंपनी से आग्रह है कि वे इस डाउनटाइम का यथानुपात हर्जाना दें और तुरंत लाइन बहाल करें।",

    # 8 — Router rebooting & junction box repair
    "{org} {city} के क्षेत्रीय नोडल अधिकारी से सविनय निवेदन है कि उपभोक्ता संख्या {meter_num} पर आ रहे बार-बार के डिस्कनेक्शन की तकनीकी जांच कराई जाए, क्योंकि {name} ने {product} के लिए {amount} का वार्षिक प्रीमियम प्लान ले रखा है। प्रतिदिन {time_str} के समय इंटरनेट की गति शून्य हो जाती है और वाई-फाई राउटर अपने आप रीबूट होने लगता है जिससे ऑनलाइन कार्य ठप हो जाता है। आशा है कि इस गंभीर शिकायत का त्वरित संज्ञान लेकर कंपनी द्वारा अपने उपकरण और बाह्य जंक्शन बॉक्स की तत्काल मरम्मत सुनिश्चित की जाएगी।",
]

# 9g. Legal / Property / Tax Long Templates
LONG_LEGAL_PROPERTY_TEMPLATES = [
    # 1 — Land dispute evidence hearing
    "{org} {city} न्यायालय में भूमि विवाद प्रकरण में हमने {name} के पक्ष से {product} शुल्क हेतु {amount} की कोर्ट फीस जमा करा दी है। वाद संख्या {case_num} दर्ज है और साक्ष्य सुनवाई आगामी {date_str} को नियत की गई है। चूंकि दूसरा पक्ष जानबूझकर तारीखें आगे बढ़ा रहा है, इसलिए हमारे वकील को निर्देश दिया गया है कि वे उपस्थित होकर साक्ष्य प्रस्तुत करें ताकि न्यायालय द्वारा एकपक्षीय आदेश पारित करने की प्रक्रिया शुरू हो सके।",

    # 2 — Ancestral property mutation & High Court writ warning
    "अरे भाई, {org} {city} में हमारी संपत्ति के नामांतरण और {product} का मामला काफी समय से अटका हुआ है, जिसकी वाद संख्या {case_num} है और हमने विभिन्न शुल्कों में {amount} का भुगतान कर दिया है। हमारे वकील ने सूचित किया है कि इस प्रकरण की अंतिम बहस {date_str} को निर्धारित है और {name} को न्यायालय में उपस्थित रहना होगा। यदि राजस्व विभाग के अधिकारी इस बार भी टालमटोल करते हैं, तो हमें उच्च न्यायालय में याचिका दाखिल करनी पड़ेगी।",

    # 3 — Municipal tax wrong notice rectification
    "नमस्कार, मैं {name} बात कर रहा हूँ और मेरा यह निवेदन {org} {city} द्वारा जारी किए गए संपत्ति कर और {product} मांग पत्र के संबंध में है, जिसमें वाद संख्या {case_num} के अंतर्गत कुल {amount} की बकाया धनराशि दर्शाई गई है। यद्यपि हमने पिछले समस्त वित्तीय वर्षों के कर का विधिवत भुगतान कर दिया था और उसकी मूल रसीदें हमारे पास सुरक्षित हैं, तथापि नगर निगम के रिकॉर्ड में यह गलत देयता प्रदर्शित हो रही है। चूंकि आगामी {date_str} को इस मामले की प्रशासनिक समीक्षा होनी है, इसलिए कृपया हमारे पुराने खातों का पुनरीक्षण कर इस त्रुटिपूर्ण नोटिस को तुरंत निरस्त करें।",

    # 4 — Contract dispute security deposit & hearing preparation
    "{name} के विरुद्ध {org} {city} में दायर वाद संख्या {case_num} में हमने {amount} की प्रतिभूति राशि न्यायालय में जमा करा दी है ताकि {product} की यथास्थिति बनी रहे। हमारे वरिष्ठ विधि सलाहकार के अनुसार आगामी {date_str} को होने वाली सुनवाई में मूल अनुबंध और बैंक विवरण प्रस्तुत किए जाने हैं। चूंकि यह प्रकरण हमारे अधिकारों से जुड़ा है, इसलिए हम यह सुनिश्चित करना चाहते हैं कि न्यायिक प्रक्रिया में कोई चूक न रहे और उचित निर्णय प्राप्त हो सके।",

    # 5 — Injunction request on disputed construction
    "यदि {org} {city} के सक्षम प्राधिकारी द्वारा वाद संख्या {case_num} से संबंधित विवादित {product} आदेश पर तत्काल रोक नहीं लगाई जाती है, तो {name} को अपूरणीय क्षति का सामना करना पड़ेगा। हमने नियमानुसार {amount} का अपील शुल्क जमा करके उप-मंडल दंडाधिकारी के समक्ष पुनरीक्षण याचिका दाखिल कर दी है, जिसकी पहली सुनवाई {date_str} को तय की गई है। अतः न्यायालय से विनम्र प्रार्थना है कि जब तक दोनों पक्षों के तर्कों का अंतिम रूप से परीक्षण नहीं हो जाता, तब तक विवादित स्थल पर किसी भी प्रकार के निर्माण कार्य अथवा हस्तांतरण पर पूर्ण निषेधाज्ञा लागू रखी जाए।",

    # 6 — Registry delay & administrative intervention
    "हमारी यह औपचारिक शिकायत {org} {city} के उप-पंजीयक कार्यालय की कार्यप्रणाली के विरुद्ध है, जहां वाद संख्या {case_num} के अंतर्गत {name} के नाम पर {product} की रजिस्ट्री में अनावश्यक व्यवधान उत्पन्न किया जा रहा है। हमने निर्धारित स्टांप शुल्क और पंजीकरण फीस के रूप में कुल {amount} का ट्रेजरी चालान जमा कर दिया है और दस्तावेजों के सत्यापन हेतु आगामी {date_str} की तारीख आवंटित की गई थी। इसके बावजूद कार्यालय के कर्मचारियों द्वारा बिना किसी लिखित आदेश के फाइल को दबाकर रखा गया है, अतः वरिष्ठ अधिकारियों से इस मामले में हस्तक्षेप की प्रार्थना है।",

    # 7 — Labour court compensation settlement or judgment
    "विगत कई महीनों से {org} {city} के श्रम न्यायालय में {product} से संबंधित क्षतिपूर्ति का वाद संख्या {case_num} लंबित चल रहा है, जिसमें पीड़ित पक्ष {name} को कुल {amount} का मुआवजा दिए जाने का दावा किया गया है। यद्यपि कंपनी के प्रतिनिधियों ने पिछली कई तिथियों पर समझौते की बात कही थी, परंतु {date_str} को होने वाली अगली पेशी से पूर्व वे अपनी शर्तों से पीछे हटते दिखाई दे रहे हैं। ऐसी स्थिति में हम माननीय न्यायाधीश महोदय से आग्रह करते हैं कि वे साक्ष्य दर्ज करने की प्रक्रिया को शीघ्र संपन्न कर अंतिम फैसला सुनाने की कृपा करें।",

    # 8 — Municipal unauthorized construction defense map
    "{org} {city} के नगर नियोजन प्राधिकरण द्वारा जारी किए गए अनधिकृत निर्माण नोटिस के संदर्भ में हमने वाद संख्या {case_num} दर्ज कराते हुए {amount} की अंतरिम राहत फीस अदालत में जमा करा दी है। {name} के आवास पर लगाए गए आरोपों की वस्तुस्थिति स्पष्ट करने हेतु हमारे तकनीकी विशेषज्ञ द्वारा तैयार किया गया नक्शा आगामी {date_str} को प्रस्तुत किया जाना है। हमें पूर्ण विश्वास है कि यदि निष्पक्ष रूप से स्थल निरीक्षण कराया जाए, तो यह स्पष्ट हो जाएगा कि निर्माण कार्य अनुमोदित उपनियमों के शत-प्रतिशत अनुरूप है और इसे नियमित किया जाना चाहिए।",
]

# 9h. Disfluent Long Templates (Self-Repair / Fillers)
LONG_DISFLUENT_AMOUNT_TEMPLATES = [
    # 1 — Counter billing error and written confirmation
    "{filler_0}, हमने {org} {city} में {product} के लिए पंजीकरण कराया था, जहां आरंभ में बिलिंग काउंटर पर कुल देय राशि {trap_amount} बताई गई थी, {repair_cue}, जब हमारे पास अंतिम रसीद आई तो उसमें संशोधित कुल शुल्क {final_amount} निकला। चूंकि {name} के पास उस समय केवल सीमित नकद धनराशि उपलब्ध थी, इसलिए इस अप्रत्याशित वित्तीय अंतर के कारण काफी असमंजस की स्थिति बन गई। अतः कृपया इस बात की लिखित पुष्टि करें कि वास्तव में अंतिम देय शुल्क कितना निर्धारित किया गया है ताकि हम बिना किसी संशय के शेष भुगतान समय पर पूरा कर सकें।",

    # 2 — Quotation vs system invoice price jump
    "देखिए {filler_0}, {name} ने {org} {city} शाखा से {product} लेने हेतु अग्रिम कोटेशन मांगा था, जिसमें संबंधित प्रतिनिधि ने प्रारंभिक अनुमान {trap_amount} बताया था, {repair_cue}, {filler_1} सिस्टम में प्रविष्टि करने के उपरांत कुल वास्तविक लागत {final_amount} निर्धारित की गई। जब हमने दोनों बिलों की तुलना की, तो अतिरिक्त सेवा कर और प्रशासनिक प्रभार जोड़ने के कारण यह भारी अंतर सामने आया। यदि कंपनी की ओर से इस बढ़े हुए शुल्क का समुचित विवरण उपलब्ध नहीं कराया जाता है, तो हमें इस खरीद पर पुनर्विचार करना पड़ेगा।",

    # 3 — Telephonic estimate vs actual paperwork charge
    "{filler_0}, {org} {city} वाले केंद्र पर {product} के सेवा शुल्क को लेकर काफी भ्रम उत्पन्न हो गया है, क्योंकि पहले टेलीफोनिक वार्ता में उन्होंने स्पष्ट रूप से {trap_amount} का उल्लेख किया था, {repair_cue}, जब हम कागजात जमा करने पहुंचे तो उन्होंने कुल व्यय {final_amount} दर्शाया। चूंकि {name} ने पूर्व निर्धारित बजट के अनुसार ही बैंक से आहरण किया था, इसलिए इस आकस्मिक बदलाव ने हमारी योजना को पूरी तरह प्रभावित कर दिया है। अतः सक्षम अधिकारी से अनुरोध है कि वे सही आंकड़े को सत्यापित करें ताकि भुगतान सुचारू हो सके।",

    # 4 — Clerk mistake and official correction
    "हाँ {filler_0}, {name} जब {org} {city} में {product} के लिए गया था, तब चालान पर्ची पर प्रारंभिक राशि {trap_amount} लिखी हुई थी, {repair_cue}, {filler_1} कुछ ही देर बाद लिपिक ने भूल सुधार करते हुए नया बिल {final_amount} का तैयार किया। इस अचानक हुई वृद्धि से हम लोग आश्चर्यचकित रह गए और काउंटर पर काफी देर तक बातचीत चलती रही। चूंकि पारदर्शिता बनाए रखना किसी भी संस्था के लिए आवश्यक है, इसलिए हम चाहते हैं कि इस संशोधन के पुख्ता कारणों को आधिकारिक रूप से स्पष्ट किया जाए।",

    # 5 — Online portal renewal checkout surprise
    "{filler_0}, {org} {city} के पोर्टल पर {product} का नवीनीकरण कराते समय पहले स्क्रीन पर देय राशि {trap_amount} दिखाई दे रही थी, {repair_cue}, भुगतान गेटवे पर पहुंचते ही स्वतः संशोधन होकर कुल राशि {final_amount} हो गई। {name} को यह समझ में नहीं आया कि बिना किसी अतिरिक्त विकल्प का चयन किए इतना बड़ा बदलाव कैसे हुआ। चूंकि यह लेन-देन तुरंत किया जाना आवश्यक था, इसलिए हमने अस्थाई तौर पर प्रक्रिया रोक दी है और हम चाहते हैं कि तकनीकी दल द्वारा इस गणना त्रुटि की त्वरित जांच की जाए।",

    # 6 — Government fee discrepancy between tiers
    "अरे {filler_0}, {name} ने {org} {city} कार्यालय में {product} के संदर्भ में आवेदन किया था, जहां प्रारंभिक चालान {trap_amount} का काटा गया था, {repair_cue}, {filler_1} बाद में वरिष्ठ लेखापाल ने सूचित किया कि वास्तविक सरकारी शुल्क {final_amount} है। इस प्रकार की परस्पर विरोधी सूचनाओं के चलते हमें बार-बार बैंक और कार्यालय के चक्कर लगाने पड़ रहे हैं जिससे बहुमूल्य समय व्यर्थ हो रहा है। अतः आपसे प्रार्थना है कि इस मामले को अंतिम रूप देकर एक ही बार में सही मांग पत्र जारी करें।",
]

LONG_DISFLUENT_TIME_TEMPLATES = [
    # 1 — Rescheduled appointment time
    "{filler_0}, {org} {city} कार्यालय द्वारा {product} के सत्यापन हेतु हमें पहले संदेश भेजकर {trap_time} पर उपस्थित होने का निर्देश दिया गया था, {repair_cue}, कुछ ही मिनट बाद फोन करके दूसरा समय {final_time} सुनिश्चित किया गया। चूंकि {name} को दूरस्थ क्षेत्र से सार्वजनिक परिवहन के माध्यम से पहुंचना है, इसलिए बार-बार समय में होने वाले इस फेरबदल के कारण यात्रा कार्यक्रम पूरी तरह अस्त-व्यस्त हो गया है। अतः कृपया यह अंतिम रूप से स्पष्ट कर दें कि हमें किस सटीक समय पर काउंटर पर उपस्थित होना है ताकि अनावश्यक प्रतीक्षा से बचा जा सके।",

    # 2 — Meeting time shift
    "देखिए {filler_0}, {name} को {org} {city} में आवश्यक {product} कार्य के सिलसिले में जाना है, जहां विभाग ने शुरुआत में बैठक का समय {trap_time} तय किया था, {repair_cue}, {filler_1} अपरिहार्य कारणों का हवाला देकर अब नया समय {final_time} नियत कर दिया गया है। चूंकि हमें अन्य पूर्व-निर्धारित औपचारिक कार्यों को भी इसी दिन संपन्न करना है, इसलिए इस आकस्मिक विलंब से पूरा कार्यक्रम प्रभावित हो रहा है। हम यह सुनिश्चित करना चाहते हैं कि इस नए समय पर संबंधित अधिकारी अपनी सीट पर उपलब्ध रहेंगे।",

    # 3 — Review committee slot delayed
    "{filler_0}, {org} {city} में आयोजित होने वाली {product} समीक्षा समिति की बैठक के समय में बार-बार परिवर्तन किया जा रहा है, क्योंकि पहले सूचना दी गई थी कि सत्र {trap_time} आरंभ होगा, {repair_cue}, अब प्रशासनिक कारणों से यह बैठक {final_time} आयोजित की जाएगी। इस अनिश्चितता के कारण {name} को अपने अन्य व्यावसायिक दायित्वों को स्थगित करना पड़ा है जिससे काफी असुविधा का सामना करना पड़ रहा है। अतः विनम्र आग्रह है कि भविष्य में इस प्रकार के महत्वपूर्ण कार्यक्रमों के समय निर्धारण में स्थिरता रखी जाए।",

    # 4 — Token system reschedule
    "हाँ {filler_0}, {name} ने {org} {city} में {product} परामर्श के लिए टोकन लिया था, जिस पर मूल समय {trap_time} अंकित था, {repair_cue}, {filler_1} सिस्टम में तकनीकी रुकावट आने के बाद हेल्पडेस्क ने टोकन को रीशेड्यूल करके नया समय {final_time} का दे दिया। यद्यपि हम समय की पाबंदी का सदैव ध्यान रखते हैं, फिर भी इस प्रकार के अप्रत्याशित परिवर्तनों से कार्यस्थल पर लंबी कतारें लग जाती हैं। आशा है कि प्रशासन समय प्रबंधन की दिशा में उचित कदम उठाएगा ताकि लोगों को घंटों इंतजार न करना पड़े।",

    # 5 — Technician arrival delay
    "{filler_0}, {org} {city} के उपभोक्ता सुविधा केंद्र से हमें {product} सेवा की बहाली हेतु पहले समय {trap_time} बताया गया था, {repair_cue}, जब हमने दोबारा स्थिति की समीक्षा की तो तकनीकी ऑपरेटर ने कार्य समापन का संभावित समय {final_time} बताया। चूंकि {name} का संपूर्ण ऑनलाइन व्यापार इसी कनेक्शन की उपलब्धता पर निर्भर करता है, इसलिए समय में यह निरंतर वृद्धि हमारे लिए अत्यधिक चिंताजनक है। कृपया सर्वोच्च प्राथमिकता पर लाइन की मरम्मत सुनिश्चित करवाएं ताकि इंटरनेट संपर्क बहाल हो सके।",

    # 6 — Inspection team postponed
    "अरे {filler_0}, {org} {city} में {product} के भौतिक निरीक्षण के लिए जांच दल के आगमन का समय पहले {trap_time} तय हुआ था, {repair_cue}, {filler_1} बाद में नियंत्रण कक्ष से सूचना मिली कि दल अब {final_time} पहुंचेगा। चूंकि {name} को कार्यस्थल पर सभी संबंधित मूल दस्तावेज और सुरक्षा उपकरण तैयार रखने हैं, इसलिए समय में इस अचानक बदलाव की वजह से पूरी टीम को अतिरिक्त समय तक प्रतीक्षा करनी पड़ रही है। अतः अनुरोध है कि निर्धारित समय सीमा का कड़ाई से पालन किया जाए।",
]

LONG_DISFLUENT_CODE_TEMPLATES = [
    # 1 — Second verification code after error
    "{filler_0}, {org} {city} से {product} के डिजिटल सत्यापन हेतु हमारे पंजीकृत फोन पर पहले प्रमाणीकरण कोड {trap_code} प्राप्त हुआ था, {repair_cue}, जब वह कोड अमान्य दर्शाया गया तो सिस्टम द्वारा दूसरा सुरक्षा कोड {final_code} भेजा गया। चूंकि {name} पहले कोड को प्रविष्ट करने के कारण दो बार विफलता का सामना कर चुका था, इसलिए खाता अवरुद्ध होने की गंभीर आशंका उत्पन्न हो गई थी। अतः आपसे आग्रह है कि पोर्टल पर ओटीपी वितरण प्रणाली की तकनीकी खामियों को सुधारा जाए ताकि उपयोगकर्ताओं को इस प्रकार के मानसिक तनाव से मुक्ति मिले।",

    # 2 — Password reset PIN update
    "देखिए {filler_0}, {name} जब {org} {city} के पोर्टल पर {product} का पंजीकरण कर रहा था, तब पासवर्ड रीसेट करने हेतु पहला अस्थायी पिन {trap_code} जारी किया गया था, {repair_cue}, {filler_1} सर्वर रिफ्रेश होने के बाद स्क्रीन पर नया सक्रिय कोड {final_code} दिखाई देने लगा। इस दोहरे संचार के कारण हम काफी असमंजस में पड़ गए कि प्रमाणीकरण हेतु कौन सा कोड मान्य होगा। कृपया स्पष्ट करें कि सुरक्षा की दृष्टि से कौन सा कोड अंतिम रूप से अधिकृत किया गया है ताकि लॉगिन प्रक्रिया निर्बाध संपन्न हो सके।",

    # 3 — Application session timeout & new code
    "{filler_0}, {org} {city} शाखा में {product} का ऑनलाइन आवेदन सबमिट करते समय सुरक्षा कोड {trap_code} दर्ज किया गया, {repair_cue}, स्क्रीन पर तुरंत सत्र समाप्त होने की चेतावनी आई और तुरंत नया संदर्भ कोड {final_code} प्रेषित किया गया। {name} को भय है कि कहीं गलत कोड के अत्यधिक प्रयासों के कारण उसका प्रोफाइल ब्लॉक न कर दिया जाए। चूंकि आवेदन जमा करने की अंतिम तिथि अत्यंत समीप है, इसलिए हम तकनीकी सहायता दल से अनुरोध करते हैं कि वे इस मामले का त्वरित समाधान कर आवेदन की पावती जारी करें।",

    # 4 — Tracking passcode correction
    "हाँ {filler_0}, {org} {city} के ई-सेवा केंद्र से {name} को {product} ट्रैकिंग हेतु एक गोपनीय पासकोड {trap_code} एसएमएस के जरिए भेजा गया था, {repair_cue}, {filler_1} कुछ ही पलों के बाद विभागीय नोडल सर्वर से सुधार संदेश आया जिसमें सही पासकोड {final_code} अंकित था। चूंकि इस पासकोड के बिना मुख्य दस्तावेज डाउनलोड करना संभव नहीं है, इसलिए हमने तुरंत नए कोड का उपयोग करके अपनी फाइल सुरक्षित कर ली। भविष्य में ऐसी विसंगतियों से बचने हेतु स्वचालित संदेश प्रणाली को और अधिक सटीक बनाया जाना चाहिए।",

    # 5 — Modem configuration code update
    "{filler_0}, {org} {city} में {product} सेवा के सक्रियण के दौरान तकनीशियन ने हमारे उपकरण विन्यास के लिए कोड {trap_code} का उपयोग करने की सलाह दी थी, {repair_cue}, जब मॉडेम कनेक्ट नहीं हुआ तो केंद्रीय नियंत्रण कक्ष से अद्यतन विन्यास कोड {final_code} प्राप्त हुआ। इसके उपरांत {name} ने नए कोड से पुनः प्रयास किया और तब जाकर प्रणाली सक्रिय हो सकी। अतः हमारा सुझाव है कि तकनीशियनों को हमेशा अद्यतन डेटाबेस ही उपलब्ध कराया जाए ताकि उपभोक्ताओं का कीमती समय बर्बाद न हो।",

    # 6 — Transaction OTP resend & acceptance
    "अरे {filler_0}, {org} {city} से वित्तीय लेनदेन की पुष्टि हेतु {name} के मोबाइल पर पहला सुरक्षा कोड {trap_code} आया था जो कि समय सीमा समाप्त होने के कारण अस्वीकृत हो गया, {repair_cue}, {filler_1} पुनः प्रयास करने पर जनरेट हुआ नया कोड {final_code} था जिसे सफलतापूर्वक स्वीकार कर लिया गया। चूंकि वित्तीय मामलों में ओटीपी की समयबद्धता अत्यंत महत्वपूर्ण होती है, इसलिए नेटवर्क विलंब को कम करने के लिए दूरसंचार सेवा प्रदाताओं के साथ समन्वय आवश्यक है ताकि लेनदेन समय पर पूरा हो सके।",
]

LONG_TEMPLATE_POOLS = {
    "PNR_BOOKING_TRANSACTION": LONG_PNR_BOOKING_TEMPLATES,
    "BANKING_OTP_TRANSFER": LONG_BANKING_OTP_TEMPLATES,
    "ECOMMERCE_ORDER_PINCODE": LONG_ECOMMERCE_ORDER_TEMPLATES,
    "HEALTHCARE_APPOINTMENT_BILL": LONG_HEALTHCARE_APPOINTMENT_TEMPLATES,
    "GOVT_PF_AADHAAR_PENSION": LONG_GOVT_PF_AADHAAR_TEMPLATES,
    "TELECOM_BROADBAND_BILL": LONG_TELECOM_BROADBAND_TEMPLATES,
    "LEGAL_PROPERTY_TAX": LONG_LEGAL_PROPERTY_TEMPLATES,
}

LONG_DISFLUENT_POOLS = {
    "amount": LONG_DISFLUENT_AMOUNT_TEMPLATES,
    "date_time": LONG_DISFLUENT_TIME_TEMPLATES,
    "code": LONG_DISFLUENT_CODE_TEMPLATES,
}
