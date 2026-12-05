"""12-Domain Knowledge Base structured into semantically grounded service clusters.

Each cluster guarantees that organizations, products, conversational archetypes,
and realistic financial amounts strictly match real-world context (e.g. no hospital
doing sofa dry cleaning, and no broadband bill costing crores).
"""
from __future__ import annotations

DOMAIN_CODEBOOK = {
    "Financial/Banking/UPI": {
        "weight": 35,
        "clusters": [
            {
                "orgs": [
                    "भारतीय स्टेट बैंक", "पंजाब नेशनल बैंक", "एचडीएफसी बैंक", "आईसीआईसीआई बैंक",
                    "बैंक ऑफ़ बड़ौदा", "कोटक महिंद्रा बैंक", "एक्सिस बैंक", "केनरा बैंक",
                    "यूनियन बैंक ऑफ़ इंडिया", "बैंक ऑफ़ इंडिया", "इंडसइंड बैंक", "आईडीएफसी फर्स्ट बैंक"
                ],
                "products": [
                    "फिक्स्ड डिपॉजिट", "किसान क्रेडिट कार्ड", "गृह ऋण", "क्रेडिट कार्ड बिल",
                    "चेक बुक रिक्वेस्ट", "नेट बैंकिंग पासवर्ड", "ओवरड्राफ्ट सुविधा", "आरटीजीएस ट्रांसफर",
                    "पर्सनल लोन ईएमआई"
                ],
                "archetypes": ["BANKING_OTP_TRANSFER", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "banking_transfer"
            },
            {
                "orgs": ["फोनपे", "गूगल पे", "पेटीएम पेमेंट्स बैंक", "भारतपे", "क्रेड", "मोबिक्विक"],
                "products": ["यूपीआई ऑटोपे", "क्यूआर कोड पेमेंट", "वॉलेट बैलेंस ट्रांसफर", "यूपीआई पिन रिसेट"],
                "archetypes": ["BANKING_OTP_TRANSFER", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "banking_transfer"
            },
            {
                "orgs": ["भारतीय जीवन बीमा निगम", "एसबीआई लाइफ", "एचडीएफसी लाइफ", "स्टार हेल्थ इंश्योरेंस", "पॉलिसीबाज़ार"],
                "products": ["टर्म लाइफ इंश्योरेंस", "हेल्थ इंश्योरेंस क्लेम", "वार्षिक प्रीमियम रसीद", "पॉलिसी सरेंडर वैल्यू"],
                "archetypes": ["BANKING_OTP_TRANSFER", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "banking_transfer"
            },
            {
                "orgs": ["ज़ेरोधा", "ग्रो", "अपस्टॉक्स", "एंजेल वन"],
                "products": ["डीमैट अकाउंट", "म्यूचुअल फंड एसआईपी", "शेयर ट्रेडिंग पोर्टफोलियो"],
                "archetypes": ["BANKING_OTP_TRANSFER", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "banking_transfer"
            }
        ]
    },
    "Daily Life / General Conversation": {
        "weight": 30,
        "clusters": [
            {
                "orgs": ["रेजिडेंट वेलफेयर एसोसिएशन", "हाउसिंग सोसाइटी कार्यालय"],
                "products": ["सोसाइटी मेंटेनेंस चार्ज", "मकान का किराया", "क्लबहाउस बुकिंग शुल्क", "पार्किंग स्लॉट आवंटन"],
                "archetypes": ["TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["नगर निगम जल बोर्ड", "स्थानीय जल आपूर्ति केंद्र"],
                "products": ["पानी का बिल", "पानी का नया मीटर कनेक्शन", "सीवर लाइन सफाई शुल्क"],
                "archetypes": ["TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["इंद्रप्रस्थ गैस लिमिटेड", "महानगर गैस लिमिटेड", "गुजरात गैस"],
                "products": ["पीएनजी पाइपलाइन गैस बिल", "गैस मीटर की जांच", "रसोई गैस नया कनेक्शन"],
                "archetypes": ["TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["डेयरी मिल्क बूथ", "स्थानीय किराना भंडार"],
                "products": ["दूध का मासिक हिसाब", "महीने का राशन बिल", "घरेलू किराना सामान"],
                "archetypes": ["ECOMMERCE_ORDER_PINCODE", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            }
        ]
    },
    "E-commerce / Grocery / Food": {
        "weight": 25,
        "clusters": [
            {
                "orgs": ["ज़ोमैटो", "स्विगी"],
                "products": ["रेस्टोरेंट खाना ऑर्डर", "पार्टी मील कॉम्बो", "फूड डिलीवरी पैकेज"],
                "archetypes": ["ECOMMERCE_ORDER_PINCODE", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "ecommerce_food"
            },
            {
                "orgs": ["ब्लिंकिट", "ज़ेप्टो", "स्विगी इंस्टामार्ट", "बिगबास्केट", "जियोमार्ट"],
                "products": ["ताज़ा सब्ज़ी और फल", "मसाले और दालों का पैकेट", "रसोई ग्रोसरी डिलीवरी", "दैनिक नाश्ते का सामान"],
                "archetypes": ["ECOMMERCE_ORDER_PINCODE", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "ecommerce_food"
            },
            {
                "orgs": ["अमेज़न इंडिया", "फ्लिपकार्ट", "मीशो", "मिंत्रा", "अजियो"],
                "products": ["स्मार्टफोन रिप्लेसमेंट", "कॉटन बेडशीट", "लैपटॉप बैकपैक", "स्पोर्ट्स शूज़", "फैशन परिधान"],
                "archetypes": ["ECOMMERCE_ORDER_PINCODE", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "ecommerce_food"
            },
            {
                "orgs": ["क्रोमा", "विजय सेल्स", "रिलायंस डिजिटल"],
                "products": ["इलेक्ट्रिक केतली", "ब्लूटूथ हेडफ़ोन", "स्मार्टवॉच", "किचन मिक्सर ग्राइंडर"],
                "archetypes": ["ECOMMERCE_ORDER_PINCODE", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "ecommerce_food"
            },
            {
                "orgs": ["टाटा वनएमजी", "फार्मईज़ी", "अपोलो फार्मेसी"],
                "products": ["मधुमेह की दवाइयों का ऑर्डर", "रक्तचाप की गोलियां", "हेल्थ सप्लीमेंट टॉनिक"],
                "archetypes": ["ECOMMERCE_ORDER_PINCODE", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "ecommerce_food"
            }
        ]
    },
    "Travel / Hospitality / Tourism": {
        "weight": 20,
        "clusters": [
            {
                "orgs": ["इंडियन रेलवे केटरिंग एंड टूरिज्म कॉर्पोरेशन"],
                "products": ["तत्काल एसी ट्रेन टिकट", "स्लीपर क्लास रिजर्वेशन", "वेटिंग लिस्ट टिकट पुष्टि"],
                "archetypes": ["PNR_BOOKING_TRANSACTION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "travel"
            },
            {
                "orgs": ["इंडिगो एयरलाइंस", "एयर इंडिया", "स्पाइसजेट", "अकासा एयर"],
                "products": ["हवाई यात्रा बोर्डिंग पास", "घरेलू उड़ान टिकट", "प्रीमियम सीट और मील"],
                "archetypes": ["PNR_BOOKING_TRANSACTION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "travel"
            },
            {
                "orgs": ["मेकमाईट्रिप", "गोआईबीबो", "ईज़माईट्रिप", "यात्रा डॉट कॉम"],
                "products": ["होटल रूम बुकिंग", "हिल स्टेशन हॉलिडे पैकेज", "ट्रैवल कैंसिलेशन रिफंड"],
                "archetypes": ["PNR_BOOKING_TRANSACTION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "travel"
            },
            {
                "orgs": ["रेडबस", "अभिबस"],
                "products": ["वोल्वो स्लीपर बस टिकट", "इंटर-सिटी बस सीट"],
                "archetypes": ["PNR_BOOKING_TRANSACTION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "travel"
            },
            {
                "orgs": ["उबर इंडिया", "ओला कैब्स", "रैपिडो"],
                "products": ["एयरपोर्ट टैक्सी राइड फेयर", "आउटस्टेशन कैब बुकिंग"],
                "archetypes": ["PNR_BOOKING_TRANSACTION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "travel"
            }
        ]
    },
    "Healthcare / Medical": {
        "weight": 20,
        "clusters": [
            {
                "orgs": [
                    "अखिल भारतीय आयुर्विज्ञान संस्थान", "अपोलो हॉस्पिटल्स", "मैक्स सुपर स्पेशलिटी हॉस्पिटल",
                    "फोर्टिस हेल्थकेयर", "मेदांता द मेडिसिटी", "मणिपाल हॉस्पिटल्स", "नारायण हेल्थ", "सर गंगा राम अस्पताल"
                ],
                "products": [
                    "ओपीडी डॉक्टर परामर्श", "आईसीयू बेड चार्ज", "सर्जरी एस्टीमेट कोटेशन",
                    "कैशलेस मेडिक्लेम प्री-ऑथराइजेशन", "कार्डियोलॉजी जांच पैकेज"
                ],
                "archetypes": ["HEALTHCARE_APPOINTMENT_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "hospital_surgery"
            },
            {
                "orgs": ["डॉ लाल पैथलैब्स", "मेट्रोपोलिस हेल्थकेयर", "थायरोकेयर", "एसआरएल डायग्नोस्टिक्स"],
                "products": ["संपूर्ण रक्त जांच प्रोफाइल", "थायरॉयड प्रोफाइल टेस्ट", "एमआरआई स्कैन रिपोर्ट", "अल्ट्रासाउंड जांच"],
                "archetypes": ["HEALTHCARE_APPOINTMENT_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "diagnostic"
            }
        ]
    },
    "Governance / Public Services / Schemes": {
        "weight": 18,
        "clusters": [
            {
                "orgs": ["कर्मचारी भविष्य निधि संगठन", "कर्मचारी राज्य बीमा निगम"],
                "products": ["ईपीएफ निकासी अनुरोध", "पेंशन क्लेम फॉर्म उन्नीस", "मासिक ईपीएफ पासबुक"],
                "archetypes": ["GOVT_PF_AADHAAR_PENSION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "loan_property_govt"
            },
            {
                "orgs": ["भारतीय विशिष्ट पहचान प्राधिकरण"],
                "products": ["आधार कार्ड बायोमेट्रिक अपडेट", "आधार पता संशोधन शुल्क", "ई-आधार डाउनलोड सत्यापन"],
                "archetypes": ["GOVT_PF_AADHAAR_PENSION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["पासपोर्ट सेवा केंद्र"],
                "products": ["तत्काल पासपोर्ट री-इश्यू", "नए पासपोर्ट का आवेदन शुल्क", "पुलिस वेरिफिकेशन अपॉइंटमेंट"],
                "archetypes": ["GOVT_PF_AADHAAR_PENSION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["सड़क परिवहन एवं राजमार्ग मंत्रालय"],
                "products": ["ड्राइविंग लाइसेंस रिन्यूअल", "गाड़ी का आरसी ट्रांसफर शुल्क", "हाई सिक्योरिटी नंबर प्लेट"],
                "archetypes": ["GOVT_PF_AADHAAR_PENSION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["प्रधानमंत्री किसान सम्मान निधि", "राष्ट्रीय स्वास्थ्य प्राधिकरण आयुष्मान भारत"],
                "products": ["किसान सम्मान निधि किस्त", "आयुष्मान गोल्डन कार्ड", "राशन कार्ड ई-केवाईसी सत्यापन"],
                "archetypes": ["GOVT_PF_AADHAAR_PENSION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            }
        ]
    },
    "Telecom / Utilities": {
        "weight": 15,
        "clusters": [
            {
                "orgs": ["रिलायंस जियो", "भारती एयरटेल", "वोडाफोन आइडिया", "भारत संचार निगम लिमिटेड"],
                "products": ["फाइबर ब्रॉडबैंड प्लान", "पोस्टपेड बिल पेमेंट", "सिम कार्ड पोर्टेबिलिटी", "ई-सिम एक्टिवेशन"],
                "archetypes": ["TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["टाटा प्ले", "डिश टीवी"],
                "products": ["डीटीएच मासिक रिचार्ज", "एचडी सेट टॉप बॉक्स रिप्लेसमेंट"],
                "archetypes": ["TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["टाटा पावर", "बीएसईएस राजधानी पावर", "अदानी इलेक्ट्रिसिटी", "राज्य विद्युत वितरण निगम"],
                "products": ["बिजली का मासिक बिल", "स्मार्ट मीटर रीडिंग", "बिजली लोड बढ़वाने का आवेदन"],
                "archetypes": ["TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            }
        ]
    },
    "Education / EdTech": {
        "weight": 12,
        "clusters": [
            {
                "orgs": ["राष्ट्रीय परीक्षा एजेंसी", "केंद्रीय माध्यमिक शिक्षा बोर्ड", "संघ लोक सेवा आयोग"],
                "products": ["जेईई मेन आवेदन फॉर्म", "नीट परीक्षा एडमिट कार्ड", "बोर्ड परीक्षा री-चेकिंग शुल्क"],
                "archetypes": ["GOVT_PF_AADHAAR_PENSION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["विश्वविद्यालय अनुदान आयोग", "इग्नू", "आईआईटी बॉम्बे", "आईआईटी दिल्ली", "आईआईटी मद्रास"],
                "products": ["सेमेस्टर परीक्षा फीस", "कॉलेज हॉस्टल अलॉटमेंट", "माइग्रेशन सर्टिफिकेट"],
                "archetypes": ["BANKING_OTP_TRANSFER", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["फिजिक्स वाला", "अनएकेडमी", "एलन करियर इंस्टीट्यूट", "आकाश इंस्टीट्यूट"],
                "products": ["कोचिंग टेस्ट सीरीज", "फाउंडेशन कोर्स ईएमआई", "वार्षिक क्लासरूम कोचिंग फीस"],
                "archetypes": ["BANKING_OTP_TRANSFER", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "travel"
            }
        ]
    },
    "News / Current Affairs": {
        "weight": 10,
        "clusters": [
            {
                "orgs": ["प्रेस सूचना ब्यूरो", "संसद टीवी", "दूरदर्शन समाचार", "आकाशवाणी समाचार"],
                "products": ["केंद्रीय बजट सत्र घोषणा", "संसद कार्यवाही प्रसारण", "विशेष प्रेस वार्ता बुलेटिन"],
                "archetypes": ["DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "loan_property_govt"
            },
            {
                "orgs": ["भारतीय रिजर्व बैंक प्रेस सेल", "नीति आयोग", "भारतीय प्रतिभूति और विनिमय बोर्ड", "भारत निर्वाचन आयोग"],
                "products": ["खुदरा महंगाई दर रिपोर्ट", "विधानसभा चुनाव आचार संहिता", "विदेशी मुद्रा भंडार आंकड़े", "जीडीपी विकास दर अनुमान"],
                "archetypes": ["DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "loan_property_govt"
            }
        ]
    },
    "Legal / Administrative": {
        "weight": 8,
        "clusters": [
            {
                "orgs": [
                    "सुप्रीम कोर्ट ऑफ़ इंडिया", "दिल्ली हाईकोर्ट", "इलाहाबाद हाईकोर्ट", "बॉम्बे हाईकोर्ट",
                    "जिला एवं सत्र न्यायालय", "राष्ट्रीय कंपनी कानून न्यायाधिकरण", "राष्ट्रीय हरित अधिकरण"
                ],
                "products": ["अग्रिम ज़मानत याचिका", "कोर्ट फीस चालान", "लीगल नोटिस तामील", "रिट याचिका सुनवाई"],
                "archetypes": ["LEGAL_PROPERTY_TAX", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "loan_property_govt"
            },
            {
                "orgs": ["सब-रजिस्ट्रार कार्यालय", "राष्ट्रीय उपभोक्ता विवाद निवारण आयोग", "स्थानीय पुलिस थाना"],
                "products": ["रेंट एग्रीमेंट रजिस्ट्रेशन", "स्टैंप ड्यूटी चालान", "उपभोक्ता फोरम शिकायत", "पावर ऑफ़ अटॉर्नी पंजीकरण"],
                "archetypes": ["LEGAL_PROPERTY_TAX", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "loan_property_govt"
            }
        ]
    },
    "Culture / Religion / Sports": {
        "weight": 5,
        "clusters": [
            {
                "orgs": [
                    "तिरुमाला तिरुपति देवस्थानम", "श्री काशी विश्वनाथ मंदिर ट्रस्ट", "माता वैष्णो देवी श्राइन बोर्ड",
                    "शिरडी साईं बाबा संस्थान ट्रस्ट", "श्री जगन्नाथ मंदिर प्रशासन", "सोमनाथ ट्रस्ट"
                ],
                "products": ["वीआईपी दर्शन टिकट", "पूजा संकल्प रसीद", "धर्मशाला कमरा बुकिंग", "विशेष प्रसादम कूपन"],
                "archetypes": ["PNR_BOOKING_TRANSACTION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["भारतीय क्रिकेट कंट्रोल बोर्ड", "इंडियन प्रीमियर लीग", "भारतीय ओलंपिक संघ"],
                "products": ["स्टेडियम स्टैंड पास", "आईपीएल मैच टिकट", "वार्षिक मैराथन रजिस्ट्रेशन"],
                "archetypes": ["PNR_BOOKING_TRANSACTION", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "travel"
            }
        ]
    },
    "Mixed / Miscellaneous": {
        "weight": 5,
        "clusters": [
            {
                "orgs": ["ब्लू डार्ट एक्सप्रेस", "दिल्लीवरी", "डीटीडीसी कोरियर", "गति लिमिटेड"],
                "products": ["स्पीड पोस्ट पार्सल रसीद", "एक्सप्रेस कूरियर डिलीवरी शुल्क", "दस्तावेज़ शिपिंग बिल"],
                "archetypes": ["ECOMMERCE_ORDER_PINCODE", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["अग्रवाल पैकर एंड मूवर्स"],
                "products": ["घर का सामान शिफ्टिंग कोटेशन", "ऑफिस फर्नीचर लोडिंग शुल्क"],
                "archetypes": ["ECOMMERCE_ORDER_PINCODE", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "travel"
            },
            {
                "orgs": ["मारुति सुजुकी सर्विस सेंटर", "हुंडई मोटर वर्कशॉप"],
                "products": ["गाड़ी की फुल सर्विसिंग", "कार का एक्सीडेंटल बीमा क्लेम सर्वे", "इंजन ऑयल रिप्लेसमेंट"],
                "archetypes": ["ECOMMERCE_ORDER_PINCODE", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "travel"
            },
            {
                "orgs": ["पेट केयर वेटरनरी क्लिनिक"],
                "products": ["कुत्ते का वैक्सीनेशन कार्ड", "पालतू जानवर का हेल्थ चेकअप"],
                "archetypes": ["HEALTHCARE_APPOINTMENT_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            },
            {
                "orgs": ["क्लब फिटनेस जिम"],
                "products": ["एनुअल जिम मेंबरशिप", "पर्सनल ट्रेनर फीस"],
                "archetypes": ["BANKING_OTP_TRANSFER", "DISFLUENT_SELF_REPAIR_DELAYS"],
                "currency_context": "utility"
            }
        ]
    }
}

# Ensure backwards-compatibility for legacy consumers expecting flat orgs/products
for _dom_key, _info in DOMAIN_CODEBOOK.items():
    _all_orgs: list[str] = []
    _all_prods: list[str] = []
    for _c in _info["clusters"]:
        _all_orgs.extend(_c["orgs"])
        _all_prods.extend(_c["products"])
    _info["orgs"] = list(dict.fromkeys(_all_orgs))
    _info["products"] = list(dict.fromkeys(_all_prods))
    _info["verbs"] = ["... सत्यापित कर दिया गया है", "... प्रोसेस कर दिया गया है"]
