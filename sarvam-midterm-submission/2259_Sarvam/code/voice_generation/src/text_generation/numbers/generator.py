"""Spoken numerical sequence generator for high-density Hindi entities with calibrated economic contexts."""
from __future__ import annotations

import random
from .engine import hindi_num2words, digits_to_words


def get_random_hindi_number(mode: str = "currency", context: str = "general") -> str:
    """Generates rich pan-Indian spoken numerical sequences in 100% Devanagari with context-aware ranges."""
    if mode == "currency":
        if context == "utility":
            # Broadband, DTH, electricity, water, gas: ₹350 to ₹9,500
            amt = random.choice([
                random.randint(350, 950),
                random.randint(1, 9) * 1000 + random.choice([0, 250, 500, 750, 800])
            ])
            return f"{hindi_num2words(amt)} रुपये"

        elif context == "ecommerce_food":
            # Food delivery, grocery, electronics, fashion: ₹250 to ₹45,000
            amt = random.choice([
                random.randint(250, 990),
                random.randint(1, 15) * 1000 + random.choice([0, 250, 499, 500, 800]),
                random.randint(16, 45) * 1000 + random.choice([0, 500])
            ])
            return f"{hindi_num2words(amt)} रुपये"

        elif context == "travel":
            # Train, flight, bus, hotel, cab: ₹350 to ₹28,000
            amt = random.choice([
                random.randint(350, 950),
                random.randint(1, 28) * 1000 + random.choice([0, 250, 500, 750])
            ])
            return f"{hindi_num2words(amt)} रुपये"

        elif context == "diagnostic":
            # Blood test, pathology, MRI scan, OPD consultation: ₹500 to ₹12,500
            amt = random.choice([
                random.randint(500, 950),
                random.randint(1, 12) * 1000 + random.choice([0, 500])
            ])
            return f"{hindi_num2words(amt)} रुपये"

        elif context == "hospital_surgery":
            # Inpatient admission, surgery estimate, cashless claim: ₹25,000 to ₹12,50,000
            choice = random.choice(["thousand", "lakh", "fraction_lakh"])
            if choice == "thousand":
                amt = random.randint(25, 95) * 1000
                return f"{hindi_num2words(amt)} रुपये"
            elif choice == "fraction_lakh":
                prefix = random.choice(["सवा", "डेढ़", "ढाई", "साढ़े तीन", "साढ़े चार", "पौने पाँच"])
                return f"{prefix} लाख रुपये"
            else:
                lakhs = random.randint(2, 12)
                return f"{hindi_num2words(lakhs)} लाख रुपये"

        elif context == "banking_transfer":
            # UPI, NEFT, personal transfer: ₹1,000 to ₹2,50,000
            choice = random.choice(["thousand", "lakh", "fraction_lakh"])
            if choice == "thousand":
                amt = random.randint(1, 95) * 1000 + random.choice([0, 500])
                return f"{hindi_num2words(amt)} रुपये"
            elif choice == "fraction_lakh":
                prefix = random.choice(["सवा", "डेढ़", "ढाई"])
                return f"{prefix} लाख रुपये"
            else:
                lakhs = random.randint(1, 3)
                return f"{hindi_num2words(lakhs)} लाख रुपये"

        elif context == "loan_property_govt":
            # PF withdrawal, home loan, stamp duty, court fee, pension: ₹45,000 to ₹45,00,000
            choice = random.choice(["thousand", "lakh", "fraction_lakh"])
            if choice == "thousand":
                amt = random.randint(45, 95) * 1000
                return f"{hindi_num2words(amt)} रुपये"
            elif choice == "fraction_lakh":
                prefix = random.choice(["सवा", "डेढ़", "ढाई", "साढ़े तीन", "साढ़े चार", "साढ़े सात", "साढ़े बारह"])
                return f"{prefix} लाख रुपये"
            else:
                lakhs = random.randint(2, 45)
                return f"{hindi_num2words(lakhs)} लाख रुपये"

        else:
            # Calibrated general currency: ₹1,000 to ₹95,000
            amt = random.randint(1, 95) * 1000 + random.choice([0, 500])
            return f"{hindi_num2words(amt)} रुपये"

    elif mode == "percentage":
        whole = random.randint(5, 18)
        frac = random.choice(["पाँच", "दो पाँच", "सात पाँच"])
        return f"{hindi_num2words(whole)} दशमलव {frac} प्रतिशत"

    elif mode == "pnr":
        # 10-digit Indian Railways / Flight PNR
        digits = "".join([str(random.randint(1 if i == 0 else 0, 9)) for i in range(10)])
        return digits_to_words(digits)

    elif mode == "pincode":
        # 6-digit Indian Postal PIN Code (Zones 1-8)
        digits = "".join([str(random.randint(1, 8))] + [str(random.randint(0, 9)) for _ in range(5)])
        return digits_to_words(digits)

    elif mode == "otp":
        # 4-digit or 6-digit Banking/E-commerce OTP
        length = random.choice([4, 6])
        digits = "".join([str(random.randint(0, 9)) for _ in range(length)])
        return digits_to_words(digits)

    elif mode == "train_no":
        # 5-digit Indian Railways train number
        digits = "".join([str(random.randint(1, 2))] + [str(random.randint(0, 9)) for _ in range(4)])
        return digits_to_words(digits)

    elif mode == "digits":
        # 8-10 digit account / transaction / meter / policy number
        digits = "".join([str(random.randint(0, 9)) for _ in range(random.choice([8, 10]))])
        return digits_to_words(digits)

    return f"{hindi_num2words(random.randint(10, 999))}"
