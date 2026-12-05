"""Verbatim first-person prompt builder for LLM generation."""
from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """You are an Indian speaker creating verbatim conversational Hindi audio scripts (IndicVoices Level 1).
You MUST speak directly as the customer/speaker in FIRST PERSON ("मैं", "मुझे", "मेरा", "हमने").
CRITICAL:
1. NEVER narrate or describe. NEVER write "स्पीकर ने कहा", "यूज़र ने बोला", "पेशेंट ने बताया". Speak directly!
2. 100% Devanagari script. 0 English/Latin letters (no a-z, A-Z).
3. 0 Arabic or Devanagari digits (no 0-9, ०-९). All numbers, PINs, PNRs, and OTPs must be written out in full Hindi words.
4. Output a multi-sentence connected dialogue (2-3 connected sentences) of 38-55 words ending in '।'.
5. Natural spoken Hindi grammar only. Return ONLY the spoken dialogue. No quotes."""


def build_prompt(spec: dict[str, Any]) -> str:
    """Builds a constrained generation prompt from an archetype spec."""
    edge = spec["edge_type"]
    base = f"Context: {spec['org']} ({spec['city']}) - {spec['product']}.\n"
    if edge == "PNR_BOOKING_TRANSACTION":
        return base + (
            f"You are the traveler speaking in first-person ('मैंने' / 'हमारा').\n"
            f"Mention journey from {spec['city']} to {spec['dest_city']}, train number '{spec['train_no']}', "
            f"10-digit PNR sequence '{spec['pnr_num']}', amount '{spec['amount']}', and person '{spec['name']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "BANKING_OTP_TRANSFER":
        return base + (
            f"You are the bank customer speaking in first-person ('मैंने' / 'मेरे').\n"
            f"State transfer of '{spec['amount']}' to '{spec['name']}', OTP '{spec['otp_num']}', and account '{spec['account_num']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "ECOMMERCE_ORDER_PINCODE":
        return base + (
            f"You are the buyer speaking in first-person ('हमने' / 'मेरा').\n"
            f"Mention order of '{spec['amount']}', delivery PIN code '{spec['pincode']}', day '{spec['day']}', and delivery agent '{spec['name']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "HEALTHCARE_APPOINTMENT_BILL":
        return base + (
            f"You are the patient/family member speaking in first-person ('मैंने' / 'हमारा').\n"
            f"Mention doctor '{spec['name']}', appointment date '{spec['date_str']}', time '{spec['time_str']}', and bill amount '{spec['amount']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "GOVT_PF_AADHAAR_PENSION":
        return base + (
            f"You are the citizen speaking in first-person ('मैंने' / 'हमारा').\n"
            f"Mention person '{spec['name']}', registration ID '{spec['uan_num']}', pension/claim amount '{spec['amount']}', and deadline day '{spec['day']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "TELECOM_BROADBAND_BILL":
        return base + (
            f"You are the broadband subscriber speaking in first-person ('हमारे' / 'हम').\n"
            f"Mention connection ID '{spec['meter_num']}', bill '{spec['amount']}', and service deadline '{spec['time_str']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "LEGAL_PROPERTY_TAX":
        return base + (
            f"You are the petitioner/party speaking in first-person ('हमने' / 'हमारा').\n"
            f"Mention person '{spec['name']}', amount '{spec['amount']}', case number '{spec['case_num']}', and hearing date '{spec['date_str']}'.\n"
            f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
        )
    elif edge == "DISFLUENT_SELF_REPAIR_DELAYS":
        clean_v = spec["sov_verb"].replace("...", "").strip()
        mode = spec.get("repair_mode", "amount")
        if mode == "amount":
            return base + (
                f"You are the customer speaking in first-person.\n"
                f"Naturally use fillers '{spec['fillers'][0]}' and '{spec['fillers'][1]}', "
                f"slip up on '{spec['trap_amount']}', immediately catch yourself with '{spec['repair_cue']}', "
                f"correct to '{spec['final_amount']}', and end with action '{clean_v}'.\n"
                f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
            )
        elif mode == "date_time":
            return base + (
                f"You are the customer speaking in first-person.\n"
                f"Naturally use fillers '{spec['fillers'][0]}' and '{spec['fillers'][1]}', "
                f"mention person '{spec['name']}', slip up on initial time '{spec['trap_time']}', "
                f"immediately catch yourself with '{spec['repair_cue']}', correct to new time '{spec['final_time']}', and end with action '{clean_v}'.\n"
                f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
            )
        else:
            return base + (
                f"You are the customer speaking in first-person.\n"
                f"Naturally use fillers '{spec['fillers'][0]}' and '{spec['fillers'][1]}', "
                f"mention transfer to '{spec['name']}', slip up on wrongly entered OTP code '{spec['trap_code']}', "
                f"immediately catch yourself with '{spec['repair_cue']}', correct to valid code '{spec['final_code']}', and end with action '{clean_v}'.\n"
                f"Output a 38-55 word natural 2-3 sentence Hindi dialogue ending in '।'. Zero Latin chars, zero digits, NO meta-commentary."
            )
    return base
