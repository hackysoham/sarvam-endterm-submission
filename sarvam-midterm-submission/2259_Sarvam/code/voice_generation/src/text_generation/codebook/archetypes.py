"""Semantic mapping of 12 domains to conversational interaction archetypes."""
from __future__ import annotations

DOMAIN_ARCHETYPES = {
    "Financial/Banking/UPI": ["BANKING_OTP_TRANSFER", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Daily Life / General Conversation": ["TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "E-commerce / Grocery / Food": ["ECOMMERCE_ORDER_PINCODE", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Travel / Hospitality / Tourism": ["PNR_BOOKING_TRANSACTION", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Healthcare / Medical": ["HEALTHCARE_APPOINTMENT_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Governance / Public Services / Schemes": ["GOVT_PF_AADHAAR_PENSION", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Telecom / Utilities": ["TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Education / EdTech": ["GOVT_PF_AADHAAR_PENSION", "BANKING_OTP_TRANSFER", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "News / Current Affairs": ["LEGAL_PROPERTY_TAX", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Legal / Administrative": ["LEGAL_PROPERTY_TAX", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Culture / Religion / Sports": ["PNR_BOOKING_TRANSACTION", "DISFLUENT_SELF_REPAIR_DELAYS"],
    "Mixed / Miscellaneous": ["ECOMMERCE_ORDER_PINCODE", "TELECOM_BROADBAND_BILL", "DISFLUENT_SELF_REPAIR_DELAYS"]
}
