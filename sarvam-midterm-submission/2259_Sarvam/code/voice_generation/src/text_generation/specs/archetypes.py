"""Structured archetype specification builder for dual-tier audio yield.

Uses multi-template pools (108+ standard + 84+ long syntactic frames) and semantically
grounded service clusters for organic sentence variety matching LLM-level diversity while
maintaining 100% Devanagari purity, realistic economic scales, and deterministic entity ground truth.

Tiers:
  - "standard" (default): 28-68 words → 10-30s audio (60% of corpus)
  - "long":               60-120 words → 30-50s audio (40% of corpus)
"""
from __future__ import annotations

import random
import string
from functools import lru_cache
from typing import Any

from ..codebook.disfluencies import FILLERS, REPAIRS
from ..codebook.domains import DOMAIN_CODEBOOK
from ..gazetteers.cities import CITIES
from ..gazetteers.names import PERSONAL_NAMES
from ..gazetteers.temporal import get_random_hindi_date, get_random_hindi_time, DAYS_OF_WEEK
from ..numbers.generator import get_random_hindi_number
from .templates import TEMPLATE_POOLS, DISFLUENT_POOLS, LONG_TEMPLATE_POOLS, LONG_DISFLUENT_POOLS


_DOMAIN_NAMES = list(DOMAIN_CODEBOOK.keys())
_DOMAIN_WEIGHTS = [DOMAIN_CODEBOOK[d]["weight"] for d in _DOMAIN_NAMES]


def _num(mode: str, ctx: bool = False):
    """Entity factory: a spoken number of `mode`; ctx=True passes the cluster's currency context."""
    if ctx:
        return lambda spec: get_random_hindi_number(mode, context=spec["currency_context"])
    return lambda spec: get_random_hindi_number(mode)


_AMOUNT = _num("currency", ctx=True)
_DAY = lambda spec: random.choice(DAYS_OF_WEEK)
_DATE = lambda spec: get_random_hindi_date()
_TIME = lambda spec: get_random_hindi_time()
_DEST_CITY = lambda spec: random.choice([c for c in CITIES if c != spec["city"]])

# Per archetype: entities to draw, in order (the order fixes the random stream, so keep it),
# then extra entities for the long tier. The template is drawn after all entities.
_ARCHETYPE_ENTITIES: dict[str, tuple[tuple[tuple[str, Any], ...], tuple[tuple[str, Any], ...]]] = {
    "PNR_BOOKING_TRANSACTION": (
        (("pnr_num", _num("pnr")), ("amount", _AMOUNT), ("train_no", _num("train_no")), ("dest_city", _DEST_CITY)),
        (("pnr_num2", _num("pnr")),),
    ),
    "BANKING_OTP_TRANSFER": (
        (("otp_num", _num("otp")), ("account_num", _num("digits")), ("amount", _AMOUNT)),
        (("otp_num2", _num("otp")),),
    ),
    "ECOMMERCE_ORDER_PINCODE": ((("pincode", _num("pincode")), ("amount", _AMOUNT), ("day", _DAY)), ()),
    "HEALTHCARE_APPOINTMENT_BILL": ((("amount", _AMOUNT), ("date_str", _DATE), ("time_str", _TIME)), ()),
    "GOVT_PF_AADHAAR_PENSION": ((("uan_num", _num("digits")), ("amount", _AMOUNT), ("day", _DAY)), ()),
    "TELECOM_BROADBAND_BILL": ((("meter_num", _num("digits")), ("amount", _AMOUNT), ("time_str", _TIME)), ()),
    "LEGAL_PROPERTY_TAX": ((("case_num", _num("digits")), ("amount", _AMOUNT), ("date_str", _DATE)), ()),
}

# Self-repair modes: (trap key, final key, value factory). The final value is redrawn until it differs.
_REPAIR_MODES: dict[str, tuple[str, str, Any]] = {
    "amount": ("trap_amount", "final_amount", _AMOUNT),
    "date_time": ("trap_time", "final_time", _TIME),
    "code": ("trap_code", "final_code", _num("otp")),
}


@lru_cache(maxsize=1024)
def _template_fields(template: str) -> frozenset[str]:
    return frozenset(f for _, f, _, _ in string.Formatter().parse(template) if f)


def _fill(spec: dict[str, Any], template: str) -> None:
    spec["fallback"] = template.format(**spec)
    spec["template_fields"] = _template_fields(template)


def generate_edge_case_spec(tier: str = "standard") -> dict[str, Any]:
    """Builds a structured specification for a multi-sentence conversational turn.

    Args:
        tier: Duration tier — "standard" (10-30s) or "long" (30-50s).

    Selects a coherent semantic cluster within a domain so that organizations,
    products, archetypes, and financial amounts strictly match real-world context.
    """
    selected_domain = random.choices(_DOMAIN_NAMES, weights=_DOMAIN_WEIGHTS, k=1)[0]

    dom_meta = DOMAIN_CODEBOOK[selected_domain]
    cluster = random.choice(dom_meta["clusters"])
    org = random.choice(cluster["orgs"])
    prod = random.choice(cluster["products"])
    city = random.choice(CITIES)
    name = random.choice(PERSONAL_NAMES)
    edge_type = random.choice(cluster["archetypes"])
    curr_ctx = cluster.get("currency_context", "general")

    spec: dict[str, Any] = {
        "domain": selected_domain,
        "org": org,
        "product": prod,
        "city": city,
        "name": name,
        "edge_type": edge_type,
        "sov_verb": "सत्यापित कर दिया गया है",
        "currency_context": curr_ctx,
        "tier": tier,
    }

    is_long = tier == "long"
    tpool = LONG_TEMPLATE_POOLS if is_long else TEMPLATE_POOLS
    dpool = LONG_DISFLUENT_POOLS if is_long else DISFLUENT_POOLS

    # For long tier, generate extra entities for richer multi-clause sentences
    if is_long:
        spec["name2"] = random.choice([n for n in PERSONAL_NAMES if n != name])
        spec["amount2"] = get_random_hindi_number("currency", context=curr_ctx)
        spec["date_str"] = get_random_hindi_date()
        spec["time_str"] = get_random_hindi_time()
        spec["day"] = random.choice(DAYS_OF_WEEK)

    if edge_type in _ARCHETYPE_ENTITIES:
        entities, long_extra = _ARCHETYPE_ENTITIES[edge_type]
        for key, make in entities + (long_extra if is_long else ()):
            spec[key] = make(spec)
        _fill(spec, random.choice(tpool[edge_type]))

    elif edge_type == "DISFLUENT_SELF_REPAIR_DELAYS":
        spec["fillers"] = random.sample(FILLERS, k=2)
        spec["repair_cue"] = random.choice(REPAIRS)
        repair_mode = random.choice(["amount", "date_time", "code"])
        spec["repair_mode"] = repair_mode

        # Flatten fillers for template formatting
        spec["filler_0"] = spec["fillers"][0]
        spec["filler_1"] = spec["fillers"][1]

        trap_key, final_key, make = _REPAIR_MODES[repair_mode]
        spec[trap_key] = make(spec)
        spec[final_key] = make(spec)
        while spec[final_key] == spec[trap_key]:
            spec[final_key] = make(spec)
        _fill(spec, random.choice(dpool[repair_mode]))

    return spec
