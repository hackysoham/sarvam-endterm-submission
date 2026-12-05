"""Temporal entities (Months, Days of Week, Times of Day) and spoken generators."""
from __future__ import annotations

import random
from ..numbers.engine import HINDI_0_TO_99

MONTHS = [
    "जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून",
    "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"
]

DAYS_OF_WEEK = [
    "सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"
]

TIMES_OF_DAY = [
    "सुबह नौ बजे", "सुबह दस बजे", "सुबह ग्यारह बजकर तीस मिनट पर",
    "दोपहर बारह बजे", "दोपहर दो बजकर पंद्रह मिनट पर", "दोपहर तीन बजे",
    "शाम पाँच बजे", "शाम छह बजकर तीस मिनट पर", "रात आठ बजे"
]


def get_random_hindi_date() -> str:
    """Returns spoken date like 'सत्रह नवंबर दो हज़ार चौबीस'."""
    day = random.randint(1, 28)
    month = random.choice(MONTHS)
    year = random.choice(["दो हज़ार चौबीस", "दो हज़ार पच्चीस"])
    return f"{HINDI_0_TO_99[day]} {month} {year}"


def get_random_hindi_time() -> str:
    """Returns spoken clock time like 'सुबह ग्यारह बजकर तीस मिनट पर'."""
    return random.choice(TIMES_OF_DAY)
