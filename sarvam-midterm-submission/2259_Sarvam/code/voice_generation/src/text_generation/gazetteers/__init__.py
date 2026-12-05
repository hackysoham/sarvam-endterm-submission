"""Gazetteers submodule for Pan-Indian entities."""
from .cities import CITIES
from .names import PERSONAL_NAMES
from .temporal import DAYS_OF_WEEK, MONTHS, TIMES_OF_DAY, get_random_hindi_date, get_random_hindi_time

__all__ = [
    "CITIES",
    "PERSONAL_NAMES",
    "MONTHS",
    "DAYS_OF_WEEK",
    "TIMES_OF_DAY",
    "get_random_hindi_date",
    "get_random_hindi_time",
]
