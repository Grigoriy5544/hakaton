from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from math import isfinite


SOURCE = "USDA FoodData Central · SR Legacy (2018)"
SOURCE_URL = "https://fdc.nal.usda.gov/download-datasets/"


@dataclass(frozen=True)
class Reference:
    fdc_id: int
    kcal: float
    protein_g: float
    fat_g: float
    carbs_g: float


# USDA SR Legacy, April 2018. Показатели на 100 г съедобной части.
REFERENCE = {
    "apple": Reference(171688, 52, .26, .17, 13.81),
    "banana": Reference(173944, 89, 1.09, .33, 22.84),
    "pear": Reference(169118, 57, .36, .14, 15.23),
    "orange": Reference(169097, 47, .94, .12, 11.75),
}


def calculate_portion(masses_g):
    """Масса каждого вида — вес всей его съедобной части в данной порции."""
    if masses_g.keys() != REFERENCE.keys() or any(
        type(m) not in (int, float) or not isfinite(m) or m < 0 for m in masses_g.values()
    ):
        raise ValueError("Ожидается неотрицательная масса для каждого из четырёх видов")
    precision = Decimal("0.01")
    grams = {label: Decimal(str(mass)).quantize(precision, rounding=ROUND_HALF_UP)
             for label, mass in masses_g.items()}
    totals = dict.fromkeys(("mass_g", "kcal", "protein_g", "fat_g", "carbs_g"), Decimal(0))
    for label, item in REFERENCE.items():
        mass = grams[label]
        totals["mass_g"] += mass
        for key in ("kcal", "protein_g", "fat_g", "carbs_g"):
            totals[key] += mass / 100 * Decimal(str(getattr(item, key)))
    return {
        "method": "manual", "masses_g": {label: float(mass) for label, mass in grams.items()},
        "source": SOURCE, "source_url": SOURCE_URL,
        **{key: float(value.quantize(precision, rounding=ROUND_HALF_UP)) for key, value in totals.items()},
    }
