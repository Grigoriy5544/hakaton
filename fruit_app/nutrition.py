from dataclasses import dataclass


@dataclass(frozen=True)
class Reference:
    fdc_id: int
    mass_g: int
    kcal: float
    protein_g: float
    fat_g: float
    carbs_g: float


# USDA SR Legacy, April 2018. Масса порции в граммах, остальные значения на 100 г.
REFERENCE = {
    "apple": Reference(171688, 182, 52, .26, .17, 13.81),
    "banana": Reference(173944, 118, 89, 1.09, .33, 22.84),
    "pear": Reference(169118, 178, 57, .36, .14, 15.23),
    "orange": Reference(169097, 131, 47, .94, .12, 11.75),
}


def estimate(counts):
    totals = dict.fromkeys(("mass_g", "kcal", "protein_g", "fat_g", "carbs_g"), 0.0)
    for label, item in REFERENCE.items():
        mass = counts[label] * item.mass_g
        totals["mass_g"] += mass
        for key in ("kcal", "protein_g", "fat_g", "carbs_g"):
            totals[key] += mass / 100 * getattr(item, key)
    return {key: round(value, 2) for key, value in totals.items()}
