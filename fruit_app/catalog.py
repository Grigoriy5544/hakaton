from dataclasses import dataclass


@dataclass(frozen=True)
class Fruit:
    id: int
    singular: str
    plural: str
    color: str


FRUITS = {
    "apple": Fruit(1, "Яблоко", "Яблоки", "#aa3b43"),
    "banana": Fruit(2, "Банан", "Бананы", "#846009"),
    "pear": Fruit(3, "Груша", "Груши", "#427330"),
    "orange": Fruit(4, "Апельсин", "Апельсины", "#ae4d12"),
}
