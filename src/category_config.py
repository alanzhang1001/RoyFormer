"""Shared Dominick's category configuration for public reproduction scripts."""

from __future__ import annotations

from _paths import REAL_DIR


CATEGORY_SPECS = {
    "analgesics": ("ana", "Analgesics"),
    "beer": ("ber", "Beer"),
    "bottled_juices": ("bjc", "Bottled Juices"),
    "cheeses": ("che", "Cheeses"),
    "cigarettes": ("cig", "Cigarettes"),
    "cookies": ("coo", "Cookies"),
    "front_end_candies": ("fec", "Front-end Candies"),
    "frozen_entrees": ("fre", "Frozen Entrees"),
    "cereal": ("cer", "Cereal"),
    "sdr": ("sdr", "Soft Drinks"),
    "sna": ("sna", "Salty Snacks"),
    "laundry": ("lnd", "Laundry Detergents"),
    "dish": ("did", "Dish Detergent"),
    "fabric": ("fsf", "Fabric Softeners"),
    "oatmeal": ("oat", "Oatmeal"),
    "soup": ("cso", "Canned Soup"),
    "crackers": ("cra", "Crackers"),
    "frozen_dinners": ("frd", "Frozen Dinners"),
    "frozen_juices": ("frj", "Frozen Juices"),
    "grooming": ("gro", "Grooming Products"),
    "bath": ("bat", "Bath Soap"),
    "paper_towels": ("ptw", "Paper Towels"),
    "shampoos": ("sha", "Shampoos"),
    "soaps": ("soa", "Soaps"),
    "toothbrushes": ("tbr", "Toothbrushes"),
    "canned_tuna": ("tna", "Canned Tuna"),
    "toothpastes": ("tpa", "Toothpastes"),
    "bathroom_tissues": ("tti", "Bathroom Tissues"),
}


CATEGORIES = {
    key: REAL_DIR / "dominicks" / f"{code}_top20"
    for key, (code, _) in CATEGORY_SPECS.items()
}

