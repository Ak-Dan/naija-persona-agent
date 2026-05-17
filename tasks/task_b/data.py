# Purpose: Provides a small offline catalog so Task B returns real ranked items in smoke tests.

from __future__ import annotations

from core.local_index import load_catalog
from core.retrieval import Document


OFFLINE_RECOMMENDATION_CATALOG: list[Document] = [
    Document(
        item_id="YELP-NG-LAGOS-001",
        title="Mainland Buka Jollof and Suya",
        text=(
            "Casual Lagos-Mainland Nigerian spot with smoky jollof, suya, quick service, "
            "and practical packaging for delivery."
        ),
        category="restaurant-nigerian",
        metadata={"city": "Lagos", "price_range": "mid-low", "nigerian_context": True},
    ),
    Document(
        item_id="YELP-NG-JOS-002",
        title="Jos Plateau Grill House",
        text=(
            "Northern Nigerian grill restaurant with suya, masa, rice dishes, reliable evening "
            "service, and local pickup around Ring Road."
        ),
        category="restaurant-nigerian",
        metadata={"city": "Jos", "price_range": "mid", "nigerian_context": True},
    ),
    Document(
        item_id="YELP-NG-ABUJA-003",
        title="Wuse West African Kitchen",
        text=(
            "West African restaurant near Wuse market with jollof, egusi, pepper soup, and "
            "family-style portions for group meals."
        ),
        category="restaurant-west-african",
        metadata={"city": "Abuja", "price_range": "mid", "nigerian_context": True},
    ),
    Document(
        item_id="AMZ-NG-PHONE-TECNO-001",
        title="Tecno Spark Battery-Focused Android Phone",
        text=(
            "Budget Android phone with 5000mAh battery, accessible repair ecosystem, dual SIM, "
            "and parts commonly available in Nigerian phone markets."
        ),
        category="electronics-phone",
        metadata={"price_tier": "budget", "repairability": "high", "battery": "strong"},
    ),
    Document(
        item_id="AMZ-NG-PHONE-INFINIX-002",
        title="Infinix Note Everyday Phone",
        text=(
            "Mid-range Android phone with long battery endurance, large display, and repair parts "
            "that technicians can usually source outside Lagos."
        ),
        category="electronics-phone",
        metadata={"price_tier": "mid", "repairability": "high", "battery": "strong"},
    ),
    Document(
        item_id="AMZ-NG-POWER-ANKER-003",
        title="Verified 20000mAh Power Bank",
        text=(
            "High-capacity power bank for outages, serial-number verification, stable USB ports, "
            "and enough reserve for repeated phone charging."
        ),
        category="electronics-accessory",
        metadata={"price_tier": "mid", "authenticity": "verify", "battery": "critical"},
    ),
    Document(
        item_id="AMZ-NG-LAPTOP-LENOVO-004",
        title="Repairable Business Laptop",
        text=(
            "Used business laptop option with durable keyboard, replaceable battery, and parts "
            "availability through common Nigerian repair markets."
        ),
        category="electronics-laptop",
        metadata={"price_tier": "mid", "tokunbo_relevant": True, "repairability": "high"},
    ),
    Document(
        item_id="GOODREADS-NG-BOOK-005",
        title="Americanah",
        text=(
            "Literary fiction about Lagos, migration, return, identity, and how place changes "
            "what a reader notices."
        ),
        category="book-fiction",
        metadata={"genres": ["nigerian-literature", "diaspora", "literary-fiction"]},
    ),
    Document(
        item_id="GOODREADS-FOOD-006",
        title="Food Memoir on Street Cooking",
        text=(
            "Food writing for readers interested in markets, regional cooking, street food, "
            "travel, and the social meaning of meals."
        ),
        category="book-nonfiction",
        metadata={"genres": ["food-memoirs", "travel", "street-food-writing"]},
    ),
    Document(
        item_id="SHOP-NG-FOOD-007",
        title="Packaged Kilishi and Spice Box",
        text=(
            "Shelf-stable northern Nigerian snack and spice bundle for users who like smoky, "
            "pepper-forward flavors and regional food exploration."
        ),
        category="packaged-food",
        metadata={"price_tier": "mid-low", "cuisine": "northern-nigerian"},
    ),
    Document(
        item_id="SHOP-NG-FOOD-008",
        title="Jollof Rice Pantry Kit",
        text=(
            "Packaged rice and spice kit for home cooking, strong tomato base, party-jollof style "
            "profile, and clear preparation instructions."
        ),
        category="packaged-food",
        metadata={"price_tier": "budget", "cuisine": "nigerian"},
    ),
    Document(
        item_id="YELP-NG-PH-009",
        title="Port Harcourt Premium Seafood Rice",
        text=(
            "Higher-spend restaurant with seafood rice, generator-backed service, and stronger "
            "ambience for social meals."
        ),
        category="restaurant-nigerian",
        metadata={"city": "Port-Harcourt", "price_range": "mid-high", "nigerian_context": True},
    ),
    Document(
        item_id="AMZ-NG-INVERTER-010",
        title="Pure Sine Wave Inverter",
        text=(
            "Inverter option for sensitive electronics, useful where grid reliability is poor and "
            "modified sine wave output can damage appliances."
        ),
        category="electronics-accessory",
        metadata={"price_tier": "mid-high", "power_sensitivity": "critical"},
    ),
    Document(
        item_id="SHOP-NG-MARKET-011",
        title="Computer Village Verified Seller Visit",
        text=(
            "Physical market purchase path for buyers who want to inspect seals, test ports, "
            "compare Jumia prices, and verify authenticity before paying."
        ),
        category="market-service",
        metadata={"city": "Lagos", "trust_model": "physical_market"},
    ),
    Document(
        item_id="SHOP-NG-MARKET-012",
        title="Jos Main Market Electronics Check",
        text=(
            "Local availability route for phones, power banks, and repairs in Jos, reducing Lagos "
            "delivery delays and improving after-sale support."
        ),
        category="market-service",
        metadata={"city": "Jos", "trust_model": "local_repairability"},
    ),
]


def get_recommendation_catalog() -> list[Document]:
    """Return ingested item documents when present, otherwise use the offline smoke catalog."""

    indexed_documents = list(load_catalog())
    if len(indexed_documents) >= 10:
        return indexed_documents
    seen_ids = {document.item_id for document in indexed_documents}
    fallback = [
        document
        for document in OFFLINE_RECOMMENDATION_CATALOG
        if document.item_id not in seen_ids
    ]
    return indexed_documents + fallback
