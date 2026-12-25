"""Map model labels to stable project-level semantic groups."""

from __future__ import annotations


PEOPLE = {"person"}

ANIMALS = {
    "bear",
    "bird",
    "cat",
    "cow",
    "dog",
    "elephant",
    "giraffe",
    "horse",
    "sheep",
    "zebra",
}

VEHICLES = {
    "airplane",
    "bicycle",
    "boat",
    "bus",
    "car",
    "motorcycle",
    "train",
    "truck",
}

FURNITURE = {
    "bed",
    "bench",
    "chair",
    "couch",
    "dining table",
    "desk",
    "ottoman",
    "shelf",
    "sofa",
    "table",
}

BACKGROUND_TERMS = {
    "background",
    "building",
    "ceiling",
    "cloud",
    "dirt",
    "door",
    "earth",
    "field",
    "floor",
    "fog",
    "grass",
    "ground",
    "hill",
    "mountain",
    "pavement",
    "plant",
    "road",
    "rock",
    "rug",
    "sand",
    "sea",
    "sky",
    "snow",
    "tree",
    "vegetation",
    "wall",
    "water",
    "window",
}


def normalize_label(label: str) -> str:
    """Return a consistent label for matching and filenames."""

    return (
        label.strip()
        .lower()
        .replace("_", " ")
        .replace("-merged", "")
        .replace("-", " ")
    )


def semantic_group(label: str) -> str:
    """Map one model label to a broad semantic group."""

    value = normalize_label(label)
    if value in PEOPLE:
        return "people"
    if value in ANIMALS:
        return "animals"
    if value in VEHICLES:
        return "vehicles"
    if value in FURNITURE:
        return "furniture"
    if any(term in value for term in BACKGROUND_TERMS):
        return "background"
    return "objects"


def safe_name(value: str) -> str:
    """Convert a label to a stable filename component."""

    cleaned = normalize_label(value)
    return "_".join(part for part in cleaned.split() if part.isalnum()) or "region"
