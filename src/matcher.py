import hashlib
from typing import Dict, List

from PIL import Image


CELEBRITIES = [
    "Tom Cruise",
    "Emma Watson",
    "Chris Hemsworth",
    "Priyanka Chopra",
    "Ryan Gosling",
    "Zendaya",
    "Deepika Padukone",
    "Keanu Reeves",
    "Taylor Swift",
    "Hrithik Roshan",
]


def _stable_int_from_image(image: Image.Image) -> int:
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    return int(digest[:12], 16)


def find_lookalikes(image: Image.Image, top_k: int = 3) -> List[Dict[str, int | str]]:
    """
    Placeholder matcher for project bootstrap.
    Generates deterministic pseudo-random matches from image bytes.
    """
    seed = _stable_int_from_image(image)
    ranked = []

    for idx, name in enumerate(CELEBRITIES):
        score = 55 + ((seed >> (idx % 16)) % 46)
        ranked.append({"name": name, "confidence": score})

    ranked.sort(key=lambda item: item["confidence"], reverse=True)
    return ranked[:top_k]
