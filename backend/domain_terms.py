"""
backend/domain_terms.py
Single source of truth for domain keyword/entity lists used by intent
routing, KG entity extraction, and follow-up suggestion heuristics.
"""

# Lowercase satellite name fragments for entity detection in questions.
SATELLITE_NAMES = (
    "insat-3d", "insat-3a", "insat-3b", "insat-3dadr", "insat",
    "oceansat-3", "oceansat-2", "oceansat",
    "scatsat-1", "scatsat",
    "cartosat-1", "cartosat-2", "cartosat-3", "cartosat",
    "risat-1", "risat",
    "resourcesat-1", "resourcesat-2", "resourcesat",
    "megha-tropiques", "megha",
    "saral", "altika",
    "kalpana-1", "kalpana",
    "gsat-31", "gsat",
    "hylas-4", "hylas",
)

# Lowercase product/parameter keywords for entity detection.
PRODUCT_KEYWORDS = (
    "sst", "sea surface temperature", "rainfall", "rain",
    "ocean", "wind", "chlorophyll", "ndvi", "vegetation",
    "cloud", "moisture", "temperature", "humidity",
    "precipitation", "snow", "ice", "flood",
)

# (lowercase pattern, canonical display name) — ordered most specific first.
SATELLITE_PATTERNS = [
    ("insat-3dr", "INSAT-3DR"),
    ("insat 3dr", "INSAT-3DR"),
    ("insat-3d", "INSAT-3D"),
    ("insat 3d", "INSAT-3D"),
    ("insat-3a", "INSAT-3A"),
    ("insat 3a", "INSAT-3A"),
    ("insat-3b", "INSAT-3B"),
    ("insat 3b", "INSAT-3B"),
    ("insat", "INSAT"),
    ("oceansat-3", "Oceansat-3"),
    ("oceansat 3", "Oceansat-3"),
    ("oceansat-2", "Oceansat-2"),
    ("oceansat 2", "Oceansat-2"),
    ("oceansat", "Oceansat"),
    ("scatsat-1", "Scatsat-1"),
    ("scatsat 1", "Scatsat-1"),
    ("scatsat", "Scatsat"),
    ("cartosat-1", "Cartosat-1"),
    ("cartosat 1", "Cartosat-1"),
    ("cartosat", "Cartosat"),
    ("risat-1", "RISAT-1"),
    ("risat 1", "RISAT-1"),
    ("risat", "RISAT"),
    ("resourcesat-2", "Resourcesat-2"),
    ("resourcesat 2", "Resourcesat-2"),
    ("resourcesat", "Resourcesat"),
    ("megha-tropiques", "Megha-Tropiques"),
    ("megha tropiques", "Megha-Tropiques"),
    ("megha", "Megha-Tropiques"),
    ("saral", "SARAL"),
    ("kalpana-1", "Kalpana-1"),
    ("kalpana 1", "Kalpana-1"),
    ("kalpana", "Kalpana"),
    ("gsat-31", "GSAT-31"),
    ("gsat 31", "GSAT-31"),
    ("gsat", "GSAT"),
    ("hylas-4", "Hylas-4"),
    ("hylas 4", "Hylas-4"),
    ("hylas", "Hylas"),
]


def extract_satellite(question: str) -> str | None:
    """Return the canonical satellite name mentioned in the question, if any."""
    q = question.lower()
    for pattern, name in SATELLITE_PATTERNS:
        if pattern in q:
            return name
    return None


def mentions_entity(question: str) -> bool:
    """True if the question mentions a known satellite or product keyword."""
    q = question.lower()
    return any(name in q for name in SATELLITE_NAMES) or any(
        kw in q for kw in PRODUCT_KEYWORDS
    )
