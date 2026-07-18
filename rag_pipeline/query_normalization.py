"""
rag_pipeline/query_normalization.py
Domain-aware query normalization for MOSDAC satellite data queries.

Normalizes queries while preserving:
- Satellite identifiers (INSAT-3D, Kalpana-1, etc.)
- Technical terms and units
- Hyphenated compound names

Normalizes:
- Inconsistent hyphen and whitespace usage
- High-confidence spelling variants
- Conversational filler that harms retrieval
- Known acronyms and aliases
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class NormalizedQuery:
    """Result of query normalization."""
    original: str
    normalized: str
    entities_found: List[str]
    fillers_removed: List[str]
    spelling_corrections: List[str]


# Satellite identifiers - preserve these exactly
SATELLITE_NAMES: Set[str] = {
    "INSAT-3D", "INSAT-3DR", "INSAT-3DS",
    "Kalpana-1", "Kalpana1",
    "Oceansat-2", "Oceansat-3",
    "ScatSat-1", "ScatSat1",
    "Megha-Tropiques", "MeghaTropiques",
    "SARAL-AltiKa", "SARALAltiKa",
    "Cartosat", "Cartosat-1", "Cartosat-2",
    "ResourceSat", "ResourceSat-2",
    "RISAT", "RISAT-1", "RISAT-2",
    "GSAT-31", "GSAT31",
    "EOS-06", "Remya",
    "INSAT", "INSAT-3D", "INSAT-3DR",
    "MT", "Megha-Tropiques",
}

# Hyphenated identifiers - normalize spacing around hyphens
HYPHENATED_PATTERNS: List[Tuple[str, str]] = [
    (r"INSAT\s*-\s*3D\b", "INSAT-3D"),
    (r"INSAT\s*-\s*3DR\b", "INSAT-3DR"),
    (r"INSAT\s*-\s*3DS\b", "INSAT-3DS"),
    (r"Kalpana\s*-\s*1\b", "Kalpana-1"),
    (r"Oceansat\s*-\s*2\b", "Oceansat-2"),
    (r"Oceansat\s*-\s*3\b", "Oceansat-3"),
    (r"ScatSat\s*-\s*1\b", "ScatSat-1"),
    (r"Megha\s*-\s*Tropiques\b", "Megha-Tropiques"),
    (r"SARAL\s*-\s*AltiKa\b", "SARAL-AltiKa"),
    (r"Cartosat\s*-\s*1\b", "Cartosat-1"),
    (r"Cartosat\s*-\s*2\b", "Cartosat-2"),
    (r"ResourceSat\s*-\s*2\b", "ResourceSat-2"),
    (r"RISAT\s*-\s*1\b", "RISAT-1"),
    (r"RISAT\s*-\s*2\b", "RISAT-2"),
    (r"GSAT\s*-\s*31\b", "GSAT-31"),
]

# Verified MOSDAC acronyms - expand only these
ACRONYM_EXPANSIONS: Dict[str, str] = {
    "SST": "Sea Surface Temperature",
    "UTH": "Upper Tropospheric Humidity",
    "AMV": "Atmospheric Motion Vector",
    "OLR": "Outgoing Longwave Radiation",
    "TIR": "Thermal Infrared",
    "WV": "Water Vapour",
    "NDVI": "Normalized Difference Vegetation Index",
    "ATBD": "Algorithm Theoretical Basis Document",
    "OCM": "Ocean Colour Monitor",
    "CMV": "Cloud Motion Vector",
    "AOD": "Aerosol Optical Depth",
    "CHL": "Chlorophyll",
    "POC": "Particulate Organic Carbon",
    "IOPS": "Inherent Optical Properties",
    "FLH": "Fluorescence Line Height",
    "MOSDAC": "Meteorological and Oceanographic Satellite Data Archival Centre",
    "ISRO": "Indian Space Research Organisation",
    "SAPHIR": "Sondeur Atmosphérique du Profil d'Humidité Intertropical par Radiométrie",
    "MADRAS": "Microwave Analysis and Detection of Rain and Atmospheric Structures",
}

# Payload and product aliases
PAYLOAD_ALIASES: Dict[str, str] = {
    "sounder": "sounder",
    "imager": "imager",
    "scatterometer": "scatterometer",
    "radiometer": "radiometer",
    "altimeter": "altimeter",
    "OCM-2": "OCM",
    "OCM-3": "OCM",
    "VIIRS": "VIIRS",
    "MISR": "MISR",
}

# Conversational fillers to remove
FILLERS: Set[str] = {
    "helo", "hi", "hey",
    "please", "plz", "pls",
    "tell me",
    "can you", "could you", "would you",
    "i want to know", "i need to know",
    "let me know", "show me",
}

# High-confidence spelling corrections
SPELLING_CORRECTIONS: Dict[str, str] = {
    "abot": "about",
    "whihc": "which",
    "sattelites": "satellites",
    "sattelite": "satellite",
    "observ": "observe",
    "paramters": "parameters",
    "paramter": "parameter",
    "algortihm": "algorithm",
    "algorthm": "algorithm",
    "precipiation": "precipitation",
    "measurment": "measurement",
    " measurment ": " measurement ",
    "resoultion": "resolution",
    "resoltuion": "resolution",
    "frequeny": "frequency",
    "infrarede": "infrared",
    "metorological": "meteorological",
    "meteological": "meteorological",
    "oceanograhic": "oceanographic",
    "satallite": "satellite",
    "satalite": "satellite",
    "saterlite": "satellite",
}

# Stopwords to preserve (domain-relevant)
DOMAIN_STOPWORDS: Set[str] = {
    "from", "and", "the", "for", "with",
    "satellite", "sensor", "instrument",
    "product", "algorithm", "data",
}


def _normalize_hyphens(text: str) -> str:
    """Normalize spacing around hyphens in satellite identifiers."""
    result = text
    for pattern, replacement in HYPHENATED_PATTERNS:
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def _remove_fillers(text: str) -> Tuple[str, List[str]]:
    """Remove conversational fillers that harm retrieval."""
    removed = []
    result = text

    # Sort fillers by length (longest first) to match longer phrases first
    sorted_fillers = sorted(FILLERS, key=len, reverse=True)

    for filler in sorted_fillers:
        # Case-insensitive removal
        pattern = re.compile(re.escape(filler), re.IGNORECASE)
        if pattern.search(result):
            removed.append(filler)
            result = pattern.sub("", result)

    # Clean up extra whitespace
    result = re.sub(r"\s+", " ", result).strip()
    return result, removed


def _correct_spelling(text: str) -> Tuple[str, List[str]]:
    """Apply high-confidence spelling corrections."""
    corrections = []
    result = text

    for wrong, correct in SPELLING_CORRECTIONS.items():
        pattern = re.compile(re.escape(wrong), re.IGNORECASE)
        if pattern.search(result):
            corrections.append(f"{wrong} -> {correct}")
            result = pattern.sub(correct, result)

    return result, corrections


def _find_entities(text: str) -> List[str]:
    """Find known satellite, payload, and product entities in text."""
    entities = []
    text_upper = text.upper()

    for name in SATELLITE_NAMES:
        # Case-insensitive search
        if re.search(re.escape(name), text, re.IGNORECASE):
            entities.append(name)

    return list(set(entities))


def _expand_acronyms(text: str) -> str:
    """Expand verified MOSDAC acronyms in the query."""
    result = text

    for acronym, expansion in ACRONYM_EXPANSIONS.items():
        # Only expand if the acronym appears as a standalone word
        pattern = re.compile(rf"\b{re.escape(acronym)}\b", re.IGNORECASE)
        if pattern.search(result):
            # Add expansion in parentheses if not already present
            if expansion.lower() not in result.lower():
                result = pattern.sub(f"{acronym} ({expansion})", result)

    return result


def normalize_query(query: str) -> NormalizedQuery:
    """
    Normalize a query for retrieval while preserving domain-specific terms.

    Args:
        query: Raw user query

    Returns:
        NormalizedQuery with original, normalized query, and metadata
    """
    original = query.strip()
    entities = _find_entities(original)
    fillers_removed = []
    spelling_corrections = []

    # Step 1: Normalize hyphens in satellite identifiers
    result = _normalize_hyphens(original)

    # Step 2: Remove fillers
    result, removed_fillers = _remove_fillers(result)
    fillers_removed.extend(removed_fillers)

    # Step 3: Apply spelling corrections
    result, corrections = _correct_spelling(result)
    spelling_corrections.extend(corrections)

    # Step 4: Normalize whitespace
    result = re.sub(r"\s+", " ", result).strip()

    # Step 5: Find entities in normalized query
    entities.extend(_find_entities(result))
    entities = list(set(entities))

    return NormalizedQuery(
        original=original,
        normalized=result,
        entities_found=entities,
        fillers_removed=fillers_removed,
        spelling_corrections=spelling_corrections,
    )


def normalize_for_bm25(query: str) -> str:
    """
    Normalize query specifically for BM25 retrieval.

    More aggressive normalization for lexical matching:
    - Lowercase
    - Remove punctuation except hyphens in identifiers
    - Normalize whitespace
    """
    result = query.strip()

    # Normalize hyphens first
    result = _normalize_hyphens(result)

    # Lowercase
    result = result.lower()

    # Remove punctuation (but keep hyphens in identifiers)
    # First, protect hyphenated identifiers
    protected = []
    for match in re.finditer(r"\b\w+(?:-\w+)+\b", result):
        protected.append((match.group(), f"__PROTECTED_{len(protected)}__"))
        result = result[:match.start()] + f"__PROTECTED_{len(protected)-1}__" + result[match.end():]

    # Remove remaining punctuation
    result = re.sub(r"[^\w\s]", " ", result)

    # Restore protected terms
    for original, placeholder in protected:
        result = result.replace(placeholder, original)

    # Normalize whitespace
    result = re.sub(r"\s+", " ", result).strip()

    return result


def normalize_for_dense(query: str) -> str:
    """
    Normalize query for dense (embedding) retrieval.

    Light normalization:
    - Preserve original casing (embeddings are case-insensitive but casing can help)
    - Normalize hyphens
    - Remove excessive fillers
    - Keep technical terms intact
    """
    result = query.strip()

    # Normalize hyphens
    result = _normalize_hyphens(result)

    # Remove only the most harmful fillers
    harmful_fillers = {"helo", "plz", "pls", "abot"}
    for filler in harmful_fillers:
        pattern = re.compile(re.escape(filler), re.IGNORECASE)
        result = pattern.sub("", result)

    # Normalize whitespace
    result = re.sub(r"\s+", " ", result).strip()

    return result
