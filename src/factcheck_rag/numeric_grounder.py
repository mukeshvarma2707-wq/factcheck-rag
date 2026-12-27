from decimal import Decimal
from itertools import combinations

from factcheck_rag.normalizer import extract_canonical_numbers

# Cap pairwise derivations per chunk to avoid O(n^2) false-negative collisions
_MAX_VALUES_FOR_DERIVATION = 25


def _is_derivable_candidate(val: Decimal) -> bool:
    """Exclude calendar years (1900-2100) from pairwise derived arithmetic."""
    return not (val == val.to_integral_value() and Decimal(1900) <= abs(val) <= Decimal(2100))


def build_source_number_pool(
    sources: list[str],
    allow_derived: bool = True,
) -> set[Decimal]:
    """Builds a canonical Decimal pool from source chunks after masking IDs/dates/FY tokens."""
    base_values: list[Decimal] = []
    pool: set[Decimal] = set()

    for chunk in sources:
        extracted = [val for _, val, _ in extract_canonical_numbers(chunk)]
        for val in extracted:
            if val not in pool:
                pool.add(val)
                base_values.append(val)

    derivable = [v for v in base_values if _is_derivable_candidate(v)]
    if allow_derived and len(derivable) <= _MAX_VALUES_FOR_DERIVATION:
        for a, b in combinations(derivable, 2):
            pool.add(a + b)
            pool.add(abs(a - b))

    return pool


def is_number_grounded(
    value: Decimal,
    source_pool: set[Decimal],
    rel_tol: Decimal = Decimal("0.001"),
) -> bool:
    """Checks exact or relative-tolerance match against the canonical source pool."""
    if value in source_pool:
        return True

    for candidate in source_pool:
        if candidate == 0:
            if abs(value) <= rel_tol:
                return True
        elif abs(value - candidate) / abs(candidate) <= rel_tol:
            return True

    return False