"""The frozen three-condition decision. No native coordinates are accepted."""
from __future__ import annotations
import math
import numpy as np

def truthy(value):
    if value is None:
        return False
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return False
    if isinstance(value, (bool, np.bool_, int, np.integer, float, np.floating)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}

def adopt(raw_valid, candidate_valid, certificate_passed):
    return (not truthy(raw_valid)) and truthy(candidate_valid) and truthy(certificate_passed)
