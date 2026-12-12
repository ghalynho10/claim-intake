"""The approved payload and its hash (spec 0005, Modules; spec 0009).

An approval freezes the 19 current values into one JSON object, and the claims
system stores that object with its hash. Spec 0009 kept this format and pinned
it with a fixed hash vector (`tests/test_write_contract.py`), so a saved record
never needs rebuilding. These two functions are still the one place it changes.
"""

import hashlib
import json
from collections.abc import Mapping

from claim_intake.fields import FieldName

Payload = dict[str, str | None]


def build_payload(values: Mapping[FieldName, str | None]) -> Payload:
    """All 19 field names in `FieldName` order, with an empty value as `None`.

    Exactly the 19 names are required, so a missing or extra field is a bug
    caught here rather than a payload saved without it.
    """
    if set(values) != set(FieldName):
        raise ValueError("build_payload needs exactly one value per field")
    return {name.value: (values[name] or None) for name in FieldName}


def payload_hash(payload: Payload) -> str:
    """SHA 256 hex of the canonical JSON: sorted keys, no spaces, UTF 8 text.

    Sorted keys make the hash independent of key order, since jsonb does not
    keep the order a payload was written in.
    """
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
