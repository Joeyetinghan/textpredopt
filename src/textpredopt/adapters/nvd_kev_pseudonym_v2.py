"""Deterministic CVE identifier pseudonyms for the CyberPatch decision task v2.

A model that recognizes a CVE identifier can recall whether CISA later listed it
as exploited. The v2 task therefore never shows a model the real identifier.
The builder replaces every identifier it emits (instance id, document id, SKU id,
document metadata) with ``pseudonym(cve_id)`` and rewrites literal CVE
identifiers inside description text to the pseudonym of the identifier they name.

``pseudonym(cve_id) = "VID-" + hex(HMAC-SHA256(SALT, upper(cve_id)))[:16]``.

The salt is a fixed public string, recorded in
the publication-time replay used by the monthly Patch materializer.
The mapping defeats memorized recall. It is not a privacy mechanism, and anyone
with the salt can recompute it. This module is pure standard library.
"""

from __future__ import annotations

import hashlib
import hmac
import re

PSEUDONYM_ALGORITHM = "hmac_sha256_truncated_hex16"
PSEUDONYM_PREFIX = "VID-"
PSEUDONYM_HEX_LENGTH = 16
PSEUDONYM_SALT = "textpredopt-cyberpatch-decision-v2-pseudonym-salt-1"

_HYPHENS = "‐‑‒–—―−"
#: A literal CVE identifier as free text writes it: hyphen, Unicode hyphen, space or
#: underscore separators, 4 digit year, 4 or more digit sequence number. There is no
#: leading word boundary: NVD product tables glue identifiers to the previous cell
#: ("...AnyCVE-0000-202541233 6.8"), and over-scrubbing is safe where under-scrubbing is not.
CVE_LITERAL = re.compile(
    rf"CVE[-{_HYPHENS}\s_]?(\d{{4}})[-{_HYPHENS}\s_](\d{{4,}})",
    re.IGNORECASE,
)
#: Strict form used to assert that nothing identifier-like survives.
CVE_STRICT = re.compile(r"CVE-\d{4}-\d{4,}", re.IGNORECASE)
PSEUDONYM_FORM = re.compile(rf"^{re.escape(PSEUDONYM_PREFIX)}[0-9a-f]{{{PSEUDONYM_HEX_LENGTH}}}$")


def canonical_cve_id(value: str) -> str:
    return str(value).strip().upper()


def pseudonym(cve_id: str, salt: str = PSEUDONYM_SALT) -> str:
    digest = hmac.new(salt.encode("utf-8"), canonical_cve_id(cve_id).encode("utf-8"), hashlib.sha256).hexdigest()
    return PSEUDONYM_PREFIX + digest[:PSEUDONYM_HEX_LENGTH]


def scrub_text(text: str, salt: str = PSEUDONYM_SALT) -> tuple[str, int]:
    """Replace each literal CVE identifier by the pseudonym of that identifier.

    Returns the rewritten text and the number of replacements.
    """

    count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return pseudonym(f"CVE-{match.group(1)}-{match.group(2)}", salt)

    return CVE_LITERAL.sub(replace, text), count


def contains_literal_cve(text: str) -> bool:
    return bool(CVE_LITERAL.search(text))
