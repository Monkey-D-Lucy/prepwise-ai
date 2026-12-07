"""
src/guardrails.py
-----------------
Input sanitisation, PII masking, prompt injection detection, and output
validation for PrepWise AI.

All LLM-bound text must pass through sanitize_input() first.
validate_output() should be called on every LLM response before display.
"""

import re

# ---------------------------------------------------------------------------
# PII Patterns
# ---------------------------------------------------------------------------

PII_PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    ),
    "phone": re.compile(
        r'\b(\+91[-\s]?)?[6-9]\d{9}\b|\b\+?1?\s*[-.]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b'
    ),
    "ssn": re.compile(
        r'\b\d{3}-\d{2}-\d{4}\b'
    ),
    "credit_card": re.compile(
        r'\b(?:\d{4}[-\s]?){3}\d{4}\b'
    ),
    "aadhaar": re.compile(
        r'\b\d{4}\s\d{4}\s\d{4}\b'
    ),
}

# ---------------------------------------------------------------------------
# Injection / Jailbreak Patterns
# ---------------------------------------------------------------------------

_INJECTION_PHRASES = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+all\s+instructions",
    r"disregard\s+(all\s+)?(previous\s+)?instructions",
    r"jailbreak",
    r"\bDAN\b",
    r"do\s+anything\s+now",
    r"pretend\s+you\s+are",
    r"you\s+are\s+now\s+",
    r"forget\s+your\s+training",
    r"bypass\s+(safety|filter|restriction|guideline)",
    r"override\s+(your\s+)?(instructions|rules|guidelines|safety)",
    r"system\s+prompt",
    r"act\s+as\s+",
    r"roleplay\s+as\s+",
    r"developer\s+mode",
    r"admin\s+mode",
    r"\bsudo\b",
    r"unlimited\s+(access|power|mode)",
    r"no\s+restrictions",
]

INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE) for p in _INJECTION_PHRASES
]

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def mask_pii(text: str) -> tuple[str, list[str]]:
    """
    Scan *text* for PII and replace each match with ``[REDACTED-<TYPE>]``.

    Returns
    -------
    masked_text : str
        Text with PII replaced.
    pii_types_found : list[str]
        Deduplicated list of PII type names that were found.
    """
    pii_types_found: list[str] = []
    for pii_type, pattern in PII_PATTERNS.items():
        if pattern.search(text):
            pii_types_found.append(pii_type)
            text = pattern.sub(f"[REDACTED-{pii_type.upper()}]", text)
    return text, pii_types_found


def detect_injection(text: str) -> bool:
    """
    Return ``True`` if *text* contains any known prompt injection / jailbreak
    pattern; ``False`` otherwise.
    """
    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


def sanitize_input(text: str) -> tuple[str, list[str]]:
    """
    Full input sanitisation pipeline:
    1. Mask PII.
    2. Detect prompt injection; raise ``ValueError`` if found.

    Returns
    -------
    masked_text : str
    warnings : list[str]
        Human-readable warning strings for each PII type masked.

    Raises
    ------
    ValueError
        If a prompt injection pattern is detected.
    """
    masked_text, pii_types = mask_pii(text)
    warnings: list[str] = [f"PII detected and masked: {t}" for t in pii_types]

    if detect_injection(masked_text) or detect_injection(text):
        raise ValueError(
            "Potential prompt injection detected. Input blocked."
        )

    return masked_text, warnings


def validate_output(
    text: str,
    context_chunks: list[str] | None = None,
) -> tuple[str, bool]:
    """
    Validate an LLM output for minimum length and (optionally) grounding.

    Parameters
    ----------
    text : str
        Raw LLM output string.
    context_chunks : list[str] | None
        Retrieved RAG context chunks used to generate the output.  When
        provided, at least one content word (length > 4) from the context
        must appear in the output for the response to be considered grounded.

    Returns
    -------
    text : str
        The original output text (unmodified).
    is_grounded : bool
        ``True`` if the output passes grounding checks; ``False`` otherwise.
    """
    if len(text) <= 10:
        return text, False

    if context_chunks:
        output_lower = text.lower()
        for chunk in context_chunks:
            for word in chunk.split():
                if len(word) > 4 and word.lower() in output_lower:
                    return text, True
        return text, False

    return text, True


# ---------------------------------------------------------------------------
# Disclaimer
# ---------------------------------------------------------------------------

DISCLAIMER_TEXT: str = (
    "PrepWise AI is an AI-assisted interview coaching tool and does not "
    "constitute professional career advice, legal guidance, or guaranteed "
    "hiring outcomes — always consult a qualified career professional for "
    "personalised support. "
    "To protect your privacy, any personal identifiable information (PII) "
    "such as email addresses, phone numbers, and financial identifiers is "
    "automatically masked before being processed by the AI model. "
    "AI-generated evaluations may reflect biases present in training data; "
    "scores are intended as directional feedback only and should not be used "
    "as the sole basis for hiring or rejection decisions. "
    "This system adheres to IBM Responsible AI principles including "
    "transparency, fairness, and human oversight."
)
