"""
errors.py - Safe formatting of exception text

googleapiclient includes the full request URL, API key included, in str(HttpError).
Pass exception text through redact_secrets() before showing or logging it.
"""

import re

_KEY_PARAM = re.compile(r"([?&]key=)[^&\s\"'>]+")


def redact_secrets(text: str) -> str:
    """Replace the value of any `key=` URL parameter in text."""
    return _KEY_PARAM.sub(r"\1[REDACTED]", text)
