"""
Shared helpers used across the project.

Section 38A requires every console print/log call to be Windows-cp1252-safe.
`safe_print` / `to_ascii` are the single place that behaviour lives so it is
applied consistently instead of re-implemented per module.
"""

import logging
import sys

_ASCII_REPLACEMENTS = {
    "₹": "Rs.",   # rupee sign
    "→": "->",
    "←": "<-",
    "↑": "^",
    "↓": "v",
    "–": "-",     # en dash
    "—": "-",     # em dash
    "‘": "'", "’": "'",
    "“": '"', "”": '"',
    "…": "...",
    "✓": "OK",
    "✗": "X",
}


def to_ascii(text: str) -> str:
    """Best-effort ASCII-safe transliteration of common Unicode symbols."""
    if not isinstance(text, str):
        text = str(text)
    for unicode_char, replacement in _ASCII_REPLACEMENTS.items():
        text = text.replace(unicode_char, replacement)
    try:
        text.encode("ascii")
        return text
    except UnicodeEncodeError:
        return text.encode("ascii", errors="replace").decode("ascii")


def safe_print(*args, **kwargs):
    """print() that never crashes on a Windows cp1252 console (Section 38A)."""
    try:
        message = " ".join(str(a) for a in args)
        print(message, **kwargs)
    except UnicodeEncodeError:
        safe_args = [to_ascii(a) for a in args]
        print(*safe_args, **kwargs)


def get_logger(name: str) -> logging.Logger:
    """Console+ASCII-safe logger shared by data/strategy/backtest/live code."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

        class _AsciiSafeFilter(logging.Filter):
            def filter(self, record):
                record.msg = to_ascii(record.getMessage())
                record.args = ()
                return True

        logger.addFilter(_AsciiSafeFilter())
    return logger
