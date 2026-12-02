"""Secret and path redaction for transcript-derived training data.

The rules mirror mini-ork's publish redaction (``mini_ork/publish/redact.py``),
so a run exported by mini-ork and an episode built here scrub the same shapes.
Stdlib only.
"""

from __future__ import annotations

import re

_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("private_key", re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]{0,8192}?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
     "[private key redacted]"),
    ("url_credentials", re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*://)[^/\s:@]{1,64}:[^/\s@]{1,128}@"),
     r"\g<scheme>[redacted]@"),
    ("auth_header", re.compile(
        r"(?i)\b(x-api-key|x-auth-token|authorization|cookie|set-cookie)\s*:\s*[^\s\r\n][^\r\n]*"),
     "[auth header redacted]"),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{12,}"), "Bearer [redacted]"),
    ("env_secret", re.compile(
        r"(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|ACCESS_KEY|PRIVATE_KEY|CLIENT_SECRET"
        r"|DATABASE_URL|DSN)[A-Z0-9_]*)([ \t]*[:=][ \t]*)[\"']?(?!re\.|os\.|self\.|str\.|Path\.)"
        r"([^\s\"',;]{12,})"),
     r"\1\2[redacted]"),
    # Short values the rule above skips (`password=hunter2`).
    ("assignment_secret", re.compile(
        r"(?i)\b(api[_-]?key|token|secret|password|passwd)([ \t]*[:=][ \t]*)[\"']?(?!\[redacted\])[^\"'\s]+"),
     r"\1\2[redacted]"),
    ("provider_key", re.compile(
        r"\b(?:sk-ant-[A-Za-z0-9_\-]{16,}|sk-proj-[A-Za-z0-9_\-]{16,}|sk-[A-Za-z0-9_\-]{16,}"
        r"|xai-[A-Za-z0-9_\-]{16,}|gsk_[A-Za-z0-9_\-]{16,}|pplx-[A-Za-z0-9_\-]{16,}|hf_[A-Za-z0-9_]{16,})"),
     "[provider key redacted]"),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{20,})"),
     "[github token redacted]"),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"), "[slack token redacted]"),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[aws access key redacted]"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "[google api key redacted]"),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), "[jwt redacted]"),
    ("ssh_remote", re.compile(r"\b(?:ssh://)?git@([A-Za-z0-9.\-]+):([A-Za-z0-9._/\-]+)"), r"ssh://\1/\2"),
    ("email", re.compile(
        r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\."
        r"(?!(?:fixture|parametrize|mark|route|get|post|put|patch|delete|setter|getter|property"
        r"|staticmethod|classmethod|command|callback|register|app|main|error|exception|method"
        r"|function)\b)[A-Za-z]{2,24}\b"),
     "<email>"),
]

# A home or volume prefix names the operator and their disk, never the task.
_PATH_RULES: list[tuple[str, re.Pattern[str], str]] = [
    # The name ends at any delimiter, including a JSON-escaped quote (`\\"`),
    # so `"HOME": "/Users/alice"` is caught as well as `/Users/alice/src`.
    ("home_path", re.compile(r"/(?:Users|home)/[^/\s\"'\\,;:)\]}]+(?=[/\\\"'\s,;:)\]}]|$)"), "~"),
    ("volume_path", re.compile(r"/Volumes/[^/\s\"'\\,;:)\]}]+(?=[/\\\"'\s,;:)\]}]|$)"), "<volume>"),
    ("win_home_path", re.compile(r"[A-Za-z]:\\+Users\\+[^\\\s\"']+(?=\\|$)"), "~"),
]

# Shapes the residual scan still treats as a leak after redaction.
_SCAN_RULES = [rule for rule in _RULES if rule[0] not in ("ssh_remote", "email", "assignment_secret")]


def redact_secrets(value: str) -> str:
    """``value`` with every credential shape replaced by a marker."""
    text = value or ""
    for _name, pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    return text


def redact_paths(value: str) -> str:
    """``value`` with home and volume prefixes rewritten to ``~`` / ``<volume>``."""
    text = value or ""
    for _name, pattern, replacement in _PATH_RULES:
        text = pattern.sub(replacement, text)
    return text


def redact_text(value: str, max_chars: int = 4000) -> str:
    """Secrets and private path prefixes removed, then truncated to ``max_chars``."""
    text = redact_paths(redact_secrets(value))
    if len(text) > max_chars:
        return text[:max_chars] + "\n[TRUNCATED]"
    return text


def scan_for_secrets(value: str) -> list[str]:
    """Names of the credential rules that still match ``value`` (empty when clean)."""
    text = value or ""
    return [name for name, pattern, _replacement in _SCAN_RULES if pattern.search(text)]
