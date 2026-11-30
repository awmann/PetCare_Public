"""Keep credentials out of everything PetCare writes.

An exception from a network library quotes the URL it failed on, and some
archive logins (IRSA's, as used by external tools) carry the user name and
password in that URL's query string.  Such a message once reached a written
record.  Every record PetCare writes therefore passes
through ``redact``: URL query strings and ``user:password@`` parts are removed,
and so is the value of anything that looks like a credential assignment.  The
host and path are kept, because which service failed is the useful part.
"""

from __future__ import annotations

import re

_MARK = "<redacted>"
#: query string (and fragment) of any URL-like token: scheme://... or a bare /path?query
_URL_QUERY = re.compile(r"((?:https?|ftp)://[^\s\"'<>?#]+|/[A-Za-z0-9_./%-]+)\?[^\s\"'<>)\]]+")
_URL_USERINFO = re.compile(r"((?:https?|ftp)://)[^/\s\"'@]+@")
_SECRET_KEYS = (r"(?:[A-Za-z0-9_]*(?:pass(?:word|wd)?|pwd|secret|token|api[_-]?key|apikey|credential|josso)[A-Za-z0-9_]*"
                r"|user(?:name|id)?|login|email|authorization)")
#: key=value / key: value / "key": "value", quoted or not
_ASSIGN = re.compile(r"(?i)([\"']?\b" + _SECRET_KEYS + r"\b[\"']?\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s&,;\"')\]}]+)")
_BEARER = re.compile(r"(?i)\b(bearer|basic|token)\s+[A-Za-z0-9._~+/=-]{12,}")


def redact_text(s: str) -> str:
    """``s`` with URL query strings, URL user info and credential-like assignments removed."""
    if not s or not isinstance(s, str):
        return s
    if "?" in s:
        s = _URL_QUERY.sub(lambda m: m.group(1) + "?" + _MARK, s)
    if "@" in s:
        s = _URL_USERINFO.sub(lambda m: m.group(1) + _MARK + "@", s)
    s = _ASSIGN.sub(lambda m: m.group(1) + _MARK, s)
    return _BEARER.sub(lambda m: m.group(1) + " " + _MARK, s)


#: Keys whose string values are data, not free text, and must not be rewritten (a label such as
#: "login: ..." cannot occur in them, and a path or command is needed verbatim).
_SKIP_KEYS = frozenset({"test", "version", "status", "schema", "schema_version", "run_utc", "git_sha"})


def redact(obj):
    """A copy of a JSON-like object with every string passed through ``redact_text``."""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, dict):
        return {k: (v if k in _SKIP_KEYS else redact(v)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact(v) for v in obj]
    return obj
