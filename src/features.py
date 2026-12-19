"""Lexical feature extraction from a URL string. No network access needed."""
import math
import re
from urllib.parse import urlparse

SUSPICIOUS_WORDS = [
    "login", "verify", "secure", "account", "update", "bank", "signin",
    "password", "confirm", "paypal", "free", "bonus", "wallet", "support",
]
SHORTENERS = ("bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd")
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

FEATURE_NAMES = [
    "url_length", "host_length", "path_length", "query_length",
    "num_dots", "num_hyphens", "num_digits", "digit_ratio", "num_special",
    "has_at", "has_ip_host", "uses_https", "num_subdomains",
    "num_suspicious_words", "is_shortener", "has_double_slash_in_path",
    "num_params", "host_entropy", "long_host_hyphens",
]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)


def extract_features(url: str) -> list:
    url = str(url).strip()
    parsed = urlparse(url if "://" in url else "http://" + url)
    host = (parsed.hostname or "").lower()
    path, query = parsed.path or "", parsed.query or ""
    lower = url.lower()
    digits = sum(c.isdigit() for c in url)
    parts = host.split(".") if host else []
    return [
        len(url), len(host), len(path), len(query),
        url.count("."), url.count("-"), digits, digits / max(len(url), 1),
        sum(not c.isalnum() for c in url),
        int("@" in url), int(bool(IP_RE.match(host))), int(parsed.scheme == "https"),
        max(len(parts) - 2, 0),
        sum(w in lower for w in SUSPICIOUS_WORDS),
        int(host in SHORTENERS), int("//" in path),
        query.count("&") + 1 if query else 0,
        _entropy(host), int(host.count("-") >= 2),
    ]
