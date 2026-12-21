import re
from urllib.parse import urlparse

SUSPICIOUS_WORDS = ["login", "secure", "verify", "account", "update",
                    "bank", "pay", "signin", "confirm", "password"]

IP_PATTERN = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def _safe_port(parsed):
    try:
        return parsed.port
    except ValueError:
        return None


def extract_features(url: str) -> dict:
    url = str(url).strip()
    if "://" not in url:
        url = "http://" + url
    # Normalisation : on enlève www. et la barre finale,
    # car ce sont des artefacts du dataset
    url = url.replace("://www.", "://").rstrip("/")

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    parts = host.split(".")

    n_letters = sum(c.isalpha() for c in url)
    n_digits = sum(c.isdigit() for c in url)

    return {
        "url_length": len(url),
        "domain_length": len(host),
        "path_length": len(path),
        "query_length": len(parsed.query),
        "is_https": int(parsed.scheme == "https"),
        "is_ip": int(bool(IP_PATTERN.match(host))),
        "num_subdomains": max(len(parts) - 2, 0),
        "tld_length": len(parts[-1]) if parts else 0,
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_digits": n_digits,
        "num_letters": n_letters,
        "digit_ratio": n_digits / len(url),
        "letter_ratio": n_letters / len(url),
        "num_equals": url.count("="),
        "num_qmark": url.count("?"),
        "num_ampersand": url.count("&"),
        "num_percent": url.count("%"),
        "has_at": int("@" in url),
        "has_port": int(_safe_port(parsed) is not None),
        "num_suspicious_words": sum(w in url.lower() for w in SUSPICIOUS_WORDS),
    }