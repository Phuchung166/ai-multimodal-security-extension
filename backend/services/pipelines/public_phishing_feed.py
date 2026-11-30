"""Local exact-match lookup for a fresh OpenPhish Community URL snapshot.

This module only parses the submitted URL and local feed. It never contacts the
submitted site, follows redirects, or sends candidate URLs to the feed source.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit


FEED_SOURCE = "OpenPhish Community Feed"
MAX_FEED_BYTES = 20 * 1024 * 1024
MAX_FEED_URLS = 250_000


def canonical_feed_key(value: str) -> str | None:
    """Return an exact host/path/query key; scheme and fragment are excluded."""
    try:
        candidate = str(value or "").strip()
        parts = urlsplit(candidate)
        if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
            return None
        if parts.username is not None or parts.password is not None:
            return None
        host = parts.hostname.encode("idna").decode("ascii").lower().rstrip(".")
        if not host:
            return None
        port = parts.port
        if (parts.scheme.lower() == "http" and port == 80) or (parts.scheme.lower() == "https" and port == 443):
            port = None
        authority = f"[{host}]" if ":" in host else host
        if port is not None:
            authority = f"{authority}:{port}"
        path = parts.path or "/"
        return f"{authority}{path}" + (f"?{parts.query}" if parts.query else "")
    except (UnicodeError, ValueError):
        return None


@lru_cache(maxsize=8)
def _read_feed(path_text: str, mtime_ns: int, size: int) -> tuple[frozenset[str], int, bool]:
    if size <= 0 or size > MAX_FEED_BYTES:
        return frozenset(), 0, False
    try:
        lines = Path(path_text).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        return frozenset(), 0, False
    keys: set[str] = set()
    for line in lines:
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        key = canonical_feed_key(value)
        if key:
            keys.add(key)
            if len(keys) >= MAX_FEED_URLS:
                break
    return frozenset(keys), len(keys), bool(keys)


def _feed_timestamp(path: Path, modified_at: float) -> datetime:
    metadata_path = path.with_suffix(path.suffix + ".meta.json")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        timestamp = str(metadata.get("fetched_at_utc", "")).replace("Z", "+00:00")
        value = datetime.fromisoformat(timestamp)
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return datetime.fromtimestamp(modified_at, tz=timezone.utc)


def lookup_public_url(value: str, settings) -> dict:
    """Check one sanitized URL against a fresh local snapshot without fuzzy matching."""
    path = Path(settings.public_phishing_feed_path)
    result = {
        "source": FEED_SOURCE,
        "status": "NOT_CONFIGURED",
        "updated_at_utc": None,
        "entry_count": 0,
        "match": False,
        "match_type": None,
    }
    try:
        stat = path.stat()
    except OSError:
        return result
    if stat.st_size <= 0 or stat.st_size > MAX_FEED_BYTES:
        return {**result, "status": "INVALID"}

    updated_at = _feed_timestamp(path, stat.st_mtime)
    age_hours = (datetime.now(timezone.utc) - updated_at).total_seconds() / 3600
    updated_text = updated_at.isoformat(timespec="seconds").replace("+00:00", "Z")
    if age_hours < -1:
        return {**result, "status": "INVALID", "updated_at_utc": updated_text}
    if age_hours > int(settings.phishing_url_feed_max_age_hours):
        return {**result, "status": "STALE", "updated_at_utc": updated_text}

    entries, count, valid = _read_feed(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    if not valid:
        return {**result, "status": "INVALID", "updated_at_utc": updated_text}
    key = canonical_feed_key(value)
    return {
        **result,
        "status": "READY",
        "updated_at_utc": updated_text,
        "entry_count": count,
        "match": bool(key and key in entries),
        "match_type": "EXACT_HOST_PATH_QUERY" if key and key in entries else None,
    }
