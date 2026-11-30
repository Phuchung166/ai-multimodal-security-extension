"""Download the OpenPhish Community text feed to the local ignored data folder."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))
from services.pipelines.public_phishing_feed import canonical_feed_key  # noqa: E402


FEED_URL = "https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt"
USER_AGENT = "AI-Multimodal-Security-Extension-Academic-Research/1.0"
MAX_BYTES = 20 * 1024 * 1024
MIN_VALID_URLS = 50
OUTPUT_PATH = PROJECT_ROOT / "modulePhishing" / "data" / "openphish_community.txt"
METADATA_PATH = OUTPUT_PATH.with_suffix(OUTPUT_PATH.suffix + ".meta.json")


def main() -> int:
    request = Request(FEED_URL, headers={"User-Agent": USER_AGENT, "Accept": "text/plain"})
    try:
        with urlopen(request, timeout=30) as response:
            if response.status != 200:
                raise RuntimeError(f"Feed source returned HTTP {response.status}.")
            payload = response.read(MAX_BYTES + 1)
    except Exception as error:
        raise SystemExit(f"Could not download OpenPhish Community Feed: {error}") from error

    if not payload or len(payload) > MAX_BYTES:
        raise SystemExit("Feed is empty or exceeds the 20 MiB size limit; existing snapshot was left unchanged.")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise SystemExit("Feed is not valid UTF-8; existing snapshot was left unchanged.") from error
    valid_urls = {
        key for line in text.splitlines()
        if (key := canonical_feed_key(line.strip()))
    }
    if len(valid_urls) < MIN_VALID_URLS:
        raise SystemExit(
            f"Feed contained only {len(valid_urls)} valid unique URLs; existing snapshot was left unchanged."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = OUTPUT_PATH.with_suffix(OUTPUT_PATH.suffix + ".tmp")
    temporary_path.write_bytes(payload)
    temporary_path.replace(OUTPUT_PATH)
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    metadata = {
        "source": "OpenPhish Community Feed",
        "source_url": FEED_URL,
        "fetched_at_utc": fetched_at,
        "record_count": len(valid_urls),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    temporary_metadata = METADATA_PATH.with_suffix(METADATA_PATH.suffix + ".tmp")
    temporary_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary_metadata.replace(METADATA_PATH)
    print(f"Saved {len(valid_urls):,} valid unique URLs to {OUTPUT_PATH}")
    print(f"Snapshot time: {fetched_at}")
    print("The feed stays local and is excluded from Git; do not redistribute it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
