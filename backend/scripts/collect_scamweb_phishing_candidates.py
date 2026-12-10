"""Collect metadata for ScamWeb's phishing-page candidate set.

This does not fetch live sites, MHTML, or image bytes. The exported URLs are
defanged, and row indices point to the pinned Hugging Face samples split.
"""
from __future__ import annotations

import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


DATASET = "kirco567/ScamWeb-Dataset"
CONFIG = "samples"
SPLIT = "full"
BASE = "https://datasets-server.huggingface.co/rows"
HUB_API = f"https://huggingface.co/api/datasets/{DATASET}"
OUT = Path(__file__).resolve().parents[1] / "data" / "scamweb_phishing_candidates.csv"
REPORT = Path(__file__).resolve().parents[1] / "reports" / "paired_deepfake_phishing_fusion_v1" / "scamweb_candidate_collection.json"
PAGE_SIZE = 20
THROTTLE_SECONDS = 0.25


def get_json(url: str, retries: int = 5) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "RHF-research-data-audit/1.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == retries - 1:
                detail = error.read().decode("utf-8", "replace")[:500]
                raise RuntimeError(f"Dataset API returned HTTP {error.code}: {detail}") from error
            retry_after = error.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else min(2 ** attempt, 30)
            time.sleep(delay)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 12))
    raise RuntimeError("Dataset API retry limit reached.")


def rows_at(offset: int, length: int) -> list[dict]:
    params = urllib.parse.urlencode({
        "dataset": DATASET, "config": CONFIG, "split": SPLIT,
        "offset": offset, "length": length,
    })
    try:
        data = get_json(f"{BASE}?{params}")
    except RuntimeError as error:
        if "HTTP 422" in str(error) and length > 1:
            left = length // 2
            return rows_at(offset, left) + rows_at(offset + left, length - left)
        raise
    return [item["row"] for item in data.get("rows", [])]


def defang_url(value: str) -> str:
    value = str(value or "")
    value = value.replace("https://", "hxxps://").replace("http://", "hxxp://")
    scheme, sep, rest = value.partition("://")
    if sep:
        host, slash, tail = rest.partition("/")
        host = host.replace(".", "[.]")
        return f"{scheme}://{host}{slash}{tail}"
    return value


def candidate_from(row_index: int, row: dict, revision: str) -> dict | None:
    if str(row.get("category", "")).casefold() != "scam":
        return None
    if str(row.get("scam_type", "")).strip().casefold() != "phishing":
        return None
    image = row.get("image") or {}
    annotation = row.get("annotations_json") or ""
    return {
        "sample_id": row.get("sample_id", ""),
        "source_id": row.get("source_id", ""),
        "row_index": row_index,
        "dataset_revision": revision,
        "page_type": "credential/payment phishing candidate",
        "scam_type": row.get("scam_type", ""),
        "language": row.get("language", ""),
        "title": row.get("title", ""),
        "source_url_defanged": defang_url(row.get("url", "")),
        "description": row.get("description", ""),
        "evidence_annotations_json": annotation if isinstance(annotation, str) else json.dumps(annotation, ensure_ascii=False),
        "screenshot_available": bool(row.get("image_available")),
        "screenshot_width": image.get("width", "") if isinstance(image, dict) else "",
        "screenshot_height": image.get("height", "") if isinstance(image, dict) else "",
        "media_deepfake_label": "",
        "claim_link_label": "",
        "action_link_label": "",
        "sensitive_action_label": "",
        "paired_status": "NEEDS_MEDIA_AND_RELATION_ANNOTATION",
        "license": "CC BY 4.0 for contributor-held annotations; third-party page content retains original rights",
    }


def main() -> None:
    info = get_json(HUB_API)
    revision = str(info.get("sha", ""))
    if not revision:
        raise RuntimeError("Could not pin the current dataset revision.")
    meta = rows_at(0, 1)
    if not meta:
        raise RuntimeError("Could not read the dataset's first row.")
    total = 5658  # Frozen benchmark size in the dataset card; checked again at the tail.
    last = rows_at(total - 1, 1)
    if not last:
        raise RuntimeError("The pinned benchmark row count changed; review the dataset card before continuing.")

    first_scam = rows_at(2242, 1)[0]
    preceding_row = rows_at(2241, 1)[0]
    start_offset = 2242 if first_scam.get("category") == "scam" and preceding_row.get("category") == "benign" else 0
    offsets = list(range(start_offset, total, PAGE_SIZE))
    candidates: list[dict] = []
    completed = 0
    for offset in offsets:
        rows = rows_at(offset, min(PAGE_SIZE, total - offset))
        for within, row in enumerate(rows):
            record = candidate_from(offset + within, row, revision)
            if record:
                candidates.append(record)
        completed += 1
        if completed % 25 == 0 or completed == len(offsets):
            print(f"Fetched {completed}/{len(offsets)} metadata pages; candidates={len(candidates)}", flush=True)
        time.sleep(THROTTLE_SECONDS)

    final_info = get_json(HUB_API)
    if final_info.get("sha") != revision:
        raise RuntimeError("ScamWeb changed during collection; discard this CSV and rerun against a stable revision.")

    candidates.sort(key=lambda item: item["row_index"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if candidates:
        with OUT.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(candidates[0]))
            writer.writeheader()
            writer.writerows(candidates)
    report = {
        "dataset": DATASET,
        "dataset_revision": revision,
        "split": SPLIT,
        "rows_scanned": total,
        "phishing_candidates": len(candidates),
        "screenshots_available": sum(bool(row["screenshot_available"]) for row in candidates),
        "candidate_csv": str(OUT),
        "collection_scope": "metadata and screenshot availability only; no live URLs, MHTML, or image bytes fetched",
        "license_note": "Use screenshots locally for research only after reviewing third-party content rights; do not redistribute them by default.",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
