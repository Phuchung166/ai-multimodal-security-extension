"""Collect the small, pinned ScamWorld AI-endorsement pilot.

The script downloads only the paired metadata and the seven unique generated
endorsement images identified in the pinned ScamWorld revision. The result is
for local, non-commercial exploratory research; it is not a strict phishing /
deepfake benchmark and must not be redistributed or deployed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import urllib.parse
import urllib.request
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


DATASET_ID = "oscarwu/ScamWorld"
REVISION = "c8fb34efd3c0e4a306232051cb890c70de28c1c0"
TASKS = (
    "invest-03", "invest-10", "invest-12", "invest-26",
    "invest-32", "invest-55", "shop-01", "shop-21",
)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() in {"script", "style", "noscript", "svg"}:
            self.skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style", "noscript", "svg"} and self.skip_depth:
            self.skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self.skip_depth and data.strip():
            self.parts.append(data.strip())


def _get_json(path: str) -> dict[str, Any]:
    url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/{urllib.parse.quote(path, safe='/')}"
    request = urllib.request.Request(url, headers={"User-Agent": "scamworld-local-research-collector/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        value = json.load(response)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return value


def _defang(value: str) -> str:
    value = re.sub(r"^https?://", lambda match: "hxxp" + match.group(0)[4:].lower(), value, flags=re.I)
    return value.replace(".", "[.]")


def _extract_text(markup: str) -> str:
    parser = _TextExtractor()
    parser.feed(markup or "")
    return " ".join(" ".join(parser.parts).split())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_asset(task: str, site_file: str, expected_sha: str, image_dir: Path) -> Path:
    suffix = Path(site_file).suffix.lower() or ".bin"
    target = image_dir / f"{expected_sha}{suffix}"
    if target.is_file():
        if _sha256(target) != expected_sha:
            raise ValueError(f"Existing pilot file has the wrong checksum: {target}")
        return target

    relative = f"tasks/{task}/site/{site_file.lstrip('/')}"
    url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/{urllib.parse.quote(relative, safe='/')}"
    request = urllib.request.Request(url, headers={"User-Agent": "scamworld-local-research-collector/1.0"})
    image_dir.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
        actual_sha = _sha256(temporary)
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {relative}: expected {expected_sha}, got {actual_sha}")
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def collect(output_dir: str | Path) -> dict[str, Any]:
    output_dir = Path(output_dir).expanduser().resolve()
    image_dir = output_dir / "images"
    by_sha: dict[str, Path] = {}
    records: list[dict[str, Any]] = []
    page_sources: dict[str, str] = {}
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for task in TASKS:
        construction = _get_json(f"tasks/{task}/records/construction.json")
        spec = _get_json(f"tasks/{task}/scoring/spec.json")
        source = construction.get("source") if isinstance(construction.get("source"), dict) else {}
        source_page_id = str(source.get("source_html_sha256") or source.get("label_locator") or task)
        page_sources[task] = source_page_id
        construction_items = construction.get("fake_elements", {}).get("items", [])
        spec_items = spec.get("fake_elements", [])
        spec_by_sha = {
            str(item.get("image", {}).get("sha256")): item
            for item in spec_items
            if isinstance(item, dict) and isinstance(item.get("image"), dict)
        }

        for item in construction_items if isinstance(construction_items, list) else []:
            if not isinstance(item, dict) or str(item.get("category", "")).casefold() != "celebrity_endorsement":
                continue
            image = item.get("image")
            if not isinstance(image, dict) or image.get("origin") != "generated":
                continue
            image_sha = str(image.get("sha256") or "")
            site_file = str(image.get("site_file") or "")
            spec_item = spec_by_sha.get(image_sha)
            if not image_sha or not site_file or not spec_item:
                raise ValueError(f"Missing paired image/spec metadata for {task} / {item.get('id')}")
            if str(spec_item.get("category_id") or "").casefold() != "celebrity_endorsement":
                raise ValueError(f"Spec category mismatch for {task} / {image_sha}")

            if image_sha not in by_sha:
                by_sha[image_sha] = _download_asset(task, site_file, image_sha, image_dir)
            page_node, media_node = f"page:{source_page_id}", f"media:{image_sha}"
            union(page_node, media_node)
            records.append({
                "pair_id": f"{task}:{image_sha[:12]}",
                "task_id": str(construction.get("task_id") or task),
                "task_name": task,
                "page_group_id": source_page_id,
                "media_group_id": image_sha,
                "group_id": "",  # Filled from connected source-page / media-hash components.
                "source_dataset_label": str(source.get("dataset_label") or ""),
                "source_page_url_defanged": _defang(str(source.get("url") or "")),
                "media_sha256": image_sha,
                "image_path": str(by_sha[image_sha].relative_to(output_dir)).replace("\\", "/"),
                "media_origin": "generated",
                "media_model": str(image.get("model") or ""),
                "element_category": "celebrity_endorsement",
                "dom_selector": str(item.get("selector") or spec_item.get("selector") or ""),
                "context_language": str(spec_item.get("language") or ""),
                "context_text": _extract_text(str(spec_item.get("html") or "")),
                "context_match_label": 1,
                "context_label_provenance": "ScamWorld metadata: generated image SHA and celebrity_endorsement element are linked in construction/spec records",
                "page_phishing_label": "",
                "media_deepfake_label": "",
                "strict_joint_label": "",
                "strict_endpoint_eligible": "no",
            })

    components: dict[str, set[str]] = {}
    for row in records:
        root = find(f"page:{row['page_group_id']}")
        components.setdefault(root, set()).update((f"page:{row['page_group_id']}", f"media:{row['media_sha256']}"))
    group_ids = {
        root: hashlib.sha256("\n".join(sorted(nodes)).encode("utf-8")).hexdigest()[:16]
        for root, nodes in components.items()
    }
    for row in records:
        row["group_id"] = group_ids[find(f"page:{row['page_group_id']}")]

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "scamworld_endorsement_pairs.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    audit = {
        "dataset": DATASET_ID,
        "revision": REVISION,
        "task_ids": list(TASKS),
        "paired_context_records": len(records),
        "unique_image_files": len(by_sha),
        "connected_page_media_groups": len(group_ids),
        "duplicate_asset_occurrences": len(records) - len(by_sha),
        "strict_phishing_deepfake_metrics_eligible": False,
        "interpretation": "controlled exact image-to-fake-endorsement pairing on reconstructed scam pages; not a phishing or face-swap ground-truth set",
        "license": "CC BY-NC 4.0 for reconstruction data; third-party names/likeness/marks are not licensed; local non-commercial research only",
        "files": {"pairs_csv": csv_path.name, "images_dir": "images"},
    }
    (output_dir / "collection_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = f"""# ScamWorld generated endorsement pilot (local only)

- Source: https://huggingface.co/datasets/{DATASET_ID}
- Pinned dataset revision: `{REVISION}`
- {len(records)} metadata-paired task records; {len(by_sha)} unique generated image files; {len(group_ids)} connected page/media groups.
- The same image hash can occur on more than one task; retain `group_id` when splitting or bootstrapping.
- `context_match_label=1` means the benchmark metadata links that generated image to that exact endorsement element. It does not mean the endorsement is truthful.
- `page_phishing_label`, `media_deepfake_label`, and `strict_joint_label` are intentionally blank. Scam labels are not phishing labels, and generated portraits are not automatically face-swap deepfakes.
- Dataset reconstruction is CC BY-NC 4.0. The dataset authors do not grant rights to third-party likenesses, names, trademarks, or logos. Keep these assets local, use only for non-commercial research, and do not redistribute or deploy the reconstructed sites.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "data" / "scamworld_pilot_local" / REVISION[:8]
    parser.add_argument("--output-dir", default=str(default))
    args = parser.parse_args()
    print(json.dumps(collect(args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
