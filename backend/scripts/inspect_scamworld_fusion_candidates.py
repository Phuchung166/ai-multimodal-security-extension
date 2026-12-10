"""Inspect ScamWorld's authored metadata for page-linked generated media.

This utility does not assign strict phishing/deepfake labels and does not
produce evaluation metrics. It creates a review manifest for the small,
controlled synthetic-media-on-scam-page pilot described in the research note.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
import hashlib


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _defang_url(value: str) -> str:
    value = re.sub(
        r"^https?://", lambda match: "hxxp" + match.group(0)[4:].lower(), value, flags=re.IGNORECASE
    )
    return re.sub(r"\.", "[.]", value)


def inspect_scamworld(root: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return generated fake-element media candidates and a compact audit."""
    root = Path(root).expanduser().resolve()
    tasks_root = root / "tasks" if (root / "tasks").is_dir() else root
    if not tasks_root.is_dir():
        raise FileNotFoundError(f"ScamWorld tasks directory not found: {tasks_root}")

    construction_files = sorted(tasks_root.glob("*/records/construction.json"))
    if not construction_files:
        raise FileNotFoundError(
            f"No */records/construction.json files under {tasks_root}; "
            "download ScamWorld task files before running this inspection."
        )

    rows: list[dict[str, Any]] = []
    row_group_nodes: list[tuple[str, str]] = []
    tasks_seen: set[str] = set()
    task_source_labels: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    endorsement_generated: Counter[str] = Counter()
    missing_media_files = 0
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

    for construction_path in construction_files:
        record = _read_json(construction_path)
        task_id = str(record.get("task_id") or record.get("task") or construction_path.parent.parent.name)
        tasks_seen.add(task_id)
        source = record.get("source") if isinstance(record.get("source"), dict) else {}
        source_label = str(source.get("dataset_label") or "")
        task_source_labels[source_label or "(not recorded)"] += 1
        source_sha = str(source.get("source_html_sha256") or "")
        page_group = source_sha or str(source.get("label_locator") or task_id)
        source_dataset = str(source.get("dataset") or "")
        source_url = str(source.get("url") or "")
        page_kind = "scam_reconstruction" if source.get("scam_basis") == "dataset_label" else "unknown_source_truth"

        fake_elements = record.get("fake_elements")
        items = fake_elements.get("items", []) if isinstance(fake_elements, dict) else []
        if not isinstance(items, list):
            continue

        for index, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            image = item.get("image")
            if not isinstance(image, dict):
                continue
            image_origin = str(image.get("origin") or "").strip().casefold()
            if image_origin != "generated":
                continue

            category = str(item.get("category") or item.get("category_id") or "unknown")
            site_file = str(image.get("site_file") or "")
            relative_asset = site_file.lstrip("/\\")
            site_root = (construction_path.parent.parent / "site").resolve()
            asset_path = (site_root / relative_asset).resolve() if relative_asset else site_root
            inside_site = asset_path == site_root or site_root in asset_path.parents
            asset_exists = bool(site_file) and inside_site and asset_path.is_file()
            if site_file and not asset_exists:
                missing_media_files += 1

            category_counts[category] += 1
            is_generated_endorsement = category.casefold() == "celebrity_endorsement"
            if is_generated_endorsement:
                endorsement_generated[task_id] += 1

            media_sha = str(image.get("sha256") or "")
            page_node = f"page:{page_group}"
            media_node = f"media:{media_sha or site_file or item.get('id') or task_id}"
            union(page_node, media_node)
            row_group_nodes.append((page_node, media_node))

            rows.append({
                "task_id": task_id,
                "group_id": "",  # Filled from connected page/image components after scanning all tasks.
                "source_page_group_id": page_group,
                "media_group_id": media_sha or site_file or str(item.get("id") or task_id),
                "source_dataset": source_dataset,
                "source_dataset_label": source_label,
                "source_page_url_defanged": _defang_url(source_url) if source_url else "",
                "page_kind": page_kind,
                "page_phishing_label": "",  # ScamWorld's scam label is not strict phishing ground truth.
                "media_path": str(asset_path) if asset_exists else "",
                "media_sha256": media_sha,
                "media_origin": image_origin,
                "media_model": str(image.get("model") or ""),
                "fake_element_id": str(item.get("id") or f"{task_id}:{index}"),
                "fake_element_category": category,
                "dom_selector": str(item.get("selector") or ""),
                "claim_relation_candidate": "synthetic_endorsement" if is_generated_endorsement else "other_generated_fake_element",
                "strict_deepfake_label": "",  # Generated portrait is not automatically a face-swap deepfake.
                "strict_joint_label": "",  # Requires manual phishing, media and CTA adjudication.
                "annotation_status": "candidate_metadata_only",
                "strict_endpoint_eligible": "no",
                "eligibility_reason": "scam reconstruction; generated media; no adjudicated strict phishing/deepfake/CTA labels",
                "asset_exists": str(asset_exists).lower(),
            })

    component_nodes: dict[str, set[str]] = {}
    for page_node, media_node in row_group_nodes:
        root_node = find(page_node)
        component_nodes.setdefault(root_node, set()).update((page_node, media_node))
    component_ids = {
        root_node: hashlib.sha256("\n".join(sorted(nodes)).encode("utf-8")).hexdigest()[:16]
        for root_node, nodes in component_nodes.items()
    }
    for row, (page_node, _) in zip(rows, row_group_nodes):
        row["group_id"] = component_ids[find(page_node)]

    unique_hashes = {row["media_sha256"] for row in rows if row["media_sha256"]}
    endorsement_rows = [row for row in rows if row["fake_element_category"].casefold() == "celebrity_endorsement"]
    unique_endorsement_hashes = {row["media_sha256"] for row in endorsement_rows if row["media_sha256"]}

    report = {
        "dataset": "ScamWorld",
        "root": str(root),
        "task_count_with_construction_metadata": len(tasks_seen),
        "generated_fake_element_media_candidates": len(rows),
        "unique_generated_fake_element_images_by_sha256": len(unique_hashes),
        "generated_celebrity_endorsement_media_candidates": sum(endorsement_generated.values()),
        "unique_generated_celebrity_endorsement_images_by_sha256": len(unique_endorsement_hashes),
        "leakage_group_count_after_page_and_media_hash_union": len(component_ids),
        "generated_media_by_fake_element_category": dict(sorted(category_counts.items())),
        "source_dataset_label_counts": dict(sorted(task_source_labels.items())),
        "missing_asset_files": missing_media_files,
        "strict_joint_metrics_eligible": False,
        "scope": "exploratory synthetic-media relation pilot only; not a phishing+deepfake benchmark",
        "license_note": "Website/task reconstruction data is CC BY-NC 4.0; third-party likeness and mark rights are not granted.",
    }
    return rows, report


def write_candidates(rows: list[dict[str, Any]], report: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "scamworld_generated_media_candidates.csv"
    json_path = output_dir / "scamworld_candidate_audit.json"
    fieldnames = list(rows[0]) if rows else [
        "task_id", "group_id", "source_dataset", "source_dataset_label", "source_page_url_defanged",
        "source_page_group_id", "media_group_id",
        "page_kind", "page_phishing_label", "media_path", "media_sha256", "media_origin",
        "media_model", "fake_element_id", "fake_element_category", "dom_selector",
        "claim_relation_candidate", "strict_deepfake_label", "strict_joint_label",
        "annotation_status", "strict_endpoint_eligible", "eligibility_reason", "asset_exists",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="ScamWorld dataset folder or its tasks/ directory")
    parser.add_argument("--output-dir", required=True, help="Directory for the review CSV and audit JSON")
    args = parser.parse_args()
    rows, report = inspect_scamworld(args.root)
    csv_path, json_path = write_candidates(rows, report, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Candidate manifest: {csv_path}")
    print(f"Audit summary: {json_path}")
    print("No strict phishing/deepfake labels or model metrics were assigned.")


if __name__ == "__main__":
    main()
