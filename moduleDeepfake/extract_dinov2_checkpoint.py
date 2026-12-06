"""Extract only the selected DINOv2 + block-DCT checkpoint from a Kaggle output ZIP."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = "deepfake_hidf_200k_segdeep"
SELECTED_MODELS = f"{OUTPUT_ROOT}/results/selected_models.csv"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(archive: Path, destination: Path, overwrite: bool = False) -> dict:
    archive = archive.expanduser().resolve()
    destination = destination.expanduser().resolve()
    weights_dir = (ROOT / "moduleDeepfake" / "weights").resolve()
    if not destination.is_relative_to(weights_dir):
        raise ValueError(f"Destination must stay inside {weights_dir}")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Checkpoint already exists: {destination}; pass --overwrite to replace it.")
    if not archive.is_file():
        raise FileNotFoundError(f"Kaggle output ZIP not found: {archive}")

    with zipfile.ZipFile(archive) as source:
        selected = list(csv.DictReader(io.StringIO(source.read(SELECTED_MODELS).decode("utf-8"))))
        row = next((item for item in selected if item.get("backbone") == "dinov2"
                    and item.get("variant") == "frequency"), None)
        if not row:
            raise ValueError("selected_models.csv has no selected dinov2/frequency checkpoint.")

        run_id = row["selected_run"]
        checkpoint_name = Path(row["checkpoint"]).name
        checkpoint_member = f"{OUTPUT_ROOT}/models/{run_id}/{checkpoint_name}"
        state_member = f"{OUTPUT_ROOT}/models/{run_id}/state.json"
        state = json.loads(source.read(state_member).decode("utf-8"))
        expected_sha = str(state.get("best", {}).get("sha256", "")).lower()
        if len(expected_sha) != 64:
            raise ValueError("Selected run has no valid SHA-256 for its best checkpoint.")

        info = source.getinfo(checkpoint_member)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".partial")
        digest = hashlib.sha256()
        try:
            with source.open(checkpoint_member) as source_stream, temporary.open("wb") as target_stream:
                while chunk := source_stream.read(1024 * 1024):
                    digest.update(chunk)
                    target_stream.write(chunk)
            actual_sha = digest.hexdigest()
            if temporary.stat().st_size != info.file_size or actual_sha != expected_sha:
                raise ValueError(
                    f"Checkpoint verification failed (size={temporary.stat().st_size}, sha256={actual_sha})."
                )
            temporary.replace(destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    provenance = {
        "model": "DINOv2 ViT-B/14 + multi-scale block-DCT(8,16)",
        "checkpoint_file": destination.name,
        "checkpoint_sha256": actual_sha,
        "source_archive": archive.name,
        "source_member": checkpoint_member,
        "selected_run": run_id,
        "best_epoch": state.get("best_epoch"),
        "validation_roc_auc": float(row["validation_roc_auc"]),
        "training_seed": state.get("signature_payload", {}).get("seed"),
        "input_shape": [None, 380, 380, 3],
        "outputs": ["fused", "frequency"],
        "runtime": {
            "tensorflow": state.get("signature_payload", {}).get("tensorflow"),
            "keras": state.get("signature_payload", {}).get("keras"),
            "keras_hub": "0.26.0",
        },
    }
    destination.with_suffix(".json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Kaggle notebook output ZIP")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "moduleDeepfake" / "weights" / "dinov2_frequency_selected.keras",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing local checkpoint")
    args = parser.parse_args()
    print(json.dumps(extract(args.archive, args.output, args.overwrite), indent=2))


if __name__ == "__main__":
    main()
