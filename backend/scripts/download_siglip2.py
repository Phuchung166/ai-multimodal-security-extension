"""Fetch the public KerasHub SigLIP2 preset for optional local inference."""
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    destination = Path(__file__).resolve().parents[1] / "models" / "siglip2_base_patch16_224"
    snapshot_download(
        "keras/siglip2_base_patch16_224",
        local_dir=destination,
        allow_patterns=[
            "config.json", "image_converter.json", "metadata.json",
            "tokenizer.json", "assets/tokenizer/vocabulary.spm", "model.weights.h5",
        ],
        max_workers=2,
    )
    print(destination)


if __name__ == "__main__":
    main()
