---
pretty_name: ScamWeb
license: cc-by-4.0
task_categories:
  - image-classification
  - text-classification
size_categories:
  - 1K<n<10K
configs:
  - config_name: samples
    default: true
    data_files:
      - split: full
        path: samples/*.parquet
  - config_name: artifacts
    data_files:
      - split: full
        path: artifacts/*.parquet
  - config_name: preview
    data_files:
      - split: full
        path: preview/*.parquet
tags:
  - multimodal
  - multilingual
  - cybersecurity
  - fraud-detection
  - visual-grounding
  - explainability
  - screenshots
---

# ScamWeb

**A Multimodal Benchmark for Grounded Understanding of Cyber-enabled Fraud Webpages**

[Project page](https://kirito14it.github.io/ScamWeb/) · [Code and evaluation protocol](https://github.com/Kirito14IT/ScamWeb) · [License](LICENSE)

## MHTML access

The public release includes webpage metadata, screenshots, and annotations. Original webpage source files (MHTML archives) are available by contacting a coauthor of the ScamWeb paper. Please include the `sample_id` values you need and a brief description of your research use.

公开版本提供网页元数据、截图和标注。原始网页源文件（MHTML 归档）请联系 ScamWeb 论文合作者获取，并附上所需的 `sample_id` 及简要研究用途。

## Benchmark

ScamWeb evaluates fraud detection, fraud subtype classification, localization of deceptive evidence on a screenshot, and the explanations for that evidence. The frozen benchmark contains 5,658 webpages: 3,416 expert-annotated scam pages and 2,242 benign pages. It covers 25 scam subtypes and 5,489 expert-annotated evidence regions. The broader collection includes an additional 4,368 auxiliary machine-annotated scam pages outside the frozen evaluation set.

Experts annotated each scam page's subtype, language, and description. Each evidence region has a bounding box in the original screenshot's `xyxy` pixel coordinates and an explanation. The code repository defines the evaluation metrics, taxonomy, and fixed 70/15/15 train/validation/test partition. Archive-dependent experiments require access to MHTML and should follow the paper's structural-evidence protocol.

## Data files

| Configuration | Split | Rows | Contents |
| --- | --- | ---: | --- |
| `samples` (default) | `full` | 5,658 | Webpage metadata, original screenshots when available, and expert annotations |
| `preview` | `full` | 5,658 | A lightweight view of the same records with text and annotation fields |
| `artifacts` | `full` | 7,844 | Auxiliary machine annotations, collection workbook, and annotation documentation |

`samples` identifies each record by `sample_id` and `source_id`. It provides `category`, `url`, and `title`. Scam records also include `scam_type`, `language`, `description`, and `annotations_json`. The `image` field contains a screenshot when `image_available` is true. The original expert annotation is available in `manual_annotation_bytes` where provided. Machine annotations in `artifacts` are auxiliary. Use the expert annotations in `samples` for benchmark evaluation. File hashes are listed in [the shard manifest](shards_manifest.json).

## Load the dataset

```python
import json

from datasets import Image, load_dataset

pages = load_dataset(
    "kirco567/ScamWeb-Dataset",
    "samples",
    split="full",
    streaming=True,
)
pages = pages.cast_column("image", Image(decode=False))
page = next(iter(pages))
regions = json.loads(page["annotations_json"]) if page["annotations_json"] else []
png_bytes = page["image"]["bytes"] if page["image_available"] else None
```

Use the `preview` configuration to browse metadata and annotations without loading screenshots. Record the dataset revision alongside reported results. URLs identify captured pages, which may have changed since collection. Treat them as metadata and avoid visiting them automatically.

## Attribution and license

The benign webpages were sourced from *LegitPhish: A large-scale annotated dataset for URL-based phishing detection*, Potpelwar, Kulkarni, and Waghmare, *Data in Brief* 63 (2025), 111972.

The contributors' original annotations, documentation, and curation are released under [CC BY 4.0](LICENSE) to the extent that the contributors hold the relevant rights. Third-party webpage content reproduced in screenshots remains subject to its original rights and applicable terms. The benchmark code has its own license.
