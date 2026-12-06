"""Run the trained phishing model on a URL and optional local HTML."""
import argparse
import json
from pathlib import Path

from phishing_runtime import PhishingRuntime


def load_runtime():
    return PhishingRuntime(Path(__file__).resolve().parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--url")
    actions.add_argument("--self-test", action="store_true")
    parser.add_argument("--html-file", type=Path)
    parser.add_argument("--embedding", action="store_true")
    args = parser.parse_args()
    if args.self_test and args.html_file:
        parser.error("--html-file requires --url")
    runtime = load_runtime()
    if args.self_test:
        path = Path(__file__).with_name("reports") / "smoke_test.json"
        fixture = json.loads(path.read_text(encoding="utf-8"))
        url, html = fixture["url"], fixture["html"]
        result = dict(
            with_html=runtime.analyze(url, html), url_only=runtime.analyze(url),
            combined=runtime.analyze(url, html, include_embedding=True),
            combined_url_only=runtime.analyze(url, include_embedding=True),
        )
        for case, actual in result.items():
            expected = fixture["expected"][case]
            if (actual["route"] != expected["route"]
                    or actual["threshold"] != expected["threshold"]
                    or abs(actual["phishing_probability"] - expected["phishing_probability"]) > 1e-6):
                raise RuntimeError(f"Self-test did not match recorded result: {case}")
            if "embedding" in expected:
                import numpy as np
                if (actual["embedding_sha256"] != expected["embedding_sha256"]
                        or not np.allclose(actual["embedding"], expected["embedding"], atol=1e-5)):
                    raise RuntimeError(f"Embedding self-test did not match: {case}")
    else:
        html = args.html_file.read_text(encoding="utf-8") if args.html_file else None
        result = runtime.analyze(args.url, html, include_embedding=args.embedding)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
