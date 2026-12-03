"""Validate the unpacked extension's local files and JavaScript syntax."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EXTENSION_ROOT = REPOSITORY_ROOT / "extension"


class ReferencedAssets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths: list[str] = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        for name in ("src", "href"):
            value = attributes.get(name)
            if value:
                self.paths.append(value)


class ExtensionPackageTests(unittest.TestCase):
    def test_manifest_references_existing_extension_files(self):
        manifest_path = EXTENSION_ROOT / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["manifest_version"], 3)

        referenced = [manifest["action"]["default_popup"], manifest["background"]["service_worker"]]
        referenced.extend(manifest.get("icons", {}).values())
        for entry in manifest.get("content_scripts", []):
            referenced.extend(entry.get("js", []))
            referenced.extend(entry.get("css", []))
        for relative_path in referenced:
            with self.subTest(path=relative_path):
                self.assertTrue((EXTENSION_ROOT / relative_path).is_file(), relative_path)

    def test_popup_local_scripts_and_styles_resolve_from_popup_directory(self):
        popup = EXTENSION_ROOT / "popup" / "popup.html"
        parser = ReferencedAssets()
        parser.feed(popup.read_text(encoding="utf-8"))
        for value in parser.paths:
            parsed = urlsplit(value)
            if parsed.scheme or value.startswith("#"):
                continue
            target = (popup.parent / parsed.path).resolve()
            with self.subTest(reference=value):
                self.assertTrue(target.is_file(), f"Popup references missing local asset: {target}")

    def test_client_runtime_assets_exist(self):
        required = [
            "vendor/ort/ort.min.js",
            "vendor/ort/ort-wasm-simd-threaded.jsep.mjs",
            "vendor/ort/ort-wasm-simd-threaded.jsep.wasm",
            "vendor/face_detection_yunet_2026may.onnx",
        ]
        for relative_path in required:
            with self.subTest(path=relative_path):
                self.assertTrue((EXTENSION_ROOT / relative_path).is_file(), relative_path)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed; skipped JS parser checks.")
    def test_extension_javascript_parses(self):
        scripts = [
            EXTENSION_ROOT / "background" / "service_worker.js",
            EXTENSION_ROOT / "content" / "content_script.js",
            EXTENSION_ROOT / "popup" / "popup.js",
        ]
        for script in scripts:
            with self.subTest(script=script.name):
                result = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
