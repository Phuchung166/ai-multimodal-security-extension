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
            "vendor/ort/ort-wasm-simd-threaded.wasm",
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

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed; skipped relation-graph JS behavior checks.")
    def test_relation_graph_badge_and_banner_behavior(self):
        script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const extRoot = process.argv[1];
const sw = require(path.join(extRoot, 'background', 'service_worker.js'));

assert.equal(sw.getBadgeSpecFromFusionState({
  fusionStatus: 'COMPLETED',
  multimodalDecision: 'STRUCTURAL_CONVERGENCE',
}).text, '?');
assert.equal(sw.getBadgeSpecFromFusionState({
  fusionStatus: 'COMPLETED',
  multimodalDecision: 'REVIEW_RELATIONAL_SUPPORT',
}).text, '?');
assert.equal(sw.getBadgeSpecFromFusionState({
  fusionStatus: 'COMPLETED',
  multimodalDecision: 'NO_CONVERGING_EVIDENCE',
}).text, '✓');
assert.equal(sw.getBadgeSpecFromFusionState({
  fusionStatus: 'PARTIAL',
  multimodalDecision: 'NO_CONVERGING_EVIDENCE',
}), null);
const sentMessages = [];
const popupCode = fs.readFileSync(path.join(extRoot, 'popup', 'popup.js'), 'utf8');
const context = {
  URL,
  console,
  chrome: {
    tabs: {
      sendMessage: async (tabId, payload) => {
        sentMessages.push({ tabId, payload });
      },
    },
  },
  document: {
    addEventListener: () => {},
    querySelector: () => null,
    getElementById: () => null,
  },
  window: { addEventListener: () => {}, location: { search: '' } },
  URLSearchParams,
};
vm.runInNewContext(popupCode, context);

assert.equal(context.getRelationGraphDecision({
  status: 'COMPLETED',
  multimodal_fusion: { decision: 'STRUCTURAL_CONVERGENCE' },
}).bannerLevel, 'warning');
assert.equal(context.getRelationGraphDecision({
  status: 'COMPLETED',
  multimodal_fusion: { decision: 'REVIEW_RELATIONAL_SUPPORT' },
}).shouldWarnPage, false);
assert.equal(context.getRelationGraphDecision({
  status: 'PARTIAL',
  multimodal_fusion: { decision: 'NO_CONVERGING_EVIDENCE' },
}), null);

context.syncPageWarningBanner(
  7,
  'https://example.test/login',
  { status: 'COMPLETED', overall_score: 55, score_type: 'CALIBRATED_PROBABILITY' },
  {
    status: 'COMPLETED',
    multimodal_fusion: { decision: 'STRUCTURAL_CONVERGENCE' },
  },
);
assert.equal(sentMessages.at(-1).payload.action, 'showWarningBanner');
assert.equal(sentMessages.at(-1).payload.payload.level, 'warning');


context.syncPageWarningBanner(
  7,
  'https://example.test/safe',
  { status: 'COMPLETED', overall_score: 10, score_type: 'CALIBRATED_PROBABILITY' },
  {
    status: 'COMPLETED',
    multimodal_fusion: { decision: 'NO_CONVERGING_EVIDENCE' },
  },
);
assert.equal(sentMessages.at(-1).payload.action, 'hideWarningBanner');

assert.equal(sw.getBadgeSpecFromFusionState({
  phishingDecision: 'PHISHING_SIGNAL',
}).text, '?');

const ranked = context.selectImagesForScan([
  { id: 'img_0', type: 'image', src: 'https://a.test/icon.png', width: 52, height: 52, direct_action_link: false },
  { id: 'img_1', type: 'image', src: 'https://a.test/hero.jpg', width: 320, height: 320, direct_action_link: true, context_source: 'FIGCAPTION' },
], 1);
assert.equal(ranked.length, 1);
assert.equal(ranked[0].id, 'img_1');

context.syncPageWarningBanner(
  7,
  'https://vn-scam.example/',
  {
    status: 'COMPLETED',
    classification: 'PHISHING',
    overall_score: 91,
    score_type: 'MODEL_SCORE_UNCALIBRATED',
    model_predictions: [
      { model_name: 'tfidf_full', status: 'COMPLETED', classification: 'LEGITIMATE', score: 35, score_type: 'CALIBRATED_PROBABILITY' },
      { model_name: 'tfidf_full_vn_6x', status: 'COMPLETED', classification: 'PHISHING', score: 91, score_type: 'CALIBRATED_PROBABILITY' },
    ],
  },
  null,
);
assert.equal(sentMessages.at(-1).payload.action, 'showWarningBanner');
assert.equal(sentMessages.at(-1).payload.payload.level, 'danger');
"""
        result = subprocess.run(
            ["node", "-e", script, str(EXTENSION_ROOT)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"stdout={result.stdout}\nstderr={result.stderr}")

    def test_content_script_excludes_nav_semantic_container_and_tracks_video_id(self):
        src = (EXTENSION_ROOT / "content" / "content_script.js").read_text(encoding="utf-8")
        self.assertIn("aiwebVidId", src)
        self.assertIn("!rawSemantic.closest('nav')", src)
        self.assertIn("isMeaningfulAltText", src)

    def test_remote_confirmation_background_scan_and_scanner_contract(self):
        popup_src = (EXTENSION_ROOT / "popup" / "popup.js").read_text(encoding="utf-8")
        sw_src = (EXTENSION_ROOT / "background" / "service_worker.js").read_text(encoding="utf-8")
        self.assertIn("const MAX_VIDEO_SECONDS = 120;", popup_src)
        self.assertIn("openPersistentMediaScanner", popup_src)
        self.assertIn("handleBackgroundScan", sw_src)

        script = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('assert/strict');
const extRoot = process.argv[1];
const popupCode = fs.readFileSync(path.join(extRoot, 'popup', 'popup.js'), 'utf8');
let confirmResult = false;
const context = {
  console, URL, Set, Map, Date, Math, Promise, Array, Object, Number, String, Boolean, JSON,
  setTimeout: () => 0, clearTimeout: () => {},
  chrome: {
    runtime: { sendMessage: async () => ({ ok: true }), onMessage: { addListener: () => {} } },
    storage: { local: { get: async () => ({}), set: async () => {}, remove: async () => {} }, onChanged: { addListener: () => {} } },
    tabs: { query: async () => [], sendMessage: async () => ({}) },
  },
  document: {
    addEventListener: () => {}, querySelectorAll: () => [], querySelector: () => null, getElementById: () => null,
  },
  window: {
    addEventListener: () => {}, location: { search: '' },
    confirm: () => context.__confirmResult,
  },
  URLSearchParams,
};
vm.runInNewContext(popupCode + `
  State.settings.apiEndpoint = 'https://remote.example.test';
  __confirmResult = false;
  if (confirmRemotePageSubmission(false) !== false) throw new Error('Expected false for remote page');
  if (confirmRemoteMediaSubmission('ảnh') !== false) throw new Error('Expected false for remote media');
  __confirmResult = true;
  if (confirmRemotePageSubmission(true) !== true) throw new Error('Expected true when user confirms');
  State.settings.apiEndpoint = 'http://localhost:8000';
  __confirmResult = false;
  if (confirmRemotePageSubmission(false) !== true) throw new Error('Expected true for localhost');
`, context);
"""
        result = subprocess.run(
            ["node", "-e", script, str(EXTENSION_ROOT)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, f"stdout={result.stdout}\nstderr={result.stderr}")


if __name__ == "__main__":
    unittest.main()
