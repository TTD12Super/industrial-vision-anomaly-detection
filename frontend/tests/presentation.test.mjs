import test from "node:test";
import assert from "node:assert/strict";
import { confidenceLabel, formatScore, modeLabel, renderProvenance, safeMetadata } from "../src/presentation.mjs";

test("missing anomaly metrics stay unavailable instead of being coerced to zero", () => {
  assert.equal(formatScore(null), "Not available");
  assert.equal(formatScore(undefined), "Not available");
  assert.equal(formatScore(0), "0.0000");
  assert.equal(formatScore(0.125), "0.1250");
});

test("single-category records show assignment and not-applicable confidence", () => {
  const html = renderProvenance({ category: "widget", assigned_category: "widget", classifier_mode: "single_category", category_source: "trusted_context", classification_confidence: null });
  assert.match(html, /Assigned category/);
  assert.match(html, /Trusted assignment/);
  assert.match(html, /Not applicable/);
  assert.doesNotMatch(html, /1\.0%|0\.0%/);
});

test("multiclass prediction and exact zero confidence are represented accurately", () => {
  const html = renderProvenance({ category: "gear", predicted_category: "gear", classifier_mode: "multiclass_logistic_regression", category_source: "classifier", classification_confidence: 0 });
  assert.match(html, /Classifier prediction/);
  assert.match(html, /0\.0%/);
  assert.match(html, /Multiclass Logistic Regression/);
});

test("legacy and unknown metadata degrade without fabricated values", () => {
  const legacy = renderProvenance({ category: "historic_part" });
  assert.match(legacy, /Recorded category/);
  assert.match(legacy, /provenance is unavailable/);
  assert.match(legacy, /Classifier mode<\/span><b>Unavailable/);
  assert.equal(modeLabel("future_mode"), "Unrecognized mode: future_mode");
});

test("configured localization identity and compatibility remain visible when no map was produced", () => {
  const html = renderProvenance({ localization: { method: "raw_patchcore", status: "unavailable" }, configured_localization_manifest_sha256: "c".repeat(64), localization_pair_compatible: false });
  assert.match(html, /Configured localization manifest/);
  assert.match(html, /Not compatible/);
});

test("untrusted display strings are escaped and private filesystem paths are omitted", () => {
  const value = `<img src=x onerror="alert(1)">`;
  const html = renderProvenance({
    category: value, model_id: value, dataset_id: "C:\\Users\\someone\\private\\dataset",
    classifier_mode: "unknown<script>", category_source: "<script>bad</script>",
  });
  assert.doesNotMatch(html, /<img|<script/);
  assert.match(html, /&lt;img/);
  assert.match(html, /&lt;script&gt;/);
  assert.doesNotMatch(html, /someone|private/);
  assert.equal(safeMetadata("C:\\Users\\name\\x"), null);
  assert.equal(safeMetadata("/var/lib/inspectra/model"), null);
  assert.equal(safeMetadata("file:///private/model"), null);
});

test("confidence does not coerce null or absent metadata to a numeric default", () => {
  assert.equal(confidenceLabel({ classification_confidence: null, classifier_mode: "single_category", assigned_category: "part" }), "Not applicable");
  assert.equal(confidenceLabel({ classification_confidence: 0 }), "0.0%");
  assert.equal(confidenceLabel({}), "Unavailable");
});
