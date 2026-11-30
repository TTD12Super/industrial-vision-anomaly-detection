import test from "node:test";
import assert from "node:assert/strict";
import { renderLocalizationNote, renderResultArtifacts } from "../src/localization.js";
import { absoluteUrl } from "../src/api.js";

globalThis.localStorage = { getItem: () => "http://localhost:8000" };

const input = "/api/detections/abc/input";
const heatmap = "/api/detections/abc/heatmap";
const overlay = "/api/detections/abc/overlay";

test("GOOD PatchCore result renders the original and no defect images", () => {
  const result = {
    decision: "GOOD", decision_method: "exact_knn",
    result: { input_url: input, heatmap_url: null, overlay_url: null },
    localization: { method: "raw_patchcore", status: "not_run" },
  };
  const markup = renderResultArtifacts(result);
  assert.match(markup, new RegExp(absoluteUrl(input)));
  assert.doesNotMatch(markup, /heatmap|overlay/i);
  assert.match(renderLocalizationNote(result), /not run/);
});

test("DEFECT success displays Raw PatchCore images and separate threshold labels", () => {
  const result = {
    decision: "DEFECT", decision_method: "exact_knn",
    result: { input_url: input, heatmap_url: heatmap, overlay_url: overlay },
    localization: { method: "raw_patchcore", status: "success", pixel_threshold: 0.28 },
  };
  const markup = renderResultArtifacts(result);
  assert.match(markup, /Raw PatchCore heatmap/);
  assert.match(markup, /Raw PatchCore overlay/);
  const note = renderLocalizationNote(result);
  assert.match(note, /Decision method: Exact-kNN/);
  assert.match(note, /PatchCore pixel threshold/);
  assert.match(note, /not probabilities/);
});

test("failed or unavailable localization has no broken image placeholder", () => {
  for (const status of ["failed", "unavailable"]) {
    const result = {
      decision: "DEFECT", result: { input_url: input, heatmap_url: null, overlay_url: null },
      localization: { method: "raw_patchcore", status },
    };
    const markup = renderResultArtifacts(result);
    assert.match(markup, /Stored input image/);
    assert.doesNotMatch(markup, /heatmap|overlay/i);
    assert.match(renderLocalizationNote(result), /decision is available/i);
  }
});

test("legacy records render only present URLs and are not labeled PatchCore", () => {
  const result = { result: { input_url: input, heatmap_url: heatmap, overlay_url: null } };
  const markup = renderResultArtifacts(result);
  assert.match(markup, /Legacy anomaly heatmap/);
  assert.doesNotMatch(markup, /src=""/);
  assert.doesNotMatch(markup, /PatchCore/);
  assert.match(renderLocalizationNote(result), /^$/);
});

test("batch input fallback renders while missing localization URLs stay absent", () => {
  const result = {
    decision: "DEFECT", result: { heatmap_url: null, overlay_url: null },
    localization: { method: "raw_patchcore", status: "failed" },
  };
  const markup = renderResultArtifacts(result, { fallbackInputUrl: "blob:input" });
  assert.match(markup, /blob:input/);
  assert.doesNotMatch(markup, /src=""|heatmap|overlay/i);
});
