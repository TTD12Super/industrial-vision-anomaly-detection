import test from "node:test";
import assert from "node:assert/strict";
import { absoluteUrl, analyzeImage, deleteDetection, getApiBase, getCategories, getDetection, getDetections, getHealth, saveApiBase } from "../src/api.js";

const health = { status: "ok", service: "test", database: "connected", ai: { status: "ready", ready: true, message: "ready", categories: ["wood"] } };
const categories = { categories: ["wood"] };
const links = { input_url: "/api/detections/id/input", heatmap_url: "/api/detections/id/heatmap", overlay_url: "/api/detections/id/overlay" };
const summary = { prediction_id: "id", category: "wood", anomaly_score: 0.2, processing_time_ms: 12, created_at: "2026-10-31T00:00:00Z", result: links };
const detection = { ...summary };
const reply = (body, { status = 200, contentType = "application/json" } = {}) => ({
  ok: status >= 200 && status < 300,
  status,
  headers: { get: name => name === "content-type" ? contentType : null },
  async json() { if (body instanceof Error) throw body; return body; },
});
function mockStorage(value = null) {
  let stored = value;
  globalThis.localStorage = { getItem: () => stored, setItem: (_key, next) => { stored = next; } };
}

test("preserves URL path prefixes for API requests and artifact URLs", async () => {
  mockStorage();
  saveApiBase("https://example.test/service/");
  let requested = "";
  globalThis.fetch = async url => { requested = url; return reply(categories); };
  await getCategories();
  assert.equal(getApiBase(), "https://example.test/service");
  assert.equal(requested, "https://example.test/service/api/categories");
  assert.equal(absoluteUrl(links.input_url), "https://example.test/service/api/detections/id/input");
  assert.equal(absoluteUrl("javascript:alert(1)"), "");
  assert.equal(absoluteUrl("data:image/png;base64,AAAA"), "");
});

test("uses the default API URL if localStorage cannot be read", () => {
  globalThis.localStorage = { getItem() { throw new Error("storage blocked"); } };
  assert.equal(getApiBase(), "http://localhost:8000");
});

test("rejects invalid JSON and non-JSON success responses", async () => {
  mockStorage();
  globalThis.fetch = async () => reply(new Error("bad json"));
  await assert.rejects(getHealth(), /unexpected response/);
  globalThis.fetch = async () => reply("ok", { contentType: "text/plain" });
  await assert.rejects(getHealth(), /unexpected response/);
});

test("rejects structurally invalid successful responses instead of treating them as success", async () => {
  mockStorage();
  globalThis.fetch = async url => String(url).endsWith("/api/health") ? reply({ status: "ok" }) : reply({ items: null, total: 0 });
  await assert.rejects(getHealth(), /unexpected response/);
  await assert.rejects(getDetections(), /unexpected response/);
  globalThis.fetch = async () => reply({ ...detection, anomaly_score: "0.2" });
  await assert.rejects(getDetection("id"), /unexpected response/);
});

test("validates the actual health, categories, history, and detail response shapes", async () => {
  mockStorage();
  globalThis.fetch = async url => {
    const path = String(url);
    if (path.endsWith("/api/health")) return reply(health);
    if (path.endsWith("/api/categories")) return reply(categories);
    if (path.includes("/api/detections?")) return reply({ items: [summary], total: 1, page: 1, page_size: 10 });
    return reply(detection);
  };
  assert.deepEqual(await getHealth(), health);
  assert.deepEqual(await getCategories(), categories);
  assert.equal((await getDetections()).items[0].prediction_id, "id");
  assert.equal((await getDetection("id")).category, "wood");
});

test("accepts empty and dynamic category inventories but rejects duplicate or malformed entries", async () => {
  mockStorage();
  for (const categoriesValue of [[], ["widget", "gear", "widget-2"], Array.from({ length: 16 }, (_, i) => `custom-${i}`)]) {
    globalThis.fetch = async () => reply({ categories: categoriesValue });
    assert.deepEqual((await getCategories()).categories, categoriesValue);
  }
  for (const categoriesValue of [["same", "same"], [""], ["ok", null], "not-list"]) {
    globalThis.fetch = async () => reply({ categories: categoriesValue });
    await assert.rejects(getCategories(), /unexpected response/);
  }
});

test("encodes exact category, dataset, and model history filters", async () => {
  mockStorage();
  let requested = "";
  globalThis.fetch = async url => {
    requested = String(url);
    return reply({ items: [], total: 0, page: 1, page_size: 10 });
  };
  await getDetections({ category: "odd & <category>", datasetId: "dataset / one", modelId: "model?rev=2" });
  const query = new URL(requested).searchParams;
  assert.equal(query.get("category"), "odd & <category>");
  assert.equal(query.get("dataset_id"), "dataset / one");
  assert.equal(query.get("model_id"), "model?rev=2");
});

test("accepts nullable confidence and additive provenance while validating malformed metadata", async () => {
  mockStorage();
  const response = {
    ...detection, classification_confidence: null, assigned_category: "custom_part", predicted_category: null,
    category_source: "trusted_context", classifier_mode: "single_category", dataset_id: "dataset-1",
    dataset_fingerprint: "a".repeat(64), dataset_fingerprint_scope: "train_images",
    model_id: "bundle-1", decision_manifest_sha256: "b".repeat(64), localization_pair_compatible: true,
  };
  globalThis.fetch = async () => reply(response);
  assert.equal((await getDetection("id")).classification_confidence, null);
  globalThis.fetch = async () => reply({ ...response, localization_pair_compatible: "yes" });
  await assert.rejects(getDetection("id"), /unexpected response/);
});

test("preserves HTTP failure details and validates successful detection and deletion bodies", async () => {
  mockStorage();
  globalThis.fetch = async () => reply({ detail: "bad request" }, { status: 400 });
  await assert.rejects(getCategories(), error => error.status === 400 && error.message === "bad request");
  let detectBodyHasCategory = true;
  globalThis.fetch = async (url, options = {}) => {
    if (String(url).endsWith("/api/detect")) {
      detectBodyHasCategory = options.body.has("category");
      return reply({ ...detection, status: "completed", classification_confidence: 0.96, decision: "GOOD", threshold: 0.4 });
    }
    return reply({ message: "deleted", prediction_id: "id" });
  };
  const file = new File(["image"], "sample.png", { type: "image/png" });
  const result = await analyzeImage(file);
  assert.equal(result.prediction_id, "id");
  assert.equal(result.decision, "GOOD");
  assert.equal(detectBodyHasCategory, false);
  assert.deepEqual(await deleteDetection("id"), { message: "deleted", prediction_id: "id" });
});

test("accepts structured degraded health and explicit unknown-category results", async () => {
  mockStorage();
  const degraded = { ...health, status: "degraded", ai: { status: "not_ready", ready: false, message: "artifacts missing", categories: [] } };
  globalThis.fetch = async url => String(url).endsWith("/api/health") ? reply(degraded, { status: 503 }) : reply({ status: "unknown_product_category", predicted_category: "wood", classification_confidence: 0.31, reason: "below configured confidence", processing_time_ms: 9 });
  assert.deepEqual(await getHealth(), degraded);
  const result = await analyzeImage(new File(["image"], "unknown.png", { type: "image/png" }));
  assert.equal(result.status, "unknown_product_category");
  assert.equal(result.prediction_id, undefined);
});

test("accepts null localization URLs and validates additive PatchCore metadata", async () => {
  mockStorage();
  const response = {
    ...detection,
    result: { input_url: links.input_url, heatmap_url: null, overlay_url: null },
    decision_method: "exact_knn",
    localization: { method: "raw_patchcore", status: "not_run", pixel_threshold: null, image_size: 320, duration_ms: null, artifact_bundle_id: null },
  };
  globalThis.fetch = async () => reply(response);
  const accepted = await analyzeImage(new File(["image"], "good.png", { type: "image/png" }));
  assert.equal(accepted.localization.status, "not_run");
  assert.equal(accepted.result.heatmap_url, null);
  globalThis.fetch = async () => reply({ ...response, localization: { method: "raw_patchcore", status: "success", pixel_threshold: "0.2" } });
  await assert.rejects(analyzeImage(new File(["image"], "bad.png", { type: "image/png" })), /unexpected response/);
});
