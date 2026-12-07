import test from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { absoluteUrl, analyzeImage, apiUrl, deleteDetection, fetchApi, getApiBase, getCategories, getDetection, getDetections, getHealth, isApiBaseAutomatic, resolveResourceUrl, saveApiBase } from "../src/api.js";
const nativeFetch = globalThis.fetch;

const health = { status: "ok", service: "test", database: "connected", ai: { status: "ready", ready: true, message: "ready", categories: ["wood"] } };
const categories = { categories: ["wood"] };
const resourceId = "a".repeat(32);
const links = { input_url: `/api/detections/${resourceId}/input`, heatmap_url: `/api/detections/${resourceId}/heatmap`, overlay_url: `/api/detections/${resourceId}/overlay` };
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
  assert.equal(absoluteUrl(links.input_url), `https://example.test/service${links.input_url}`);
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

test("administrator deletion sends the credential only in the same-origin Authorization header", async () => {
  setApiEnvironment({ origin: "http://localhost:5173" });
  const calls = [];
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options });
    return reply({ message: "deleted", prediction_id: "abc" });
  };
  await deleteDetection("abc", "synthetic-admin-token");
  assert.equal(new URL(calls[0].url).pathname, "/api/detections/abc");
  assert.equal(calls[0].options.headers.Authorization, "Bearer synthetic-admin-token");
  assert.equal(calls[0].url.includes("synthetic-admin-token"), false);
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

function setApiEnvironment({ origin, mode = "auto", stored = null, storageThrows = false } = {}) {
  let reads = 0, writes = 0;
  if (origin) globalThis.location = new URL(origin);
  else delete globalThis.location;
  globalThis.document = { querySelector(selector) { return selector === 'meta[name="inspectra-api-mode"]' ? { content: mode } : null; } };
  globalThis.localStorage = {
    getItem(key) { reads++; if (storageThrows) throw new Error("storage blocked"); return key === "industrialVisionApiBaseUrl" ? stored : null; },
    setItem(key, value) { writes++; if (storageThrows) throw new Error("storage blocked"); if (key === "industrialVisionApiBaseUrl") stored = value; },
  };
  return { get reads() { return reads; }, get writes() { return writes; }, get stored() { return stored; } };
}

test("local default and configured separate-port development remain supported", async () => {
  const fresh = setApiEnvironment({ origin: "http://localhost:5173" });
  assert.equal(getApiBase(), "http://localhost:8000");
  assert.equal(isApiBaseAutomatic(), false);
  let requested = "";
  globalThis.fetch = async url => { requested = String(url); return reply(categories); };
  await getCategories();
  assert.equal(requested, "http://localhost:8000/api/categories");
  assert.equal(fresh.writes, 0);

  setApiEnvironment({ origin: "http://localhost:5173", stored: "http://127.0.0.1:8001/service/" });
  assert.equal(getApiBase(), "http://127.0.0.1:8001/service");
  await getCategories();
  assert.equal(requested, "http://127.0.0.1:8001/service/api/categories");
});

test("explicit same-origin deployment mode supports a local reverse proxy", async () => {
  setApiEnvironment({ origin: "http://inspectra.local:8080", mode: "same-origin", stored: "http://localhost:8000" });
  assert.equal(getApiBase(), "http://inspectra.local:8080");
  assert.equal(isApiBaseAutomatic(), true);
  let requested = "";
  globalThis.fetch = async url => { requested = String(url); return reply(categories); };
  await getCategories();
  assert.equal(requested, "http://inspectra.local:8080/api/categories");
});

test("non-loopback HTTPS automatically uses same-origin regardless of stale browser storage", async t => {
  const stale = [null, "http://localhost:8000", "https://old-api.example.test", "not a URL", "http://old-api.example.test"];
  for (const stored of stale) await t.test(`stored value ${stored ?? "empty"} is ignored`, async () => {
    const storage = setApiEnvironment({ origin: "https://lamkhang.site", stored });
    assert.equal(getApiBase(), "https://lamkhang.site");
    assert.equal(isApiBaseAutomatic(), true);
    assert.equal(storage.reads, 0, "production resolution must not read old localStorage configuration");
    let requested = "";
    globalThis.fetch = async url => { requested = String(url); return reply(health); };
    await getHealth();
    assert.equal(requested, "https://lamkhang.site/api/health");
  });
});

test("same-origin API routing preserves endpoint paths, queries, and a local service prefix", () => {
  setApiEnvironment({ origin: "https://lamkhang.site" });
  const routes = [
    "/api/health", "/api/categories", "/api/detect", "/api/detections?page=2&page_size=10",
    "/api/detections/a%2Fb", "/api/detections/a%2Fb/input", "/api/v3/management/status",
    "/api/v3/datasets/import", "/api/v3/datasets", "/api/v3/datasets/id/validate?profile=train_only_anomaly",
    "/api/v3/training/jobs", "/api/v3/training/jobs/id/progress", "/api/v3/training/jobs/id/logs",
    "/api/v3/training/jobs/id/cancel", "/api/v3/training/jobs/id/retry", "/api/v3/training/jobs/id/reconcile",
    "/api/v3/models/versions?limit=100&offset=0", "/api/v3/models/versions/model/version",
    "/api/v3/models/active", "/api/v3/evaluations", "/api/v3/evaluations/eval?model_id=model&version_id=version",
    "/api/v3/models/activate", "/api/v3/models/rollback",
  ];
  for (const route of routes) {
    const url = new URL(apiUrl(route));
    assert.equal(url.origin, "https://lamkhang.site");
    assert.doesNotMatch(url.pathname, /\/api\/api\//);
    assert.match(url.pathname, /^\/api\//);
  }
  for (const invalid of ["//attacker.test/api/health", "/api//health", "/api/api/health", "/health"]) {
    assert.throws(() => apiUrl(invalid), error => error.kind === "configuration");
  }
  setApiEnvironment({ origin: "http://localhost:5173", stored: "http://localhost:8000/proxy///" });
  assert.equal(apiUrl("/api/categories/"), "http://localhost:8000/proxy/api/categories/");
  assert.equal(apiUrl("/api/detections?page=2&category=gear%20%26%20pin"), "http://localhost:8000/proxy/api/detections?page=2&category=gear%20%26%20pin");
});

test("invalid stored bases fall back locally; unsafe schemes, credentials, queries, and fragments are rejected", () => {
  for (const stored of ["javascript:alert(1)", "https://user:pass@example.test", "https://example.test/?x=1", "https://example.test/#fragment", "bad value"]) {
    setApiEnvironment({ origin: "http://localhost:5173", stored });
    assert.equal(getApiBase(), "http://localhost:8000");
  }
  setApiEnvironment({ origin: "http://localhost:5173" });
  for (const value of ["javascript:alert(1)", "https://user:pass@example.test", "https://example.test/?q=1", "https://example.test/#x"]) {
    assert.throws(() => saveApiBase(value), error => error.kind === "configuration");
  }
});

test("browser storage failures keep local startup available and do not persist configuration", () => {
  const storage = setApiEnvironment({ origin: "http://localhost:5173", storageThrows: true });
  assert.equal(getApiBase(), "http://localhost:8000");
  assert.equal(storage.writes, 0);
  assert.throws(() => saveApiBase("http://localhost:8001"), /storage blocked/);
});

test("HTTPS loopback pages do not fall back to an HTTP API address", () => {
  setApiEnvironment({ origin: "https://localhost:5173", stored: "http://localhost:8000" });
  assert.throws(() => getApiBase(), /HTTPS page requires an HTTPS API address/);
  setApiEnvironment({ origin: "https://localhost:5173", stored: "https://localhost:8000" });
  assert.equal(getApiBase(), "https://localhost:8000");
});

test("administrator credentials cannot be sent to a configured non-loopback cross-origin API", async () => {
  setApiEnvironment({ origin: "http://localhost:5173", stored: "https://attacker.example.test" });
  let called = false;
  globalThis.fetch = async () => { called = true; return reply({}); };
  await assert.rejects(fetchApi("/api/v3/management/status", { headers: { Authorization: "Bearer test-only" } }), /only be sent to this origin or a loopback/);
  assert.equal(called, false);
});

test("API fetches constrain redirects and credentials while allowing local loopback port separation", async () => {
  setApiEnvironment({ origin: "http://localhost:5173", stored: "http://127.0.0.1:8000" });
  let observed;
  globalThis.fetch = async (url, options) => { observed = { url: String(url), options }; return reply({ ok: true }); };
  await fetchApi("/api/v3/management/status", { headers: { Authorization: "Bearer test-only" }, credentials: "include", redirect: "follow" });
  assert.equal(observed.url, "http://127.0.0.1:8000/api/v3/management/status");
  assert.equal(observed.options.credentials, "same-origin");
  assert.equal(observed.options.redirect, "error");
});

test("same-origin requests reach the expected endpoint on an isolated local reverse proxy", async () => {
  const server = createServer((req, res) => {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ route: req.url, method: req.method }));
  });
  await new Promise((resolve, reject) => { server.once("error", reject); server.listen(0, "127.0.0.1", resolve); });
  try {
    const address = server.address();
    setApiEnvironment({ origin: `http://127.0.0.1:${address.port}`, mode: "same-origin" });
    globalThis.fetch = nativeFetch;
    const response = await fetchApi("/api/health");
    const body = await response.json();
    assert.equal(response.status, 200);
    assert.deepEqual(body, { route: "/api/health", method: "GET" });
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
});

test("canonical image resources retrieve actual bytes through an isolated same-origin route", async () => {
  const imageBytes = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3, 4]);
  const expectedPath = `/api/detections/${resourceId}/input`;
  const server = createServer((req, res) => {
    if (req.url !== expectedPath) { res.writeHead(404, { "content-type": "text/plain" }); res.end("missing"); return; }
    res.writeHead(200, { "content-type": "image/png", "cache-control": "private, no-store" });
    res.end(imageBytes);
  });
  await new Promise((resolve, reject) => { server.once("error", reject); server.listen(0, "127.0.0.1", resolve); });
  try {
    const address = server.address();
    setApiEnvironment({ origin: `http://127.0.0.1:${address.port}`, mode: "same-origin" });
    globalThis.fetch = nativeFetch;
    const resourceUrl = resolveResourceUrl(expectedPath);
    const response = await fetch(resourceUrl);
    assert.equal(resourceUrl, `http://127.0.0.1:${address.port}${expectedPath}`);
    assert.equal(response.status, 200);
    assert.equal(response.headers.get("content-type"), "image/png");
    assert.equal(response.headers.get("cache-control"), "private, no-store");
    assert.deepEqual(Buffer.from(await response.arrayBuffer()), imageBytes);
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
});

test("HTTPS pages do not render mixed-content artifact URLs", () => {
  setApiEnvironment({ origin: "https://staging.inspectra.example" });
  assert.equal(absoluteUrl(links.input_url), `https://staging.inspectra.example${links.input_url}`);
  assert.equal(absoluteUrl("http://backend.internal/image"), "");
  assert.equal(absoluteUrl("https://user:pass@backend.internal/image"), "");
});

test("resource resolver accepts only owned image routes and safely rebases legacy localhost URLs", () => {
  setApiEnvironment({ origin: "https://staging.inspectra.example", stored: "http://localhost:8000" });
  const route = links.input_url;
  assert.equal(resolveResourceUrl(`http://localhost:8000${route}`), `https://staging.inspectra.example${route}`);
  assert.equal(resolveResourceUrl(route.slice(1)), `https://staging.inspectra.example${route}`);
  for (const unsafe of [
    "https://attacker.example/api/detections/" + resourceId + "/input",
    "http://staging.inspectra.example/api/detections/" + resourceId + "/input",
    "//attacker.example/api/detections/" + resourceId + "/input",
    "javascript:alert(1)", "data:image/png;base64,AAAA", "https://user:pass@staging.inspectra.example" + route,
    "/api/detections/%2e%2e/input", "../api/detections/" + resourceId + "/input",
    "/api/detections/" + resourceId + "/../input",
    "https://staging.inspectra.example/api/detections/" + resourceId + "/../input",
    "/api/detections/short/input", "/api/detections/" + resourceId + "/model",
    route + "?download=1", "C:\\private\\input.png", "/api/api/detections/" + resourceId + "/input",
  ]) assert.equal(resolveResourceUrl(unsafe), "", unsafe);
});

test("legacy absolute resource URLs on the configured origin normalize to the deployment base path", () => {
  setApiEnvironment({ origin: "http://localhost:5173", stored: "http://127.0.0.1:8000/service/" });
  assert.equal(resolveResourceUrl(`http://127.0.0.1:8000${links.input_url}`), `http://127.0.0.1:8000/service${links.input_url}`);
});

test("automatic production settings cannot be overridden or written to localStorage", () => {
  const storage = setApiEnvironment({ origin: "https://lamkhang.site", stored: "http://localhost:8000" });
  assert.equal(saveApiBase("https://lamkhang.site/"), "https://lamkhang.site");
  assert.throws(() => saveApiBase("https://other.example.test"), /managed automatically/);
  assert.equal(storage.writes, 0);
});

test("resolution is recalculated after reload and keeps valid loopback preferences", () => {
  const storage = setApiEnvironment({ origin: "http://localhost:5173", stored: "http://127.0.0.1:8002" });
  assert.equal(getApiBase(), "http://127.0.0.1:8002");
  globalThis.location = new URL("https://lamkhang.site");
  assert.equal(getApiBase(), "https://lamkhang.site");
  globalThis.location = new URL("http://localhost:5173");
  assert.equal(getApiBase(), "http://127.0.0.1:8002");
  assert.equal(storage.stored, "http://127.0.0.1:8002");
});
