/** @typedef {{ input_url: string, heatmap_url: string|null, overlay_url: string|null }} DetectionLinks */
/** @typedef {{ method: 'raw_patchcore', status: 'not_run'|'success'|'unavailable'|'failed', pixel_threshold: number|null, image_size: number|null, duration_ms: number|null, artifact_bundle_id: string|null, failure_code?: string }} LocalizationMetadata */
/** @typedef {{ status: 'completed', prediction_id: string, category: string, classification_confidence: number|null, decision: 'GOOD'|'DEFECT', decision_method?: string|null, threshold: number|null, anomaly_score: number, processing_time_ms: number, result: DetectionLinks, assigned_category?: string|null, predicted_category?: string|null, classifier_mode?: string|null, category_source?: string|null, dataset_id?: string|null, dataset_fingerprint?: string|null, dataset_fingerprint_scope?: string|null, model_id?: string|null, decision_manifest_sha256?: string|null, localization_manifest_sha256?: string|null, localization_pair_compatible?: boolean|null, localization?: LocalizationMetadata|null }} DetectionResponse */
/** @typedef {{ status: 'unknown_product_category', prediction_id: null, predicted_category: string|null, assigned_category?: string|null, classification_confidence: number|null, classifier_mode?: string|null, category_source?: string|null, reason: string, processing_time_ms: number }} UnknownDetectionResponse */
/** @typedef {{ prediction_id: string, category: string, anomaly_score: number, processing_time_ms: number, classification_confidence?: number|null, decision?: string|null, threshold?: number|null, created_at: string, result: DetectionLinks, model_id?: string|null, dataset_id?: string|null, classifier_mode?: string|null }} DetectionSummary */
/** @typedef {{ items: DetectionSummary[], total: number, page: number, page_size: number }} DetectionListResponse */
/** @typedef {{ status: string, service: string, database: string, upload_max_bytes?: number, ai: { status: string, ready: boolean, message: string, categories: string[] } }} HealthResponse */

const DEFAULT_API_BASE = "http://localhost:8000";
const API_SETTING_KEY = "industrialVisionApiBaseUrl";
const API_MODE_META = 'meta[name="inspectra-api-mode"]';

function invalidApiBase(message = "Enter a complete API base URL using HTTP or HTTPS, without credentials, a query, or a fragment.") {
  const error = new Error(message);
  error.kind = "configuration";
  return error;
}

function isLoopback(hostname) {
  const host = String(hostname || "").toLowerCase().replace(/^\[|\]$/g, "");
  const ipv4 = host.split(".").map(Number);
  return host === "localhost" || host.endsWith(".localhost") || host === "::1"
    || (ipv4.length === 4 && ipv4[0] === 127 && ipv4.every(part => Number.isInteger(part) && part >= 0 && part <= 255));
}

function pageLocation() {
  try {
    const parsed = new URL(globalThis.location?.origin);
    if (!["http:", "https:"].includes(parsed.protocol) || parsed.origin === "null") return null;
    return parsed;
  } catch { return null; }
}

function deploymentMode() {
  try {
    const configured = globalThis.document?.querySelector?.(API_MODE_META)?.content?.trim().toLowerCase();
    return configured || "auto";
  } catch { return "auto"; }
}

function storedApiBase() {
  try {
    const value = globalThis.localStorage?.getItem(API_SETTING_KEY);
    return value ? validateApiBase(value) : DEFAULT_API_BASE;
  } catch { return DEFAULT_API_BASE; }
}

function apiConfiguration() {
  const mode = deploymentMode();
  const page = pageLocation();
  if (mode !== "auto" && mode !== "same-origin") throw invalidApiBase("The deployment API mode is invalid.");
  if (mode === "same-origin") {
    if (!page) throw invalidApiBase("Same-origin API mode requires an HTTP or HTTPS page.");
    return { base: page.origin, automatic: true };
  }
  if (page && page.protocol === "https:" && !isLoopback(page.hostname)) {
    return { base: page.origin, automatic: true };
  }
  if (page && !isLoopback(page.hostname)) {
    throw invalidApiBase("This page must use HTTPS for API access. Use localhost for local development.");
  }
  const base = storedApiBase();
  if (page?.protocol === "https:" && new URL(base).protocol !== "https:") {
    throw invalidApiBase("An HTTPS page requires an HTTPS API address or same-origin deployment mode.");
  }
  return { base, automatic: false };
}

export function getApiBase() {
  return apiConfiguration().base;
}

export function isApiBaseAutomatic() {
  return apiConfiguration().automatic;
}

function validateApiBase(value) {
  const clean = String(value ?? "").trim().replace(/\/+$/, "");
  let parsed;
  try { parsed = new URL(clean); }
  catch { throw invalidApiBase(); }
  const authority = /^https?:\/\/([^/?#]+)/i.exec(clean)?.[1];
  if (!authority || !/^https?:\/\//i.test(clean) || !["http:", "https:"].includes(parsed.protocol) || !parsed.hostname || parsed.username || parsed.password || clean.includes("?") || clean.includes("#")) {
    throw invalidApiBase();
  }
  return clean;
}

export function saveApiBase(value) {
  const clean = validateApiBase(value);
  const config = apiConfiguration();
  if (config.automatic) {
    if (clean !== config.base) throw invalidApiBase("The API address is managed automatically for this deployment.");
    return config.base;
  }
  globalThis.localStorage.setItem(API_SETTING_KEY, clean);
  return clean;
}

function normalizedApiUrl(path) {
  const value = String(path ?? "");
  const endpointPath = value.split(/[?#]/, 1)[0];
  if (!/^\/api(?:\/|$)/.test(value) || value.startsWith("//") || endpointPath.includes("//") || endpointPath.startsWith("/api/api/") || value.includes("\\") || /[\u0000-\u001f]/.test(value)) {
    throw invalidApiBase("The API endpoint path is invalid.");
  }
  const base = validateApiBase(getApiBase());
  const url = new URL(value.replace(/^\/+/, ""), `${base}/`);
  if (url.origin !== new URL(base).origin) throw invalidApiBase("The API endpoint must remain on the configured API origin.");
  return url;
}

export function apiUrl(path) {
  return normalizedApiUrl(path).toString();
}

export async function fetchApi(path, options = {}) {
  const target = normalizedApiUrl(path);
  const page = pageLocation();
  const headers = new Headers(options.headers || {});
  if (headers.has("authorization")) {
    if (!page) throw invalidApiBase("Administrator credentials cannot be sent when the page origin is unavailable.");
    if (target.origin !== page.origin) {
      const sameLoopback = target.protocol === page.protocol && isLoopback(target.hostname) && isLoopback(page.hostname);
      if (!sameLoopback) throw invalidApiBase("Administrator credentials may only be sent to this origin or a loopback development API.");
    }
  }
  return fetch(target.toString(), { ...options, credentials: "same-origin", redirect: "error" });
}

const DETECTION_RESOURCE_PATH = /^\/api\/detections\/([0-9a-f]{32})\/(input|heatmap|overlay)$/;

/** Resolve only canonical application-owned detection resources. */
export function resolveResourceUrl(path) {
  if (!path) return "";
  try {
    const base = validateApiBase(getApiBase());
    const value = String(path).trim();
    if (!value || value.startsWith("//") || value.includes("\\") || /[\u0000-\u001f]/.test(value)) return "";
    const baseUrl = new URL(base);
    const isAbsolute = /^[a-z][a-z\d+.-]*:/i.test(value);
    const rawPath = isAbsolute ? value.match(/^https?:\/\/[^/?#]*(\/[^?#]*)?/i)?.[1] || "/" : value;
    if (/(?:^|\/)\.{1,2}(?:\/|$)/.test(rawPath) || /%(?:2e|2f|5c)/i.test(rawPath)) return "";
    let pathname;
    if (isAbsolute) {
      const candidate = new URL(value);
      if (!["http:", "https:"].includes(candidate.protocol) || candidate.username || candidate.password || candidate.search || candidate.hash) return "";
      const isLegacyLoopback = isLoopback(candidate.hostname);
      if (candidate.origin !== baseUrl.origin && !isLegacyLoopback) return "";
      pathname = candidate.pathname;
      const prefix = baseUrl.pathname.replace(/\/+$/, "");
      if (prefix && pathname.startsWith(`${prefix}/`)) pathname = pathname.slice(prefix.length);
    } else {
      if (value.includes("?") || value.includes("#")) return "";
      const candidate = new URL(value.replace(/^\/+/, ""), `${base}/`);
      pathname = candidate.pathname;
      const prefix = baseUrl.pathname.replace(/\/+$/, "");
      if (prefix && pathname.startsWith(`${prefix}/`)) pathname = pathname.slice(prefix.length);
    }
    if (!DETECTION_RESOURCE_PATH.test(pathname)) return "";
    const route = pathname.replace(/^\/+/, "");
    return new URL(route, `${base}/`).toString();
  }
  catch { return ""; }
}

// Kept as the existing frontend helper name; resource URLs now have a narrow contract.
export const absoluteUrl = resolveResourceUrl;

async function request(path, options = {}) {
  let response;
  try {
    response = await fetchApi(path, options);
  } catch (error) {
    if (error.kind === "configuration") throw error;
    throw new Error("Could not connect to the API. Check the address and whether the backend is running.");
  }
  const contentType = response.headers.get("content-type") || "";
  let body = null;
  if (contentType.includes("application/json")) {
    try { body = await response.json(); } catch { body = null; }
  }
  if (!response.ok) {
    const detail = body?.detail;
    const message = response.status >= 500
      ? `The API returned a server error (HTTP ${response.status}).`
      : typeof detail === "string" ? detail : `Request failed with HTTP ${response.status}.`;
    const error = new Error(message);
    error.status = response.status;
    error.body = body;
    throw error;
  }
  if (!contentType.includes("application/json") || !body || typeof body !== "object" || Array.isArray(body)) {
    throw unexpectedResponse();
  }
  return body;
}

function unexpectedResponse() {
  return new Error("The API returned an unexpected response. Check that the configured address points to the expected backend.");
}
function requireString(value) { if (typeof value !== "string" || !value) throw unexpectedResponse(); }
function requireNumber(value) { if (typeof value !== "number" || !Number.isFinite(value)) throw unexpectedResponse(); }
function requireInteger(value) { if (!Number.isInteger(value)) throw unexpectedResponse(); }
function requireLinks(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw unexpectedResponse();
  requireString(value.input_url);
  for (const key of ["heatmap_url", "overlay_url"]) if (value[key] != null) requireString(value[key]);
}
function requireLocalization(value) {
  if (value == null) return;
  if (!value || typeof value !== "object" || Array.isArray(value) || value.method !== "raw_patchcore" || !["not_run", "success", "unavailable", "failed"].includes(value.status)) throw unexpectedResponse();
  for (const key of ["pixel_threshold", "duration_ms"]) if (value[key] != null) requireNumber(value[key]);
  if (value.image_size != null) requireInteger(value.image_size);
  for (const key of ["artifact_bundle_id", "failure_code"]) if (value[key] != null) requireString(value[key]);
}
function requireDetection(value, isSummary = false) {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw unexpectedResponse();
  if (!isSummary && value.status === "unknown_product_category") {
    requireString(value.status); requireString(value.reason); requireNumber(value.processing_time_ms);
    if (value.predicted_category != null) requireString(value.predicted_category);
    if (value.classification_confidence != null) requireNumber(value.classification_confidence);
    return value;
  }
  requireString(value.prediction_id); requireString(value.category); requireNumber(value.anomaly_score); requireNumber(value.processing_time_ms);
  if (value.classification_confidence != null) requireNumber(value.classification_confidence);
  if (value.threshold != null) requireNumber(value.threshold);
  if (value.decision_method != null) requireString(value.decision_method);
  if (value.decision != null && !["GOOD", "DEFECT"].includes(value.decision)) throw unexpectedResponse();
  for (const key of ["predicted_category", "assigned_category", "category_source", "classifier_mode", "dataset_id", "dataset_fingerprint", "dataset_fingerprint_scope", "model_id", "decision_manifest_sha256", "localization_manifest_sha256", "configured_localization_manifest_sha256"]) {
    if (value[key] != null) requireString(value[key]);
  }
  if (value.localization_pair_compatible != null && typeof value.localization_pair_compatible !== "boolean") throw unexpectedResponse();
  requireLocalization(value.localization);
  if (isSummary) requireString(value.created_at);
  requireLinks(value.result);
  return value;
}

/** @returns {Promise<HealthResponse>} */
export async function getHealth() {
  let data;
  try { data = await request("/api/health"); }
  catch (error) {
    if (error.status === 503 && error.body?.status === "degraded") data = error.body;
    else throw error;
  }
  requireString(data.status); requireString(data.service); requireString(data.database);
  if (data.upload_max_bytes != null && (!Number.isInteger(data.upload_max_bytes) || data.upload_max_bytes <= 0)) throw unexpectedResponse();
  if (!data.ai || typeof data.ai !== "object" || typeof data.ai.ready !== "boolean") throw unexpectedResponse();
  requireString(data.ai.status); requireString(data.ai.message);
  if (!Array.isArray(data.ai.categories) || data.ai.categories.some(category => typeof category !== "string")) throw unexpectedResponse();
  for (const key of ["classifier_mode", "model_id", "dataset_id", "runtime_profile"]) if (data.ai[key] != null) requireString(data.ai[key]);
  if (data.ai.category_count != null && (!Number.isInteger(data.ai.category_count) || data.ai.category_count < 0)) throw unexpectedResponse();
  for (const key of ["integrity_verified", "pair_compatible", "deployment_authorized"]) if (data.ai[key] != null && typeof data.ai[key] !== "boolean") throw unexpectedResponse();
  if (data.ai.active_model_version != null && (!data.ai.active_model_version || typeof data.ai.active_model_version.model_id !== "string" || typeof data.ai.active_model_version.version_id !== "string")) throw unexpectedResponse();
  if (data.ai.localization != null) {
    const localization = data.ai.localization;
    if (!localization || typeof localization !== "object" || !["legacy_exact_knn", "raw_patchcore"].includes(localization.method) || !["legacy", "disabled", "ready", "not_ready"].includes(localization.status) || typeof localization.ready !== "boolean") throw unexpectedResponse();
    if (localization.artifact_bundle_id != null) requireString(localization.artifact_bundle_id);
    if (localization.degradation_reason != null) requireString(localization.degradation_reason);
    for (const key of ["configured", "pair_compatible"]) if (localization[key] != null && typeof localization[key] !== "boolean") throw unexpectedResponse();
  }
  return data;
}
/** @returns {Promise<{categories: string[]}>} */
export async function getCategories() {
  const data = await request("/api/categories");
  if (!Array.isArray(data.categories) || data.categories.some(category => typeof category !== "string" || !category.trim()) || new Set(data.categories).size !== data.categories.length) throw unexpectedResponse();
  return data;
}

/** @returns {Promise<DetectionResponse|UnknownDetectionResponse>} */
export function analyzeImage(file) {
  const body = new FormData();
  body.append("file", file, file.name);
  return request("/api/detect", { method: "POST", body }).then(data => requireDetection(data));
}

/** @returns {Promise<DetectionListResponse>} */
export function getDetections({ page = 1, pageSize = 10, category = "", datasetId = "", modelId = "", minScore = "", maxScore = "", sortOrder = "desc" } = {}) {
  const params = new URLSearchParams({ page: String(page), page_size: String(pageSize), sort_order: sortOrder });
  if (category) params.set("category", category);
  if (datasetId) params.set("dataset_id", datasetId);
  if (modelId) params.set("model_id", modelId);
  if (minScore !== "") params.set("min_score", minScore);
  if (maxScore !== "") params.set("max_score", maxScore);
  return request(`/api/detections?${params}`).then(data => {
    if (!Array.isArray(data.items) || data.items.some(item => { try { requireDetection(item, true); return false; } catch { return true; } })) throw unexpectedResponse();
    requireInteger(data.total); requireInteger(data.page); requireInteger(data.page_size);
    return data;
  });
}

/** @returns {Promise<DetectionSummary>} */
export function getDetection(id) { return request(`/api/detections/${encodeURIComponent(id)}`).then(data => requireDetection(data, true)); }
export function deleteDetection(id, adminCredential = "") {
  const headers = adminCredential ? { Authorization: `Bearer ${adminCredential}` } : {};
  return request(`/api/detections/${encodeURIComponent(id)}`, { method: "DELETE", headers }).then(data => {
    requireString(data.message); requireString(data.prediction_id);
    return data;
  });
}
