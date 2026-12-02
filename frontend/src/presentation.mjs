const esc = value => String(value ?? "").replace(/[&<>"']/g, character => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[character]);
const titleCase = value => String(value || "").replaceAll("_", " ").replace(/\b\w/g, character => character.toUpperCase());

export function safeMetadata(value) {
  if (typeof value !== "string" || !value.trim()) return null;
  if (/^file:/i.test(value) || /(?:^|[\s"'(=])(?:[A-Z]:[\\/]|\\\\|\/)/i.test(value)) return null;
  return value;
}

export function confidenceLabel(record) {
  if (Number.isFinite(record?.classification_confidence)) return `${(record.classification_confidence * 100).toFixed(1)}%`;
  if (record?.classifier_mode === "single_category" || record?.assigned_category) return "Not applicable";
  return "Unavailable";
}

export function formatScore(value, digits = 4) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "Not available";
}

export function modeLabel(mode) {
  const labels = {
    single_category: "Single-category assignment",
    binary_logistic_regression: "Binary Logistic Regression",
    multiclass_logistic_regression: "Multiclass Logistic Regression",
    legacy_multiclass_logistic_regression: "Legacy multiclass Logistic Regression",
  };
  return labels[mode] || (mode ? `Unrecognized mode: ${mode}` : "Unavailable");
}

function provenanceValue(label, value, fingerprint = false) {
  const safe = safeMetadata(value);
  if (!safe) return "";
  const display = fingerprint && safe.length > 16 ? `${safe.slice(0, 12)}…` : safe;
  return `<div><span>${label}</span><b${display !== safe ? ` title="${esc(safe)}"` : ""}>${esc(display)}</b></div>`;
}

export function renderProvenance(record) {
  const hasProvenance = ["dataset_id", "dataset_fingerprint", "model_id", "classifier_mode", "category_source", "decision_manifest_sha256", "localization_manifest_sha256", "configured_localization_manifest_sha256"].some(key => record?.[key] != null);
  const assigned = safeMetadata(record?.assigned_category);
  const predicted = safeMetadata(record?.predicted_category);
  const category = safeMetadata(record?.category);
  const categoryLabel = assigned ? "Assigned category" : predicted ? "Classifier prediction" : category ? "Recorded category" : "Category";
  const categoryValue = assigned || predicted || category || "Unavailable";
  const confidence = confidenceLabel(record);
  const mode = record?.classifier_mode === "single_category" && !assigned ? "Single-category mode; assignment metadata unavailable" : modeLabel(record?.classifier_mode);
  const pair = typeof record?.localization_pair_compatible === "boolean" ? (record.localization_pair_compatible ? "Compatible" : "Not compatible") : "Unavailable";
  return `<section class="provenance-panel" aria-label="Model and dataset provenance"><div><span>${categoryLabel}</span><b>${esc(titleCase(categoryValue))}</b></div><div><span>Classifier confidence</span><b>${esc(confidence)}</b></div><div><span>Classifier mode</span><b>${esc(mode)}</b></div>${record?.category_source ? `<div><span>Category source</span><b>${esc(record.category_source === "trusted_context" ? "Trusted assignment" : record.category_source === "classifier" ? "Classifier" : record.category_source)}</b></div>` : ""}${provenanceValue("Dataset", record?.dataset_id)}${provenanceValue("Dataset fingerprint", record?.dataset_fingerprint, true)}${record?.dataset_fingerprint_scope ? provenanceValue("Fingerprint scope", record.dataset_fingerprint_scope) : ""}${provenanceValue("Model", record?.model_id)}${provenanceValue("Decision manifest", record?.decision_manifest_sha256, true)}${provenanceValue("Localization manifest", record?.localization_manifest_sha256, true)}${provenanceValue("Configured localization manifest", record?.configured_localization_manifest_sha256, true)}${record?.localization_pair_compatible != null ? `<div><span>Model pair</span><b>${esc(pair)}</b></div>` : ""}${!hasProvenance ? '<small class="provenance-unknown">Model and dataset provenance is unavailable for this record.</small>' : ""}</section>`;
}
