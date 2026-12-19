import { fetchApi, getApiBase, isApiBaseAutomatic, saveApiBase } from "./api.js";

let adminToken = "";
export function getAdminCredential() { return adminToken; }
export function clearAdminCredential() { adminToken = ""; }
const readTheme = () => { try { return localStorage.getItem("inspectraTheme") || "system"; } catch { return "system"; } };
const escapeManagementText = value => String(value ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export { escapeManagementText };

export function registryDetailPaths(items) {
  if (!Array.isArray(items)) throw new TypeError("Registry items must be an array.");
  return items.map(item => {
    if (!item || typeof item.model_id !== "string" || typeof item.version_id !== "string") throw new TypeError("Registry item is missing its model/version identity.");
    return `/models/versions/${encodeURIComponent(item.model_id)}/${encodeURIComponent(item.version_id)}`;
  });
}
export function evaluationReceiptPath(modelId, versionId, evaluationId) {
  if (typeof modelId !== "string" || !modelId.trim() || typeof versionId !== "string" || !versionId.trim()
      || typeof evaluationId !== "string" || !/^[0-9a-f]{32}$/.test(evaluationId)) return null;
  const query = new URLSearchParams({ model_id: modelId, version_id: versionId });
  return `/evaluations/${encodeURIComponent(evaluationId)}?${query}`;
}
export function rollbackRequest(activeStatus) {
  const active = activeStatus?.active;
  if (!active || typeof active.model_id !== "string" || !active.model_id.trim() || typeof active.version_id !== "string" || !active.version_id.trim()) throw new Error("No current active model identity is available; rollback was not requested.");
  return { model_id: active.model_id, version_id: active.version_id, expected_active_model_id: active.model_id, expected_active_version_id: active.version_id };
}
export function activationRequest(modelId, versionId, activeStatus) {
  if (typeof modelId !== "string" || !modelId.trim() || typeof versionId !== "string" || !versionId.trim()) throw new Error("A complete target model and version are required.");
  const active = activeStatus?.active || null;
  if (active && (typeof active.model_id !== "string" || typeof active.version_id !== "string")) throw new Error("Current active model identity is malformed; activation was not requested.");
  return {
    model_id: modelId,
    version_id: versionId,
    expected_active_model_id: active?.model_id ?? null,
    expected_active_version_id: active?.version_id ?? null,
  };
}
export class RollbackSubmissionGate {
  constructor() { this.pending = false; }
  async submit(action) { if (this.pending) return { submitted: false, pending: true }; this.pending = true; try { return { submitted: true, result: await action() }; } finally { this.pending = false; } }
}
export class TrainingSubmissionGate {
  constructor(keyFactory = () => crypto.randomUUID()) { this.keyFactory = keyFactory; this.pending = false; this.signature = null; this.idempotencyKey = null; }
  async submit(signature, send) {
    if (this.pending) return { submitted: false, pending: true };
    if (this.signature !== signature || !this.idempotencyKey) { this.signature = signature; this.idempotencyKey = this.keyFactory(); }
    this.pending = true;
    try { const result = await send(this.idempotencyKey); this.signature = null; this.idempotencyKey = null; return { submitted: true, pending: false, result }; }
    finally { this.pending = false; }
  }
}
export class ValidationSubmissionGate {
  constructor() { this.pending = new Set(); }
  async submit(importId, action) {
    if (this.pending.has(importId)) return { submitted: false, pending: true };
    this.pending.add(importId);
    try { return { submitted: true, result: await action() }; }
    finally { this.pending.delete(importId); }
  }
}
export function candidateFromJob(job) {
  if (job?.state !== "SUCCEEDED" || !Array.isArray(job.attempts) || !job.attempts.length) return null;
  const attempt = job.attempts.at(-1), receipt = attempt?.result, candidate = receipt?.candidate;
  const workerId = attempt?.worker_execution_id, candidateId = candidate?.candidate_execution_id;
  const workerRelativePath = candidate?.candidate_relative_path;
  if (attempt?.state !== "SUCCEEDED" || attempt?.candidate_integrity !== "verified"
      || !/^[0-9a-f]{32}$/.test(workerId || "") || !/^[0-9a-f]{32}$/.test(candidateId || "")
      || workerRelativePath !== `candidates/${candidateId}` || candidate?.deployment_authorized !== false) return null;
  const registryRelativePath = `candidates/${workerId}/${workerRelativePath}`;
  return { candidate_reference: registryRelativePath, job_id: job.job_id, attempt_id: attempt.attempt_id, manifest_sha256: candidate.manifest_sha256 || null };
}
export function formatMetric(value, digits = 3) { return Number.isFinite(value) ? value.toFixed(digits) : "Not available"; }
export function statusLabel(value) { return String(value || "UNKNOWN").replaceAll("_", " ").toLowerCase().replace(/\b\w/g, c => c.toUpperCase()); }

export function importCompletionMessage(result) {
  const count = result?.file_count ?? result?.manifest?.file_count;
  const countLabel = Number.isSafeInteger(count) && count >= 0 ? String(count) : "file count unavailable";
  const importId = typeof result?.import_id === "string" && result.import_id.trim()
    ? result.import_id : "import ID unavailable";
  return `Import completed · ${countLabel}${countLabel === "1" ? " file" : " files"} · ${importId}`;
}

export function validationFeedback(result, expectedImportId = result?.import_id) {
  const state = String(result?.state || result?.status || "").toUpperCase();
  const receiptComplete = result?.completed === true
    && typeof result?.validation_id === "string" && Boolean(result.validation_id)
    && typeof result?.import_id === "string" && result.import_id === expectedImportId;
  const details = [];
  const issues = Array.isArray(result?.errors) ? result.errors : [];
  for (const issue of issues) {
    const code = typeof issue?.code === "string" ? issue.code : "";
    const message = typeof issue?.message === "string" ? issue.message : "";
    const detail = [code, message].filter(Boolean).join(": ");
    if (detail) details.push(detail);
  }
  const error = result?.error;
  if (error && typeof error === "object") {
    const code = typeof error.code === "string" ? error.code : "";
    const message = typeof error.message === "string" ? error.message : "";
    const detail = [code, message].filter(Boolean).join(": ");
    if (detail) details.push(detail);
  }
  if (state === "VALIDATED" && receiptComplete) {
    const trainingEligible = result.training_eligible === true;
    return {
      state, trainingEligible,
      message: `Validation VALIDATED · ${trainingEligible ? "training eligible" : "training not eligible"}${details.length ? ` · ${details.join("; ")}` : ""}`,
    };
  }
  if (state === "INVALID" || state === "FAILED" || state === "STALE") {
    const reason = details.length ? ` · ${details.join("; ")}` : " · no completed validation receipt was published";
    return { state, trainingEligible: false, message: `Validation ${state}${reason}` };
  }
  if (state === "VALIDATING") return { state, trainingEligible: false, message: "Validation is still in progress. Training remains disabled." };
  return { state: state || "UNKNOWN", trainingEligible: false, message: "Validation status or completed receipt is unavailable. Training remains disabled." };
}

async function api(path, { method = "GET", body, form, signal } = {}, credential = adminToken) {
  if (!credential) { const error = new Error("Connect with an administrator credential in Settings to use management controls."); error.status = 401; throw error; }
  const headers = { Authorization: `Bearer ${credential}` };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let response;
  try { response = await fetchApi(`/api/v3${path}`, { method, headers, body: body === undefined ? form : JSON.stringify(body), signal }); }
  catch (error) { if (error.name === "AbortError") throw error; throw new Error("Could not reach the management API. Check the backend connection in Settings."); }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401 && credential === adminToken) {
      adminToken = "";
      const input = globalThis.document?.querySelector?.('#management-auth [name="token"]');
      if (input) input.value = "";
    }
    const detail = data.detail;
    const message = typeof detail === "string" ? detail : detail?.message;
    const error = new Error(message || `Management request failed (HTTP ${response.status}).`);
    error.status = response.status; error.code = detail?.code; throw error;
  }
  return data;
}
const esc = escapeManagementText;
const option = (value, label, selected = false) => `<option value="${esc(value)}" ${selected ? "selected" : ""}>${esc(label)}</option>`;
const stateBadge = value => `<span class="badge ${/VALIDATED|SUCCEEDED|completed|verified|ready|active/i.test(value || "") ? "badge-success" : /INVALID|FAILED|STALE|error|rejected|unavailable/i.test(value || "") ? "badge-danger" : /VALIDATING|RUNNING|STARTING|queued|pending/i.test(value || "") ? "badge-info" : "badge-neutral"}">${esc(statusLabel(value))}</span>`;
const notice = (id, text = "") => `<div class="management-message" id="${id}" role="status" aria-live="polite">${esc(text)}</div>`;
const header = (title, description, action = "") => `<header class="page-intro management-page-heading"><div><h1>${esc(title)}</h1><p>${esc(description)}</p></div>${action}</header>`;
export function adminUiMode({ hostname = globalThis.location?.hostname || "", protocol = globalThis.location?.protocol || "", adminAccessMode, managementEnabled } = {}) {
  const host = hostname.toLowerCase().replace(/^\[|\]$/g, "");
  const ipv4 = host.split(".").map(Number);
  const ipv4Loopback = /^\d{1,3}(?:\.\d{1,3}){3}$/.test(host) && ipv4[0] === 127
    && ipv4.every(part => Number.isInteger(part) && part >= 0 && part <= 255);
  const loopback = host === "localhost" || host.endsWith(".localhost") || host === "::1" || ipv4Loopback;
  if (loopback) return "local";
  if (protocol === "https:" && adminAccessMode === "protected_https" && managementEnabled === true) return "protected_https";
  return "disabled";
}
const connectNudge = () => adminToken ? "" : `<div class="management-notice" role="note">Management actions require an explicit local administrator connection. <a class="text-link" href="#/settings">Open Settings</a>.</div>`;

export function managementMarkup(route = "training") {
  if (route === "settings" || route === "status") return `${header("Settings", "Backend connection, administrator access and appearance.")}
    <section class="management-card"><h2>Backend connection</h2><form id="management-auth" class="management-form-grid"><label class="management-field">API base URL<input class="form-control" name="api" type="url" autocomplete="url" ${isApiBaseAutomatic() ? "readonly aria-readonly=\"true\"" : ""} required></label>${isApiBaseAutomatic() ? '<p class="management-help full-row">API address is automatically configured for this deployment.</p>' : ""}<p id="admin-access-message" class="management-help full-row" role="status" aria-live="polite">${adminUiMode() === "local" ? "Trusted-local administrator access." : "Checking the backend administrator mode…"}</p><div id="admin-access-controls" class="full-row" ${adminUiMode() === "local" ? "" : "hidden"}><label class="management-field">Administrator token<input class="form-control" name="token" type="password" autocomplete="new-password" minlength="32" required></label><div class="management-actions"><button class="button button-primary" type="submit">Connect securely</button><button class="button button-secondary" type="button" data-management="disconnect">Disconnect</button></div><p class="management-help">The token stays in page memory and is cleared when disconnected or the page is closed. It is never saved in browser storage.</p></div></form>${notice("management-status", adminToken ? "Connected; verifying management service…" : "Not connected.")}</section>
    <section class="management-card"><h2>Appearance</h2><label class="management-field">Theme<select class="form-control" id="theme-choice"><option value="system">Use system setting</option><option value="light">Light</option><option value="dark">Dark</option></select></label></section>
    <section class="management-card"><div class="management-card-heading"><div><h2>System status</h2><p>Reported by the current backend.</p></div><button class="button button-secondary" data-management="refresh-status">Refresh</button></div><div id="management-system-status" class="management-summary">Connect to load live status.</div></section>`;
  if (route === "datasets") return `${header("Datasets", "Import a dataset, review its inventory and validate eligibility.")}${connectNudge()}
    <section class="management-card"><h2>Import dataset</h2><form id="management-import" class="management-form-grid"><label class="management-field">Dataset profile<select name="profile" class="form-control"><option value="train_only_anomaly">Training only · normal samples</option><option value="labeled_evaluation">Labeled evaluation · masks required for defects</option></select></label><label class="management-field">Display name <span class="optional-label">Optional</span><input class="form-control" name="display_name" maxlength="128" placeholder="For example, Valve surface run"></label><label class="management-field file-field">Dataset ZIP<input name="archive" type="file" accept=".zip,application/zip" required></label><p class="management-help full-row">Browser import accepts one ZIP file. Trusted local folder import remains available through the configured local operator workflow.</p><div class="management-actions full-row"><button class="button button-primary" type="submit">Import dataset</button></div></form>${notice("management-import-result")}</section>
    <section class="management-section"><div class="management-card-heading"><div><h2>Imported datasets</h2><p>Choose a dataset to review its validation records.</p></div><button class="button button-secondary" data-management="datasets-refresh">Refresh</button></div><div id="management-datasets" class="management-list"><div class="management-empty">Connect to load managed datasets.</div></div></section>
    <section class="management-card" id="dataset-detail"><h2>Dataset details</h2><div class="management-empty">Select a dataset above.</div></section>`;
  if (route === "models") return `${header("Models", "Review registered model versions, evaluation evidence and runtime state.")}${connectNudge()}<div class="management-notice" role="note">A registered version is not automatically deployable. Each activation is checked by the backend against its exact model/version authorization, artifact integrity and evaluation policy.</div>
    <section class="management-card"><div class="management-card-heading"><div><h2>Active model</h2><p>Activation changes require exact-version authorization and confirmation.</p></div><button class="button button-secondary" data-management="models-refresh">Refresh</button></div><div id="management-active" class="management-summary">Connect to inspect the current runtime.</div><div class="management-actions model-rollback-actions"><button class="button button-secondary" data-management="rollback">Request rollback</button></div>${notice("management-activation-result")}</section>
    <section class="management-section"><h2 class="section-title">Registered versions</h2><div id="management-models" class="management-list"><div class="management-empty">Connect to load the model registry.</div></div></section>
    <section class="management-card"><h2>Evaluate a registered model</h2><form id="management-evaluation" class="management-form-grid"><label class="management-field">Registered version<select class="form-control" name="model_key" required><option value="">Select a version</option></select></label><label class="management-field">Labeled evaluation dataset<select class="form-control" name="import_id" required><option value="">Select an eligible dataset</option></select></label><div class="management-actions full-row"><button class="button button-primary" type="submit">Run evaluation</button></div></form>${notice("management-evaluation-result")}</section>`;
  return `${header("Training", "Select an eligible dataset, submit one training job and follow its verified result.")}${connectNudge()}
    <section class="management-card"><div class="management-card-heading"><div><h2>1 · Select a dataset</h2><p>Validation IDs are selected from the current backend record.</p></div><a class="text-link" href="#/datasets">Manage datasets</a></div><div class="management-form-grid training-dataset-row"><label class="management-field">Dataset<select id="training-dataset" class="form-control"><option value="">Select an imported dataset</option></select></label><button class="button button-secondary align-end" data-management="validate-training" type="button">Validate selected dataset</button></div><div id="training-eligibility" class="management-summary">A current successful validation is required before submission.</div></section>
    <section class="management-card"><div class="management-card-heading"><div><h2>2 · Review and submit</h2><p>Training uses the supported server-side configuration and safeguards.</p></div></div><div class="management-summary"><span class="badge badge-neutral">Frozen DINOv2</span><span class="badge badge-neutral">Exact-kNN decision</span><span class="badge badge-neutral">Raw PatchCore localization</span><p>Configuration is managed by the validated local training service. No job starts until you submit.</p></div><button id="training-submit" class="button button-primary training-submit-action" data-management="submit-training" type="button" disabled>Submit training job</button>${notice("management-submit-result")}</section>
    <section class="management-section"><div class="management-card-heading"><div><h2>3 · Training jobs</h2><p>Select a row to inspect its own status, attempts and progress.</p></div><button class="button button-secondary" data-management="jobs-refresh">Refresh jobs</button></div><div id="management-jobs" class="management-list"><div class="management-empty">Connect to load jobs.</div></div><div id="management-job-detail" class="management-card job-detail"><h3>Selected job</h3><div class="management-empty">Choose a job above. Historical failures stay separate from the selected item.</div></div></section>`;
}

const txt = (element, text) => { if (element) element.textContent = text; };
const write = (container, selector, html) => { const el = container.querySelector(selector); if (el) el.innerHTML = html; };
const formValues = form => Object.fromEntries(new FormData(form));
const shortId = value => typeof value === "string" ? value.slice(0, 8) : "—";
const jobItems = result => Array.isArray(result?.items) ? result.items : [];
const dateLabel = value => { const date = new Date(value || ""); return Number.isNaN(date.valueOf()) ? "Date unavailable" : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date); };

export function mountTrainingManagement(container, route = "training") {
  let apiController = null, pollTimer = null, authorizationAttempt = 0, datasetSelectionGeneration = 0, selectedDataset = null, selectedValidation = null, selectedJob = null, currentModels = [], jobRecords = [], datasetDetails = new Map(), validationByImport = new Map();
  const submitGate = new TrainingSubmissionGate();
  const rollbackGate = new RollbackSubmissionGate();
  const validationGate = new ValidationSubmissionGate();
  container.innerHTML = managementMarkup(route);
  const request = (path, options = {}, credential = adminToken) => api(path, { ...options, signal: apiController?.signal }, credential);
  const alive = () => container.isConnected;
  function setAdminUiMode(mode) {
    const controls = container.querySelector("#admin-access-controls");
    const message = container.querySelector("#admin-access-message");
    if (!controls || !message) return;
    controls.hidden = mode === "disabled";
    if (mode === "local") message.textContent = "Trusted-local administrator access is available. A valid server-configured token is required.";
    else if (mode === "protected_https") message.textContent = "Protected HTTPS administrator access is enabled by backend deployment configuration. A valid server-configured token is required.";
    else message.textContent = "Remote administrator access is disabled. The backend must explicitly enable protected_https mode over HTTPS, with management enabled.";
  }
  function stopPolling() { if (pollTimer) clearInterval(pollTimer); pollTimer = null; }
  async function loadSettingsStatus() {
    const system = container.querySelector("#management-system-status"); if (system) system.textContent = "Checking backend…";
    try {
      const health = await fetchApi("/api/health").then(async res => ({ ok: res.ok, status: res.status, data: await res.json() }));
      window.dispatchEvent(new Event("inspectra:health-refresh"));
      if (!alive()) return;
      setAdminUiMode(adminUiMode({ adminAccessMode: health.data.admin_access_mode, managementEnabled: health.data.management_enabled }));
      if (system) system.innerHTML = `<div class="management-detail-grid"><div><span>API</span><b>${health.ok || health.status === 503 ? "Reachable" : "Unavailable"}</b></div><div><span>Database</span><b>${esc(health.data.database || "Not reported")}</b></div><div><span>Decision runtime</span><b>${health.data.ai?.ready ? "Ready" : "Unavailable"}</b></div><div><span>Active model</span><b>${esc(health.data.ai?.active_model_version ? `${health.data.ai.active_model_version.model_id} · ${health.data.ai.active_model_version.version_id}` : health.data.ai?.model_id || "Not reported")}</b></div><div><span>Active categories</span><b>${Number.isInteger(health.data.ai?.category_count) ? health.data.ai.category_count : (health.data.ai?.categories || []).length || "Not reported"}</b></div><div><span>Image upload limit</span><b>${Number.isInteger(health.data.upload_max_bytes) ? `${(health.data.upload_max_bytes / 1024 / 1024).toLocaleString(undefined, { maximumFractionDigits: 1 })} MiB` : "Not reported"}</b></div></div>`;
    } catch { txt(system, "Backend health could not be reached. Check the API address."); setAdminUiMode("disabled"); }
    if (!adminToken) return;
    const attempt = authorizationAttempt;
    try { const status = await request("/management/status"); if (attempt === authorizationAttempt && alive()) txt(container.querySelector("#management-status"), `Connected · namespace ${status.namespace || "available"}`); }
    catch (error) { if (attempt === authorizationAttempt) { txt(container.querySelector("#management-status"), error.message); adminToken = ""; } }
  }
  function renderDatasetList(items) {
    const list = container.querySelector("#management-datasets"); if (list) list.innerHTML = items.length ? items.map(item => `<article class="management-row-card"><div class="management-row-main"><b>${esc(item.display_name || `Dataset ${shortId(item.import_id)}`)}</b><span>${esc(item.profile || "Profile unavailable")} · ${Number(item.file_count || 0)} files</span><small class="mono">${esc(item.import_id)}</small></div><div class="management-row-side">${stateBadge(item.status || "imported")}<button class="button button-secondary button-small" data-management="dataset-select" data-id="${esc(item.import_id)}">Details</button></div></article>`).join("") : `<div class="management-empty">No imported datasets are available yet.</div>`; }
  async function loadDatasets() {
    if (!adminToken) return;
    const result = await request("/datasets");
    if (!alive()) return;
    const items = jobItems(result); renderDatasetList(items);
    for (const select of container.querySelectorAll("#training-dataset, #management-evaluation [name=import_id]")) {
      const prior = select.value; select.innerHTML = `<option value="">${select.id === "training-dataset" ? "Select an imported dataset" : "Select an eligible dataset"}</option>` + items.map(item => option(item.import_id, `${item.display_name || `Dataset ${shortId(item.import_id)}`} · ${item.profile || "profile unknown"}`)).join("");
      if (prior && items.some(item => item.import_id === prior)) select.value = prior;
    }
    await Promise.all(items.map(async item => { try { datasetDetails.set(item.import_id, await request(`/datasets/${encodeURIComponent(item.import_id)}`)); } catch { /* Keep list usable if a detail receipt is unavailable. */ } }));
    const evaluationSelect = container.querySelector("#management-evaluation [name=model_key]");
    if (evaluationSelect) {
      const previous = evaluationSelect.value;
      evaluationSelect.innerHTML = `<option value="">Select a registered version</option>` + currentModels.map(m => option(`${m.model_id}\n${m.version_id}`, `${m.model_id} · ${m.version_id}`)).join("");
      evaluationSelect.value = previous;
    }
  }
  async function selectDataset(id) {
    const generation = ++datasetSelectionGeneration;
    const dataset = await request(`/datasets/${encodeURIComponent(id)}`);
    if (generation !== datasetSelectionGeneration || !alive()) return;
    selectedDataset = dataset; selectedValidation = null; datasetDetails.set(id, selectedDataset);
    const detail = container.querySelector("#dataset-detail");
    const full = validationByImport.get(id);
    const categorySummary = full?.category_to_index ? `<h3>Category and split summary</h3><div class="management-list">${Object.entries(full.category_to_index).map(([category]) => { const counts = full.category_counts?.[category] || {}; return `<article class="management-row-card"><div class="management-row-main"><b>${esc(category)}</b><span>Normal training ${Number(counts.train_good || 0)} · GOOD test ${Number(counts.test_good || 0)} · DEFECT test ${Number(counts.test_defect || 0)} · masks ${Number(counts.masks || 0)}</span></div></article>`; }).join("")}</div>` : `<div class="management-empty">Run a full validation to view the current category and split summary.</div>`;
    const storedResult = validationByImport.get(id);
    const feedback = storedResult ? validationFeedback(storedResult, id).message : "";
    if (detail) detail.innerHTML = `<div class="management-card-heading"><div><h2>Dataset details</h2><p>${esc(selectedDataset.profile || "Profile not reported")} · ${Number(selectedDataset.file_count || 0)} files</p></div><button class="button button-secondary" data-management="validate-dataset" data-id="${esc(id)}">Validate now</button></div><dl class="management-detail-grid"><div><dt>Import</dt><dd class="mono">${esc(id)}</dd></div><div><dt>Import status</dt><dd>${esc(statusLabel(selectedDataset.status))}</dd></div><div><dt>Content fingerprint</dt><dd class="mono">${esc(selectedDataset.content_fingerprint || "Not available")}</dd></div><div><dt>Validation records</dt><dd>${(selectedDataset.validations || []).length}</dd></div></dl>${categorySummary}<div class="management-list">${(selectedDataset.validations || []).map(v => `<article class="management-row-card"><div class="management-row-main"><b>${esc(v.profile || "Validation")}</b><span>Training ${v.training_eligible ? "eligible" : "not eligible"} · Evaluation ${v.evaluation_eligible ? "eligible" : "not eligible"}</span><small class="mono">${esc(v.validation_id)}</small></div>${stateBadge(v.status)}</article>`).join("") || `<div class="management-empty">No validation receipt recorded. Run validation before training or evaluation.</div>`}</div>${notice("dataset-validation-result", feedback)}`;
  }
  const validationIsForCurrentSelection = id => route === "training"
    ? container.querySelector("#training-dataset")?.value === id
    : selectedDataset?.import_id === id;
  async function validate(id, profile) {
    if (validationGate.pending.has(id)) {
      return { state: "VALIDATING", training_eligible: false, completed: false };
    }
    const trainingSubmit = container.querySelector("#training-submit");
    if (trainingSubmit) trainingSubmit.disabled = true;
    write(container, "#training-eligibility", `<div class="loading-block">Validating selected dataset…</div>`);
    try {
      const operation = await validationGate.submit(id, () => request(`/datasets/${encodeURIComponent(id)}/validate?profile=${encodeURIComponent(profile || "train_only_anomaly")}`, { method: "POST" }));
      if (!operation.submitted) return { state: "VALIDATING", training_eligible: false, completed: false };
      const result = operation.result;
      validationByImport.set(id, result);
      const isCurrentSelection = validationIsForCurrentSelection(id)
        && result?.import_id === id;
      const feedback = validationFeedback(result, id);
      if (isCurrentSelection) selectedValidation = result;
      const trainingEligible = isCurrentSelection && feedback.trainingEligible;
      const receiptId = result?.completed === true && result?.validation_id ? result.validation_id : "No completed validation receipt";
      if (isCurrentSelection) {
        write(container, "#training-eligibility", `<div class="eligibility-summary"><div>${stateBadge(feedback.state)}<b>${trainingEligible ? "Training eligible" : "Training not eligible"}</b><span>Evaluation ${result.evaluation_eligible === true ? "eligible" : "not eligible"}</span></div><small>${esc(feedback.message)} · ${esc(receiptId)}</small></div>`);
        const submit = container.querySelector("#training-submit"); if (submit) submit.disabled = !trainingEligible;
      }
      return result;
    } catch (error) {
      if (validationIsForCurrentSelection(id)) {
        selectedValidation = null;
        const submit = container.querySelector("#training-submit"); if (submit) submit.disabled = true;
        write(container, "#training-eligibility", `<div class="eligibility-summary">${stateBadge("FAILED")}<b>Validation FAILED</b><small>${esc(error.code || "VALIDATION_REQUEST_FAILED")}: ${esc(error.message || "Validation request failed. Training remains disabled.")}</small></div>`);
      }
      throw error;
    }
  }
  function renderJobs(items) {
    const list = container.querySelector("#management-jobs"); if (!list) return;
    list.innerHTML = items.length ? items.map(job => `<article class="management-row-card job-row ${job.job_id === selectedJob?.job_id ? "selected" : ""}"><button class="job-select" data-management="job-select" data-id="${esc(job.job_id)}" aria-pressed="${job.job_id === selectedJob?.job_id}"><span class="management-row-main"><b>${esc(job.request?.import_id ? `Dataset ${shortId(job.request.import_id)}` : `Training job ${shortId(job.job_id)}`)}</b><span>${esc(dateLabel(job.submitted_at_utc))} · ${job.attempts?.length || 0} attempts</span><small class="mono">${esc(job.job_id)}</small></span><span class="management-row-side">${stateBadge(job.state)}</span></button></article>`).join("") : `<div class="management-empty">No training jobs have been submitted.</div>`;
  }
  async function selectJob(id) {
    stopPolling(); selectedJob = await request(`/training/jobs/${encodeURIComponent(id)}`);
    renderJobs(jobRecords);
    const detail = container.querySelector("#management-job-detail");
    if (!detail) return;
    const attempt = selectedJob.attempts?.at(-1), candidate = candidateFromJob(selectedJob);
    detail.innerHTML = `<div class="management-card-heading"><div><h3>Selected job · ${esc(shortId(selectedJob.job_id))}</h3><p class="mono">${esc(selectedJob.job_id)}</p></div>${stateBadge(selectedJob.state)}</div><div class="management-detail-grid"><div><dt>Submitted</dt><dd>${esc(dateLabel(selectedJob.submitted_at_utc))}</dd></div><div><dt>Last updated</dt><dd>${esc(dateLabel(selectedJob.updated_at_utc))}</dd></div><div><dt>Attempts</dt><dd>${selectedJob.attempts?.length || 0}${attempt ? ` · latest ${esc(attempt.ordinal ?? "")}` : ""}</dd></div><div><dt>Current stage</dt><dd id="selected-job-stage">${esc(attempt?.state || "Awaiting attempt")}</dd></div></div><details class="attempt-history"><summary>Attempt history (${selectedJob.attempts?.length || 0})</summary><div class="management-list">${(selectedJob.attempts || []).map(item => `<article class="management-row-card"><div class="management-row-main"><b>Attempt ${esc(item.ordinal ?? "—")}</b><span>${esc(dateLabel(item.created_at_utc || item.updated_at_utc))} · ${esc(item.worker_execution_id || "worker identity unavailable")}</span><small>${esc(item.error?.message || "No attempt error reported")}</small></div>${stateBadge(item.state)}</article>`).join("") || `<div class="management-empty">No attempts recorded.</div>`}</div></details><div id="selected-job-progress" class="management-progress">${selectedJob.state === "RUNNING" ? "Loading live progress…" : esc(selectedJob.error?.message || "Progress details are available for the selected job.")}</div><div class="management-actions"><button class="button button-secondary" data-management="job-logs" data-id="${esc(id)}">Load worker log</button>${["QUEUED", "STARTING", "RUNNING", "CANCEL_REQUESTED"].includes(selectedJob.state) ? `<button class="button button-secondary" data-management="cancel-job" data-id="${esc(id)}">Cancel job</button>` : ""}${["FAILED", "INTERRUPTED"].includes(selectedJob.state) ? `<button class="button button-secondary" data-management="retry-job" data-id="${esc(id)}">Retry failed job</button>` : ""}${selectedJob.state === "UNRESOLVED" ? `<button class="button button-secondary" data-management="reconcile-job" data-id="${esc(id)}">Reconcile</button>` : ""}${candidate ? `<button class="button button-primary" data-management="register-candidate" data-id="${esc(id)}">Register verified candidate</button>` : ""}</div><details class="technical-details" id="selected-job-log-details"><summary>Worker log</summary><pre id="selected-job-log">Load the bounded worker log when needed.</pre></details>${candidate ? `<form id="candidate-registration" class="management-form-grid" hidden><input type="hidden" name="job_id" value="${esc(candidate.job_id)}"><input type="hidden" name="attempt_id" value="${esc(candidate.attempt_id)}"><input type="hidden" name="candidate_reference" value="${esc(candidate.candidate_reference)}"><label class="management-field">Model ID<input class="form-control" name="model_id" required maxlength="64"></label><label class="management-field">Version ID<input class="form-control" name="version_id" required maxlength="64"></label><div class="full-row management-help">Candidate reference is derived from the verified successful attempt. Registration never authorizes activation.</div><button class="button button-primary" type="submit">Register model version</button></form>` : ""}${notice("selected-job-message")}`;
    if (["STARTING", "RUNNING", "CANCEL_REQUESTED"].includes(selectedJob.state)) await refreshProgress(id, attempt?.attempt_id);
    if (["STARTING", "RUNNING", "CANCEL_REQUESTED"].includes(selectedJob.state)) pollTimer = setInterval(() => refreshProgress(id, attempt?.attempt_id).catch(() => {}), 5000);
  }
  async function refreshProgress(id, attemptId) {
    const suffix = attemptId ? `?attempt_id=${encodeURIComponent(attemptId)}` : "";
    const [progress, job] = await Promise.all([request(`/training/jobs/${encodeURIComponent(id)}/progress${suffix}`), request(`/training/jobs/${encodeURIComponent(id)}`)]);
    if (!alive() || selectedJob?.job_id !== id) return;
    selectedJob = job;
    const stage = container.querySelector("#selected-job-stage"); if (stage) stage.textContent = progress.current_stage || progress.state || job.state;
    const panel = container.querySelector("#selected-job-progress"); if (panel) panel.innerHTML = progress.progress_percent == null ? `<span>${esc(progress.current_stage || "Working")}</span><small>Live progress is stage-based; percentage is not reported.</small>` : `<span class="progress-track"><i style="width:${Math.max(0, Math.min(100, progress.progress_percent))}%"></i></span><b>${progress.progress_percent}%</b>`;
    if (!["STARTING", "RUNNING", "CANCEL_REQUESTED"].includes(job.state)) { stopPolling(); await selectJob(id); }
  }
  async function loadJobs() { const result = await request("/training/jobs?limit=50&offset=0"); jobRecords = jobItems(result); renderJobs(jobRecords); }
  async function loadModels() {
    const [registryResult, activeResult] = await Promise.allSettled([request("/models/versions?limit=100&offset=0"), request("/models/active")]);
    if (registryResult.status === "rejected") throw registryResult.reason;
    const result = registryResult.value, active = activeResult.status === "fulfilled" ? activeResult.value : null;
    currentModels = jobItems(result); const activeEl = container.querySelector("#management-active");
    if (activeEl) activeEl.innerHTML = active ? active.active ? `<div class="active-model-banner"><span>Active model</span><b>${esc(active.active.model_id)} · ${esc(active.active.version_id)}</b><small>${esc(active.active.activated_at_utc || "Active runtime")}</small></div>` : `<div class="active-model-banner"><span>Active model</span><b>Frozen baseline runtime</b><small>No isolated model version is currently active.</small></div>` : `<div class="management-empty">Active model status is unavailable. Registry remains readable; refresh or check the backend.</div>`;
    const list = container.querySelector("#management-models"); if (list) list.innerHTML = currentModels.length ? currentModels.map(item => `<article class="management-row-card"><div class="management-row-main"><b>${esc(item.model_id)} <span class="version-tag">${esc(item.version_id)}</span></b><span>Registered ${esc(dateLabel(item.registered_at_utc || item.created_at_utc))}</span><small class="mono">${esc(item.job_id || "Job provenance unavailable")}</small></div><div class="management-row-side">${stateBadge(item.integrity_state || item.status || "registered")}<button class="button button-secondary button-small" data-management="model-detail" data-model="${esc(item.model_id)}" data-version="${esc(item.version_id)}">Details</button><button class="button button-secondary button-small" data-management="activate" data-model="${esc(item.model_id)}" data-version="${esc(item.version_id)}">Activate</button></div></article>`).join("") : `<div class="management-empty">No registered versions were returned by the registry.</div>`;
    const detail = container.querySelector("#management-evaluation [name=model_key]"); if (detail) detail.innerHTML = `<option value="">Select a registered version</option>` + currentModels.map(m => option(encodeURIComponent(JSON.stringify([m.model_id, m.version_id])), `${m.model_id} · ${m.version_id}`)).join("");
    const evaluationDataset = container.querySelector("#management-evaluation [name=import_id]");
    if (evaluationDataset) { const datasets = await request("/datasets"); evaluationDataset.innerHTML = `<option value="">Select an eligible labeled dataset</option>` + jobItems(datasets).filter(x => x.profile === "labeled_evaluation").map(item => option(item.import_id, `Dataset ${shortId(item.import_id)} · labeled evaluation`)).join(""); }
  }
  async function loadModelDetail(model, version) {
    const item = await request(`/models/versions/${encodeURIComponent(model)}/${encodeURIComponent(version)}`);
    const target = container.querySelector("#management-models"); if (!target) return;
    const existing = container.querySelector("#model-detail-expanded"); existing?.remove();
    const integrity = item.integrity || {};
    const evaluations = await Promise.all((item.evaluations || []).map(async record => {
      const existingReceipt = record.receipt || record.result || record;
      if (existingReceipt.metrics) return record;
      const path = evaluationReceiptPath(item.model_id, item.version_id, record.evaluation_id);
      if (!path) return record;
      try { return { ...record, receipt: await request(path) }; }
      catch { return record; }
    }));
    if (!alive()) return;
    target.insertAdjacentHTML("afterend", `<section class="management-card" id="model-detail-expanded"><div class="management-card-heading"><div><h2>${esc(item.model_id)} · ${esc(item.version_id)}</h2><p>Registered version detail</p></div><button class="button button-secondary" data-management="close-model-detail">Close details</button></div><div class="management-detail-grid"><div><dt>Integrity</dt><dd>${esc(integrity.integrity_state || "Not reported")}</dd></div><div><dt>Deployment authorization</dt><dd>${item.deployment_authorized === true ? "Authorized" : "Not authorized"}</dd></div><div><dt>Candidate</dt><dd class="mono">${esc(item.candidate_reference || "Not available")}</dd></div><div><dt>Provenance</dt><dd>${esc(item.job_id || "Not reported")} · ${esc(item.attempt_id || "Not reported")}</dd></div></div><h3>Evaluations</h3>${renderEvaluations(evaluations)}<details class="technical-details"><summary>Artifact identities</summary><pre>${esc(JSON.stringify(integrity.manifest_sha256 || item.manifest_sha256 || {}, null, 2))}</pre></details></section>`);
  }
  function renderEvaluations(items) {
    if (!items.length) return `<div class="management-empty">No evaluation receipt is associated with this version.</div>`;
    return items.map(item => {
      const receipt = item.receipt || item.result || item;
      const metrics = receipt.metrics || item.metrics || {};
      const fields = flattenNumericMetrics(metrics).slice(0, 16);
      return `<article class="evaluation-card"><div class="management-card-heading"><b>Evaluation ${esc(shortId(item.evaluation_id))}</b>${stateBadge(receipt.status || item.status || "completed")}</div>${fields.length ? `<div class="metric-grid">${fields.map(([key,value]) => `<div><span>${esc(key)}</span><b class="tabular">${esc(formatMetric(value, 4))}</b></div>`).join("")}</div>` : `<div class="management-empty">Metric details are unavailable in this response.</div>`}<details class="technical-details"><summary>Evaluation provenance</summary><pre>${esc(JSON.stringify(receipt, null, 2))}</pre></details></article>`;
    }).join("");
  }
  function flattenNumericMetrics(value, prefix = "") {
    if (!value || typeof value !== "object" || Array.isArray(value)) return [];
    return Object.entries(value).flatMap(([key, item]) => {
      const label = prefix ? `${prefix} · ${statusLabel(key)}` : statusLabel(key);
      if (typeof item === "number" && Number.isFinite(item)) return [[label, item]];
      return item && typeof item === "object" ? flattenNumericMetrics(item, label) : [];
    });
  }
  async function initialize() {
    const apiInput = container.querySelector('#management-auth [name="api"]'); if (apiInput) apiInput.value = getApiBase();
    const theme = container.querySelector("#theme-choice"); if (theme) { theme.value = readTheme(); theme.addEventListener("change", () => { try { localStorage.setItem("inspectraTheme", theme.value); } catch { /* Current-page preference still applies. */ } applyTheme(theme.value); }); }
    if (route === "settings" || route === "status") await loadSettingsStatus();
    if (route === "datasets" && adminToken) await loadDatasets();
    if (route === "training" && adminToken) { await loadDatasets(); await loadJobs(); }
    if (route === "models" && adminToken) { await loadDatasets(); await loadModels(); }
  }
  apiController = new AbortController();
  const click = async event => {
    const button = event.target.closest("[data-management]"); if (!button) return;
    const action = button.dataset.management; button.disabled = true;
    try {
      if (action === "disconnect") { authorizationAttempt += 1; adminToken = ""; const input = container.querySelector('#management-auth [name="token"]'); if (input) input.value = ""; txt(container.querySelector("#management-status"), "Disconnected. The in-memory token was cleared."); }
      if (action === "refresh-status") await loadSettingsStatus();
      if (action === "datasets-refresh") await loadDatasets();
      if (action === "dataset-select") await selectDataset(button.dataset.id);
      if (action === "validate-dataset") { const detail = datasetDetails.get(button.dataset.id) || await request(`/datasets/${encodeURIComponent(button.dataset.id)}`); await validate(button.dataset.id, detail.profile); if (selectedDataset?.import_id === button.dataset.id) await selectDataset(button.dataset.id); }
      if (action === "validate-training") { const id = container.querySelector("#training-dataset")?.value; if (!id) throw new Error("Select a dataset first."); const detail = datasetDetails.get(id) || await request(`/datasets/${encodeURIComponent(id)}`); await validate(id, detail.profile); }
      if (action === "submit-training") {
        const selectedId = container.querySelector("#training-dataset")?.value;
        const currentValidation = validationFeedback(selectedValidation, selectedId);
        if (!selectedDataset || selectedDataset.import_id !== selectedId
            || selectedValidation?.import_id !== selectedId || selectedValidation?.state !== "VALIDATED"
            || !currentValidation.trainingEligible) throw new Error("Select and validate a training-eligible dataset first.");
        const body = { import_id: selectedDataset.import_id, validation_id: selectedValidation.validation_id };
        const result = await submitGate.submit(JSON.stringify(body), key => request("/training/jobs", { method: "POST", body: { ...body, idempotency_key: key } }));
        if (result.submitted) { selectedJob = result.result; txt(container.querySelector("#management-submit-result"), `Job ${result.result.job_id} was submitted.`); await loadJobs(); await selectJob(result.result.job_id); }
      }
      if (action === "jobs-refresh") await loadJobs();
      if (action === "job-select") await selectJob(button.dataset.id);
      if (action === "job-logs") { const result = await request(`/training/jobs/${encodeURIComponent(button.dataset.id)}/logs`); txt(container.querySelector("#selected-job-log"), result.text || "No worker log content is available."); container.querySelector("#selected-job-log-details")?.setAttribute("open", ""); }
      if (["cancel-job", "retry-job", "reconcile-job"].includes(action)) { const operation = action.split("-")[0]; const result = await request(`/training/jobs/${encodeURIComponent(button.dataset.id)}/${operation}`, { method: "POST" }); selectedJob = result; await loadJobs(); await selectJob(button.dataset.id); }
      if (action === "register-candidate") { const form = container.querySelector("#candidate-registration"); form.hidden = false; form.querySelector('[name="model_id"]')?.focus(); }
      if (action === "models-refresh") await loadModels();
      if (action === "model-detail") await loadModelDetail(button.dataset.model, button.dataset.version);
      if (action === "close-model-detail") container.querySelector("#model-detail-expanded")?.remove();
      if (action === "activate") {
        const status = await request("/models/active"); const active = status.active || null;
        if (!window.confirm(`Activate ${button.dataset.model}:${button.dataset.version}? The backend will enforce exact-version authorization.`)) return;
        const body = activationRequest(button.dataset.model, button.dataset.version, { active });
        const result = await request("/models/activate", { method: "POST", body });
        txt(container.querySelector("#management-activation-result"), result.message || `Activation status: ${result.status || "completed"}.`); window.dispatchEvent(new Event("inspectra:runtime-changed")); await loadModels();
      }
      if (action === "rollback") {
        const active = await request("/models/active"); const body = rollbackRequest(active);
        if (!window.confirm(`Roll back from ${body.model_id}:${body.version_id} to the previously verified runtime?`)) return;
        const result = await rollbackGate.submit(() => request("/models/rollback", { method: "POST", body }));
        if (result.submitted) { txt(container.querySelector("#management-activation-result"), result.result.message || `Rollback status: ${result.result.status || "completed"}.`); window.dispatchEvent(new Event("inspectra:runtime-changed")); await loadModels(); }
      }
    } catch (error) { const target = route === "datasets" ? "#management-import-result" : route === "training" ? (action === "submit-training" ? "#management-submit-result" : "#selected-job-message") : route === "models" ? (action === "rollback" || action === "activate" ? "#management-activation-result" : "#management-evaluation-result") : "#management-status"; txt(container.querySelector(target), error.message); }
    finally { if (button.isConnected) button.disabled = false; }
  };
  container.addEventListener("click", click);
  const change = async event => {
    if (event.target.id === "training-dataset") { const generation = ++datasetSelectionGeneration; selectedDataset = null; selectedValidation = null; const id = event.target.value; const submit = container.querySelector("#training-submit"); if (submit) submit.disabled = true; if (id) { const dataset = await request(`/datasets/${encodeURIComponent(id)}`); if (generation !== datasetSelectionGeneration || event.target.value !== id || !alive()) return; selectedDataset = dataset; datasetDetails.set(id, dataset); write(container, "#training-eligibility", `<div>${esc(selectedDataset.profile || "Profile not reported")} · ${(selectedDataset.validations || []).length} existing validation records. Run current validation to enable submission.</div>`); } }
  };
  container.addEventListener("change", change);
  container.addEventListener("submit", async event => {
    event.preventDefault();
    try {
      if (event.target.id === "management-auth") {
        const values = formValues(event.target), clean = saveApiBase(values.api); event.target.elements.api.value = clean;
        const token = String(values.token || ""), attempt = ++authorizationAttempt;
        txt(container.querySelector("#management-status"), "Checking administrator authorization…");
        try {
          const result = await request("/management/status", {}, token);
          if (attempt !== authorizationAttempt || !alive()) return;
          adminToken = token;
          txt(container.querySelector("#management-status"), `Connected · namespace ${result.namespace || "available"}`);
          event.target.elements.token.value = ""; window.dispatchEvent(new Event("inspectra:health-refresh")); await initializeRouteData();
        } catch (error) {
          if (attempt !== authorizationAttempt || !alive()) return;
          adminToken = ""; event.target.elements.token.value = "";
          const message = error.status === 401 ? "Administrator credential was rejected." : error.status === 403 ? "Administrator access is forbidden by the backend." : error.status === 503 ? "Administrator management is disabled or not configured on the backend." : error.message;
          txt(container.querySelector("#management-status"), message);
        }
      }
      if (event.target.id === "management-import") {
        const form = event.target, file = form.elements.archive.files?.[0]; if (!file) throw new Error("Choose one ZIP dataset archive.");
        const body = new FormData(); body.append("source_type", "zip"); body.append("profile", form.elements.profile.value); body.append("files", file, file.name); if (form.elements.display_name.value) body.append("display_name", form.elements.display_name.value);
        txt(container.querySelector("#management-import-result"), "Uploading and importing dataset…");
        const result = await request("/datasets/import", { method: "POST", form: body }); txt(container.querySelector("#management-import-result"), importCompletionMessage(result)); await loadDatasets();
      }
      if (event.target.id === "candidate-registration") {
        const values = formValues(event.target); const result = await request("/models/versions", { method: "POST", body: values }); txt(container.querySelector("#selected-job-message"), `Registered ${result.model_id}:${result.version_id}. Activation remains a separate authorized action.`); location.hash = "#/models";
      }
      if (event.target.id === "management-evaluation") {
        const values = formValues(event.target), [modelId, versionId] = JSON.parse(decodeURIComponent(values.model_key)), importId = values.import_id;
        let validation = validationByImport.get(importId);
        if (!validation || validation.evaluation_eligible !== true) { const info = await request(`/datasets/${encodeURIComponent(importId)}`); validation = await request(`/datasets/${encodeURIComponent(importId)}/validate?profile=${encodeURIComponent(info.profile || "labeled_evaluation")}`, { method: "POST" }); validationByImport.set(importId, validation); }
        if (validation.evaluation_eligible !== true || !validation.validation_id) throw new Error("The selected dataset does not have a current evaluation-eligible validation.");
        const response = await request("/evaluations", { method: "POST", body: { model_id: modelId, version_id: versionId, import_id: importId, validation_id: validation.validation_id } });
        txt(container.querySelector("#management-evaluation-result"), `Evaluation accepted · ${response.evaluation_id || "ID not reported"} · checking for a completed receipt…`);
        if (response.evaluation_id) {
          let receipt = response;
          for (let attempt = 0; attempt < 30 && !["completed", "failed", "rejected"].includes(String(receipt.status || "").toLowerCase()); attempt++) {
            await new Promise(resolve => setTimeout(resolve, 2000)); if (apiController.signal.aborted) return;
            receipt = await request(`/evaluations/${encodeURIComponent(response.evaluation_id)}?model_id=${encodeURIComponent(modelId)}&version_id=${encodeURIComponent(versionId)}`);
          }
          const target = container.querySelector("#management-evaluation-result");
          if (target) target.innerHTML = `<p>Evaluation ${esc(statusLabel(receipt.status || "pending"))} · ${esc(response.evaluation_id)}</p>${renderEvaluations([receipt])}`;
        }
      }
    } catch (error) { const target = event.target.id === "management-import" ? "#management-import-result" : event.target.id === "management-evaluation" ? "#management-evaluation-result" : event.target.id === "candidate-registration" ? "#selected-job-message" : "#management-status"; txt(container.querySelector(target), error.message); }
  });
  async function initializeRouteData() { if (route === "datasets") await loadDatasets(); if (route === "training") { await loadDatasets(); await loadJobs(); } if (route === "models") { await loadDatasets(); await loadModels(); } }
  function applyTheme(value) { document.documentElement.dataset.theme = value; }
  initialize().catch(error => { if (alive()) txt(container.querySelector("#management-status"), error.message); });
  return () => { stopPolling(); apiController?.abort(); container.removeEventListener("click", click); container.removeEventListener("change", change); };
}
