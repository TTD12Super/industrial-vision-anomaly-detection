let adminToken = "";

export function escapeManagementText(value) {
  return String(value ?? "").replace(/[&<>"']/g, char => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));
}

export function managementMarkup() {
  return `<section class="page-intro"><div><span class="eyebrow">LOCAL ADMINISTRATION</span><h1>Training &amp; models</h1><p>Import and validate a dataset, submit a training job, inspect evaluation evidence, and manage isolated model versions.</p></div><button class="button button-secondary" data-management="refresh">Refresh</button></section>
  <div class="management-notice" role="note">This panel requires an explicitly configured management service. The bearer token is kept only in this page's memory and is not written to browser storage.</div>
  <section class="management-card"><h2>Administrator access</h2><form id="management-auth" class="management-row"><label class="management-field">API base URL<input class="form-control" name="api" type="url" autocomplete="url" value="" required></label><label class="management-field">Administrator token<input class="form-control" name="token" type="password" autocomplete="off" minlength="32" required></label><button class="button button-primary" type="submit">Connect</button></form><div id="management-status" role="status" class="management-output">Not connected.</div></section>
  <div class="management-grid"><section class="management-card"><h2>Import dataset</h2><form id="management-import"><label class="management-field">Profile<select class="form-control" name="profile"><option value="train_only_anomaly">Training only · normal samples</option><option value="labeled_evaluation">Labeled evaluation</option></select></label><label class="management-field">Display name<input class="form-control" name="display_name" maxlength="128"></label><label class="management-field">Folder or ZIP<input class="form-control" name="files" type="file" webkitdirectory directory multiple required></label><div class="management-actions"><button class="button button-secondary" type="button" data-management="choose-zip">Choose ZIP</button><button class="button button-primary" type="submit">Import selected files</button></div><input id="management-zip" type="file" accept=".zip,application/zip" hidden></form><div id="management-import-result" class="management-output"></div></section>
  <section class="management-card"><h2>Validate &amp; train</h2><form id="management-job"><label class="management-field">Import ID<input class="form-control" name="import_id" pattern="[a-f0-9]{32}" required></label><label class="management-field">Validation ID<input class="form-control" name="validation_id" pattern="[a-f0-9]{32}" required></label><div class="management-actions"><button class="button button-secondary" type="button" data-management="validate">Validate dataset</button><button class="button button-primary" type="submit">Queue training</button></div></form><div id="management-validation" class="management-output"></div></section>
  <section class="management-card"><h2>Jobs</h2><button class="button button-secondary" data-management="jobs">Load jobs</button><form id="management-job-actions" class="management-row"><label class="management-field">Job ID<input class="form-control" name="job_id" required></label><label class="management-field">Attempt ID (optional)<input class="form-control" name="attempt_id"></label><button class="button button-secondary" type="button" data-management="progress">Progress &amp; logs</button><button class="button button-secondary" type="button" data-management="cancel">Cancel</button><button class="button button-secondary" type="button" data-management="retry">Retry</button><button class="button button-secondary" type="button" data-management="reconcile">Reconcile</button></form><div id="management-jobs" class="management-output">No job data loaded.</div></section>
  <section class="management-card"><h2>Evaluation &amp; registry</h2><form id="management-evaluation"><label class="management-field">Model ID<input class="form-control" name="model_id" required></label><label class="management-field">Version ID<input class="form-control" name="version_id" required></label><label class="management-field">Import ID<input class="form-control" name="import_id" pattern="[a-f0-9]{32}" required></label><label class="management-field">Validation ID<input class="form-control" name="validation_id" pattern="[a-f0-9]{32}" required></label><button class="button button-primary" type="submit">Queue controlled evaluation</button></form><button class="button button-secondary" data-management="models">Load registered models</button><div id="management-models" class="management-output">No registry data loaded.</div></section>
  <section class="management-card"><h2>Isolated activation</h2><p>Activation is available only when the backend has an isolated runtime configured and all authorization checks pass.</p><form id="management-activation"><label class="management-field">Model ID<input class="form-control" name="model_id" required></label><label class="management-field">Version ID<input class="form-control" name="version_id" required></label><button class="button button-secondary" type="submit">Request activation</button><button class="button button-secondary" type="button" data-management="rollback">Request rollback</button></form><div id="management-activation-result" class="management-output"></div></section></div>`;
}

async function call(path, { method = "GET", body, form } = {}) {
  if (!adminToken) throw new Error("Connect with the configured administrator token first.");
  const base = document.querySelector('#management-auth [name="api"]')?.value.trim().replace(/\/$/, "") || location.origin;
  const headers = { Authorization: `Bearer ${adminToken}` };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(`${base}/api/v3${path}`, { method, headers, body: body === undefined ? form : JSON.stringify(body) });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : data.detail?.message || `Management API returned HTTP ${response.status}.`);
  return data;
}

function show(id, data) {
  const target = document.getElementById(id);
  if (target) target.textContent = typeof data === "string" ? data : JSON.stringify(data, null, 2);
}
function fields(form) { return Object.fromEntries(new FormData(form)); }
function asForm(fieldsObject) { const result = new FormData(); for (const [key, value] of Object.entries(fieldsObject)) if (value !== "") result.append(key, value); return result; }

export function registryDetailPaths(items) {
  if (!Array.isArray(items)) throw new TypeError("Registry items must be an array.");
  return items.map(item => {
    if (!item || typeof item.model_id !== "string" || typeof item.version_id !== "string") {
      throw new TypeError("Registry item is missing its model/version identity.");
    }
    return `/models/versions/${encodeURIComponent(item.model_id)}/${encodeURIComponent(item.version_id)}`;
  });
}

export function rollbackRequest(activeStatus) {
  const active = activeStatus?.active;
  if (!active || typeof active.model_id !== "string" || !active.model_id.trim()
      || typeof active.version_id !== "string" || !active.version_id.trim()) {
    throw new Error("No current active model identity is available; rollback was not requested.");
  }
  return {
    model_id: active.model_id,
    version_id: active.version_id,
    expected_active_model_id: active.model_id,
    expected_active_version_id: active.version_id,
  };
}

export class RollbackSubmissionGate {
  constructor() { this.pending = false; }

  async submit(action) {
    if (this.pending) return { submitted: false, pending: true };
    this.pending = true;
    try { return { submitted: true, result: await action() }; }
    finally { this.pending = false; }
  }
}

export class TrainingSubmissionGate {
  constructor(keyFactory = () => crypto.randomUUID()) {
    this.keyFactory = keyFactory;
    this.pending = false;
    this.signature = null;
    this.idempotencyKey = null;
  }

  async submit(signature, send) {
    if (this.pending) return { submitted: false, pending: true };
    if (this.signature !== signature || !this.idempotencyKey) {
      this.signature = signature;
      this.idempotencyKey = this.keyFactory();
    }
    this.pending = true;
    try {
      const result = await send(this.idempotencyKey);
      this.signature = null;
      this.idempotencyKey = null;
      return { submitted: true, pending: false, result };
    } finally {
      this.pending = false;
    }
  }
}

export function mountTrainingManagement(container) {
  const trainingSubmissionGate = new TrainingSubmissionGate();
  const rollbackSubmissionGate = new RollbackSubmissionGate();
  container.innerHTML = managementMarkup();
  const form = container.querySelector("#management-auth");
  form.elements.api.value = localStorage.getItem("industrialVisionApiBaseUrl") || location.origin;
  container.addEventListener("click", async event => {
    const button = event.target.closest("[data-management]"); if (!button) return;
    const action = button.dataset.management;
    try {
      if (action === "choose-zip") container.querySelector("#management-zip").click();
      if (action === "refresh") show("management-status", await call("/management/status"));
      if (action === "validate") {
        const values = fields(container.querySelector("#management-job"));
        show("management-validation", await call(`/datasets/${encodeURIComponent(values.import_id)}/validate?profile=${encodeURIComponent(container.querySelector("#management-import [name=profile]").value)}`, { method: "POST" }));
      }
      if (action === "jobs") show("management-jobs", await call("/training/jobs"));
      if (["progress", "cancel", "retry", "reconcile"].includes(action)) {
        const values = fields(container.querySelector("#management-job-actions"));
        const id = encodeURIComponent(values.job_id);
        if (action === "cancel" || action === "retry" || action === "reconcile") show("management-jobs", await call(`/training/jobs/${id}/${action}`, { method: "POST" }));
        else {
          const suffix = values.attempt_id ? `?attempt_id=${encodeURIComponent(values.attempt_id)}` : "";
          const [progress, logs] = await Promise.all([call(`/training/jobs/${id}/progress${suffix}`), call(`/training/jobs/${id}/logs${suffix}`)]);
          show("management-jobs", { progress, logs });
        }
      }
      if (action === "models") {
        const registry = await call("/models/versions");
        const paths = registryDetailPaths(registry.items);
        const items = await Promise.all(paths.map(path => call(path)));
        show("management-models", { items });
      }
      if (action === "rollback") {
        if (rollbackSubmissionGate.pending) return;
        button.disabled = true;
        try {
          const outcome = await rollbackSubmissionGate.submit(async () => {
            const activeStatus = await call("/models/active");
            const request = rollbackRequest(activeStatus);
            if (!window.confirm(`Roll back from ${request.model_id}:${request.version_id} to the previously verified runtime?`)) return { cancelled: true };
            return call("/models/rollback", { method: "POST", body: request });
          });
          if (outcome.submitted && !outcome.result?.cancelled) show("management-activation-result", outcome.result);
        } finally {
          button.disabled = false;
        }
      }
    } catch (error) { show(action === "validate" ? "management-validation" : action === "jobs" || ["progress", "cancel", "retry", "reconcile"].includes(action) ? "management-jobs" : action === "models" ? "management-models" : action === "rollback" ? "management-activation-result" : "management-status", error.message); }
  });
  container.querySelector("#management-zip").addEventListener("change", () => {
    const input = container.querySelector('#management-import [name="files"]');
    if (input) { const transfer = new DataTransfer(); for (const file of container.querySelector("#management-zip").files) transfer.items.add(file); input.files = transfer.files; }
  });
  form.addEventListener("submit", async event => {
    event.preventDefault();
    const values = fields(form); adminToken = values.token;
    try { const data = await call("/management/status"); show("management-status", data); }
    catch (error) { adminToken = ""; show("management-status", error.message); }
  });
  container.querySelector("#management-import").addEventListener("submit", async event => {
    event.preventDefault();
    try {
      const importForm = event.currentTarget; const fileInput = importForm.elements.files;
      const files = Array.from(fileInput.files || []); if (!files.length) throw new Error("Choose a folder or ZIP file.");
      const zip = files.length === 1 && (files[0].name.toLowerCase().endsWith(".zip") || !files[0].webkitRelativePath);
      const body = new FormData(); body.append("source_type", zip ? "zip" : "folder"); body.append("profile", importForm.elements.profile.value);
      if (importForm.elements.display_name.value) body.append("display_name", importForm.elements.display_name.value);
      for (const file of files) { body.append("files", file, file.name); if (!zip) body.append("relative_paths", file.webkitRelativePath || file.name); }
      const data = await call("/datasets/import", { method: "POST", form: body }); show("management-import-result", data);
      const id = data.import_id || data.id; if (id) container.querySelector('#management-job [name="import_id"]').value = id;
    } catch (error) { show("management-import-result", error.message); }
  });
  container.querySelector("#management-job").addEventListener("submit", async event => {
    event.preventDefault(); const form = event.currentTarget; const values = fields(form);
    const submitButton = form.querySelector('button[type="submit"]');
    if (trainingSubmissionGate.pending) return;
    if (submitButton) { submitButton.disabled = true; submitButton.setAttribute("aria-busy", "true"); }
    try {
      const response = await trainingSubmissionGate.submit(JSON.stringify(values), idempotencyKey =>
        call("/training/jobs", { method: "POST", body: { ...values, idempotency_key: idempotencyKey } }));
      if (response.submitted) show("management-jobs", response.result);
    }
    catch (error) { show("management-jobs", error.message); }
    finally {
      if (submitButton) { submitButton.disabled = false; submitButton.removeAttribute("aria-busy"); }
    }
  });
  container.querySelector("#management-evaluation").addEventListener("submit", async event => {
    event.preventDefault();
    try { show("management-models", await call("/evaluations", { method: "POST", body: fields(event.currentTarget) })); }
    catch (error) { show("management-models", error.message); }
  });
  container.querySelector("#management-activation").addEventListener("submit", async event => {
    event.preventDefault();
    try { show("management-activation-result", await call("/models/activate", { method: "POST", body: fields(event.currentTarget) })); }
    catch (error) { show("management-activation-result", error.message); }
  });
}
