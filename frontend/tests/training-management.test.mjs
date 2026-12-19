import test from "node:test";
import assert from "node:assert/strict";
import { activationRequest, adminUiMode, candidateFromJob, clearAdminCredential, escapeManagementText, evaluationReceiptPath, importCompletionMessage, managementMarkup, mountTrainingManagement, registryDetailPaths, rollbackRequest, RollbackSubmissionGate, TrainingSubmissionGate, ValidationSubmissionGate, validationFeedback } from "../src/training-management.mjs";

test("import completion uses authoritative nested file count and import ID", () => {
  assert.equal(importCompletionMessage({ import_id: "a".repeat(32), manifest: { file_count: 70 } }),
    `Import completed · 70 files · ${"a".repeat(32)}`);
  assert.equal(importCompletionMessage({ import_id: "b".repeat(32), manifest: { file_count: 1 } }),
    `Import completed · 1 file · ${"b".repeat(32)}`);
  assert.equal(importCompletionMessage({ manifest: { file_count: "70" } }),
    "Import completed · file count unavailable files · import ID unavailable");
});

test("validation feedback separates successful receipts from invalid, failed, stale, and pending states", () => {
  const validated = validationFeedback({ state: "VALIDATED", status: "VALIDATED", completed: true,
    import_id: "import-a", validation_id: "v1", training_eligible: true }, "import-a");
  assert.equal(validated.trainingEligible, true);
  assert.match(validated.message, /VALIDATED.*training eligible/);

  for (const [state, field] of [
    ["INVALID", { errors: [{ code: "CORRUPT_IMAGE", message: "Image could not be decoded." }] }],
    ["FAILED", { error: { code: "VALIDATION_EXECUTION_FAILED", message: "Validation execution failed (AttributeError)." } }],
    ["STALE", { error: { code: "IMPORT_CONTENT_STALE", message: "Imported content changed." } }],
  ]) {
    const feedback = validationFeedback({ state, ...field });
    assert.equal(feedback.trainingEligible, false);
    assert.match(feedback.message, new RegExp(`Validation ${state}`));
    assert.match(feedback.message, /[A-Z_]+:/);
  }

  const noReceipt = validationFeedback({ state: "VALIDATED", import_id: "import-a", training_eligible: true, validation_id: "v2" }, "import-a");
  assert.equal(noReceipt.trainingEligible, false);
  assert.match(noReceipt.message, /completed receipt is unavailable/);
  assert.equal(validationFeedback({ state: "VALIDATED", completed: true, import_id: "import-a", validation_id: "v3", training_eligible: true }, "import-b").trainingEligible, false);
  assert.equal(validationFeedback({ state: "VALIDATING" }).trainingEligible, false);
});

test("validation gate allows only one full validation request per import at a time", async () => {
  const gate = new ValidationSubmissionGate();
  let release, calls = 0;
  const first = gate.submit("import-a", async () => {
    calls++;
    await new Promise(resolve => { release = resolve; });
    return { state: "VALIDATED" };
  });
  const duplicate = await gate.submit("import-a", async () => { calls++; });
  assert.deepEqual(duplicate, { submitted: false, pending: true });
  assert.equal(calls, 1);
  release();
  assert.deepEqual(await first, { submitted: true, result: { state: "VALIDATED" } });
  assert.equal(gate.pending.has("import-a"), false);
});

test("dataset interaction retains all validation outcomes after details refresh and ignores stale selection responses", async () => {
  const originalGlobals = Object.fromEntries(["location", "document", "localStorage", "fetch", "window", "FormData"].map(key => [key, globalThis[key]]));
  const ids = { validated: "a".repeat(32), invalid: "b".repeat(32), failed: "c".repeat(32), stale: "d".repeat(32), first: "e".repeat(32), second: "f".repeat(32) };
  const outcomes = new Map([
    [ids.validated, { state: "VALIDATED", status: "VALIDATED", import_id: ids.validated, validation_id: "1".repeat(32), completed: true, training_eligible: true, evaluation_eligible: false }],
    [ids.invalid, { state: "INVALID", import_id: ids.invalid, validation_id: "2".repeat(32), error: { code: "CORRUPT_IMAGE", message: "Image could not be decoded." } }],
    [ids.failed, { state: "FAILED", import_id: ids.failed, validation_id: "3".repeat(32), error: { code: "VALIDATION_EXECUTION_FAILED", message: "Validation execution failed (AttributeError)." } }],
    [ids.stale, { state: "STALE", import_id: ids.stale, validation_id: "4".repeat(32), error: { code: "IMPORT_CONTENT_STALE", message: "Imported content changed." } }],
  ]);
  const response = body => new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } });
  let holdFirstDetail = false, firstDetailStarted, releaseFirstDetail, holdFirstValidation = false, firstValidationStarted, releaseFirstValidation, trainingPosts = 0;
  globalThis.location = new URL("http://localhost:5173");
  globalThis.document = { documentElement: { dataset: {} }, querySelector: selector => selector === 'meta[name="inspectra-api-mode"]' ? { content: "same-origin" } : null };
  globalThis.localStorage = { getItem: () => null, setItem() {} };
  globalThis.window = { dispatchEvent() {} };
  globalThis.FormData = class { constructor(form) { this.form = form; } [Symbol.iterator]() { return Object.entries(this.form.values)[Symbol.iterator](); } };
  globalThis.fetch = async (url, options = {}) => {
    const path = new URL(url).pathname;
    if (path === "/api/health") return response({ status: "ok", admin_access_mode: "protected_https", management_enabled: true, ai: { ready: true, categories: [] } });
    if (path.endsWith("/api/v3/management/status")) return response({ configured: true, namespace: "synthetic" });
    if (path.endsWith("/api/v3/datasets")) return response({ items: [ids.validated, ids.invalid, ids.failed, ids.stale, ids.first, ids.second].map(import_id => ({ import_id, profile: "train_only_anomaly", file_count: 2, status: "completed" })) });
    const detail = path.match(/\/api\/v3\/datasets\/([0-9a-f]{32})$/);
    if (detail) {
      const id = detail[1];
      if (id === ids.first && holdFirstDetail) {
        holdFirstDetail = false;
        firstDetailStarted?.();
        return await new Promise(resolve => { releaseFirstDetail = resolve; });
      }
      return response({ import_id: id, profile: "train_only_anomaly", file_count: 2, status: "completed", content_fingerprint: "synthetic", validations: [] });
    }
    const validation = path.match(/\/api\/v3\/datasets\/([0-9a-f]{32})\/validate$/);
    if (validation) {
      const id = validation[1];
      if (id === ids.first && holdFirstValidation) {
        holdFirstValidation = false;
        firstValidationStarted?.();
        return await new Promise(resolve => { releaseFirstValidation = resolve; });
      }
      return response(outcomes.get(id) || { state: "FAILED", import_id: id, error: { code: "UNEXPECTED", message: "Synthetic failure." } });
    }
    if (path.endsWith("/api/v3/training/jobs")) {
      if ((options.method || "GET").toUpperCase() === "POST") trainingPosts++;
      return response({ job_id: "unexpected", items: [] });
    }
    return response({ items: [] });
  };

  const makeContainer = () => {
    const elements = new Map();
    const get = selector => {
      if (!elements.has(selector)) elements.set(selector, { value: "", textContent: "", innerHTML: "", hidden: false, disabled: false, isConnected: true, addEventListener() {} });
      return elements.get(selector);
    };
    const container = { isConnected: true, innerHTML: "", listeners: {}, addEventListener(name, fn) { this.listeners[name] = fn; }, removeEventListener() {}, querySelector: get, querySelectorAll(selector) { return selector.includes("#training-dataset") ? [get("#training-dataset")] : []; } };
    const selection = get("#training-dataset"); selection.id = "training-dataset";
    const form = get("#management-auth"); form.id = "management-auth"; form.values = { api: "http://localhost:5173", token: "synthetic-admin-token-" + "x".repeat(32) }; form.elements = { api: get('#management-auth [name="api"]'), token: get('#management-auth [name="token"]') };
    form.elements.api.value = form.values.api; form.elements.token.value = form.values.token;
    return container;
  };
  const dispatchClick = async (container, action, data = {}) => {
    const button = { dataset: { management: action, ...data }, disabled: false, isConnected: true };
    const promise = container.listeners.click({ target: { closest: () => button } });
    return { button, promise };
  };
  let disposeAuth, disposeDatasets, disposeTraining;
  try {
    const auth = makeContainer(); disposeAuth = mountTrainingManagement(auth, "settings");
    await new Promise(resolve => setTimeout(resolve, 0));
    await auth.listeners.submit({ preventDefault() {}, target: auth.querySelector("#management-auth") });
    assert.equal(auth.querySelector("#management-status").textContent, "Connected · namespace synthetic");
    disposeAuth(); auth.isConnected = false;

    const datasets = makeContainer(); disposeDatasets = mountTrainingManagement(datasets, "datasets");
    await new Promise(resolve => setTimeout(resolve, 0));
    for (const [label, id, expected] of [
      ["validated", ids.validated, /Validation VALIDATED.*training eligible/],
      ["invalid", ids.invalid, /Validation INVALID.*CORRUPT_IMAGE: Image could not be decoded/],
      ["failed", ids.failed, /Validation FAILED.*VALIDATION_EXECUTION_FAILED/],
      ["stale", ids.stale, /Validation STALE.*IMPORT_CONTENT_STALE/],
    ]) {
      await dispatchClick(datasets, "dataset-select", { id });
      const result = await dispatchClick(datasets, "validate-dataset", { id });
      await result.promise;
      const rendered = datasets.querySelector("#dataset-detail").innerHTML;
      assert.match(rendered, expected, `${label} feedback remains visible after the details refresh`);
    }
    disposeDatasets(); datasets.isConnected = false;

    const training = makeContainer(); disposeTraining = mountTrainingManagement(training, "training");
    await new Promise(resolve => setTimeout(resolve, 0));
    const select = training.querySelector("#training-dataset");
    let detailStarted;
    const detailReady = new Promise(resolve => { detailStarted = resolve; });
    holdFirstDetail = true; firstDetailStarted = detailStarted; select.value = ids.first;
    const firstSelection = training.listeners.change({ target: select });
    await detailReady;
    select.value = ids.second;
    await training.listeners.change({ target: select });
    releaseFirstDetail(response({ import_id: ids.first, profile: "train_only_anomaly", file_count: 2, validations: [] }));
    await firstSelection;
    assert.match(training.querySelector("#training-eligibility").innerHTML, /train_only_anomaly/);
    assert.equal(training.querySelector("#training-submit").disabled, true);

    select.value = ids.first;
    await training.listeners.change({ target: select });
    let validationStarted;
    const validationReady = new Promise(resolve => { validationStarted = resolve; });
    holdFirstValidation = true; firstValidationStarted = validationStarted;
    const pendingValidation = await dispatchClick(training, "validate-training");
    await validationReady;
    select.value = ids.second;
    await training.listeners.change({ target: select });
    releaseFirstValidation(response({ state: "VALIDATED", import_id: ids.first, validation_id: "9".repeat(32), completed: true, training_eligible: true }));
    await pendingValidation.promise;
    assert.equal(training.querySelector("#training-submit").disabled, true);
    assert.doesNotMatch(training.querySelector("#training-eligibility").innerHTML, /Validation VALIDATED.*training eligible/);
    await (await dispatchClick(training, "submit-training")).promise;
    assert.equal(trainingPosts, 0, "a late receipt for another import cannot submit a training job");
  } finally {
    disposeAuth?.(); disposeDatasets?.(); disposeTraining?.(); clearAdminCredential();
    for (const [key, value] of Object.entries(originalGlobals)) { if (value === undefined) delete globalThis[key]; else globalThis[key] = value; }
  }
});

test("management routes separate dataset, training, model, and settings workflows", () => {
  assert.match(managementMarkup("datasets"), /management-import/);
  assert.match(managementMarkup("datasets"), /Imported datasets/);
  assert.match(managementMarkup("training"), /training-dataset/);
  assert.match(managementMarkup("training"), /training-submit/);
  assert.doesNotMatch(managementMarkup("training"), /name="import_id" pattern|name="validation_id" pattern/);
  assert.match(managementMarkup("models"), /management-evaluation/);
  const settings = managementMarkup("settings");
  assert.match(settings, /management-auth/);
  assert.match(settings, /never saved in browser storage/i);
  assert.doesNotMatch(settings, /localStorage\.setItem\([^)]*token|Authorization\s*:\s*["']Bearer/i);
});

test("production Settings displays the effective same-origin API address as read-only", () => {
  globalThis.location = new URL("https://lamkhang.site");
  globalThis.document = { querySelector: () => ({ content: "auto" }) };
  globalThis.localStorage = { getItem() { throw new Error("production must ignore browser storage"); } };
  const settings = managementMarkup("settings");
  assert.match(settings, /name="api"[^>]*readonly aria-readonly="true"/);
  assert.match(settings, /API address is automatically configured for this deployment/);
});

test("administrator Settings remains local by default and requires explicit protected HTTPS backend mode remotely", () => {
  assert.equal(adminUiMode({ hostname: "localhost", protocol: "http:" }), "local");
  assert.equal(adminUiMode({ hostname: "127.0.0.1", protocol: "http:" }), "local");
  assert.equal(adminUiMode({ hostname: "127.999.1.1", protocol: "http:" }), "disabled");
  assert.equal(adminUiMode({ hostname: "lamkhang.site", protocol: "https:", adminAccessMode: "local", managementEnabled: true }), "disabled");
  assert.equal(adminUiMode({ hostname: "lamkhang.site", protocol: "https:", adminAccessMode: "protected_https", managementEnabled: false }), "disabled");
  assert.equal(adminUiMode({ hostname: "staging.example.test", protocol: "https:", adminAccessMode: "protected_https", managementEnabled: true }), "protected_https");
  assert.equal(adminUiMode({ hostname: "staging.example.test", protocol: "http:", adminAccessMode: "protected_https", managementEnabled: true }), "disabled");
});

test("Settings authorization uses memory only, clears rejected credentials, and ignores stale connects after Disconnect", async () => {
  const originals = Object.fromEntries(["location", "document", "localStorage", "fetch", "window", "FormData"].map(key => [key, globalThis[key]]));
  let statusMode = "success", releaseStatus, statusCalls = 0, storageWrites = 0, observedAuthorization = "";
  globalThis.location = new URL("http://localhost:5173");
  globalThis.document = { querySelector: selector => selector === 'meta[name="inspectra-api-mode"]' ? { content: "same-origin" } : null };
  globalThis.localStorage = { getItem: () => null, setItem: () => { storageWrites += 1; } };
  globalThis.window = { dispatchEvent() {} };
  globalThis.FormData = class { constructor(form) { this.form = form; } [Symbol.iterator]() { return Object.entries(this.form.values)[Symbol.iterator](); } };
  globalThis.fetch = async (url, options = {}) => {
    if (String(url).endsWith("/api/health")) return new Response(JSON.stringify({ status: "ok", service: "test", database: "connected", upload_max_bytes: 1024, admin_access_mode: "protected_https", management_enabled: true, ai: { status: "ready", ready: true, categories: [] } }), { status: 200, headers: { "content-type": "application/json" } });
    statusCalls += 1; observedAuthorization = options.headers?.Authorization || "";
    if (statusMode === "pending") return await new Promise(resolve => { releaseStatus = resolve; });
    const accepted = statusMode === "success";
    return new Response(JSON.stringify(accepted ? { configured: true, namespace: "test" } : { detail: "Administrator authorization is required." }), { status: accepted ? 200 : 401, headers: { "content-type": "application/json" } });
  };

  const makeContainer = () => {
    const elements = new Map();
    const get = key => { if (!elements.has(key)) elements.set(key, { value: "", textContent: "", innerHTML: "", hidden: false, disabled: false, isConnected: true, addEventListener() {} }); return elements.get(key); };
    const form = get("form"); form.id = "management-auth"; form.values = { api: "http://localhost:5173", token: "synthetic-test-administrator-credential-123456" }; form.elements = { api: get("api"), token: get("token") };
    const status = get("status"), token = form.elements.token, api = form.elements.api, theme = get("theme"), controls = get("controls"), message = get("message"), system = get("system");
    return { isConnected: true, innerHTML: "", listeners: {}, addEventListener(name, callback) { this.listeners[name] = callback; }, removeEventListener() {}, querySelector(selector) { return ({ '#management-auth [name="api"]': api, '#management-auth [name="token"]': token, "#management-auth": form, "#theme-choice": theme, "#admin-access-controls": controls, "#admin-access-message": message, "#management-status": status, "#management-system-status": system })[selector] || null; }, querySelectorAll() { return []; }, form, status, token, controls, message, system };
  };
  const click = async (container, action) => { const button = { dataset: { management: action }, disabled: false, isConnected: true }; await container.listeners.click({ target: { closest: () => button } }); };
  let dispose;
  try {
    let container = makeContainer(); dispose = mountTrainingManagement(container, "settings");
    await new Promise(resolve => setTimeout(resolve, 0));
    await container.listeners.submit({ preventDefault() {}, target: container.form });
    assert.equal(container.status.textContent, "Connected · namespace test");
    assert.equal(observedAuthorization, `Bearer ${container.form.values.token}`);
    assert.equal(container.token.value, "");
    assert.equal(storageWrites, 0);
    await click(container, "disconnect");
    assert.match(container.status.textContent, /Disconnected/);
    assert.equal(container.token.value, "");
    const priorStatusCalls = statusCalls;
    await click(container, "refresh-status");
    assert.equal(statusCalls, priorStatusCalls, "disconnected status refresh does not use the old credential");
    dispose(); container.isConnected = false;

    statusMode = "rejected"; container = makeContainer(); dispose = mountTrainingManagement(container, "settings");
    await new Promise(resolve => setTimeout(resolve, 0));
    await container.listeners.submit({ preventDefault() {}, target: container.form });
    assert.equal(container.status.textContent, "Administrator credential was rejected.");
    assert.equal(container.token.value, "");
    assert.equal(storageWrites, 0);
    dispose(); container.isConnected = false;

    statusMode = "pending"; container = makeContainer(); dispose = mountTrainingManagement(container, "settings");
    await new Promise(resolve => setTimeout(resolve, 0));
    const pendingConnect = container.listeners.submit({ preventDefault() {}, target: container.form });
    await new Promise(resolve => setTimeout(resolve, 0));
    await click(container, "disconnect");
    releaseStatus(new Response(JSON.stringify({ configured: true, namespace: "test" }), { status: 200, headers: { "content-type": "application/json" } }));
    await pendingConnect;
    assert.match(container.status.textContent, /Disconnected/);
    assert.equal(container.token.value, "");
    const beforeRefresh = statusCalls;
    await click(container, "refresh-status");
    assert.equal(statusCalls, beforeRefresh, "a late successful response cannot restore the disconnected session");
    assert.equal(storageWrites, 0);
  } finally {
    dispose?.();
    for (const [key, value] of Object.entries(originals)) { if (value === undefined) delete globalThis[key]; else globalThis[key] = value; }
  }
});

test("candidate registration is available only for a verified successful latest attempt", () => {
  const success = { job_id: "job", state: "SUCCEEDED", attempts: [{ attempt_id: "attempt", worker_execution_id: "634ccadc7d464f8b9a2efe1750dbd5a5", state: "SUCCEEDED", candidate_integrity: "verified", result: { candidate: { candidate_relative_path: "candidates/4fbcae456a5242469ba3f82bded0dcf4", candidate_execution_id: "4fbcae456a5242469ba3f82bded0dcf4", deployment_authorized: false } } }] };
  assert.deepEqual(candidateFromJob(success), { candidate_reference: "candidates/634ccadc7d464f8b9a2efe1750dbd5a5/candidates/4fbcae456a5242469ba3f82bded0dcf4", job_id: "job", attempt_id: "attempt", manifest_sha256: null });
  assert.equal(candidateFromJob({ ...success, state: "FAILED" }), null);
  assert.equal(candidateFromJob({ ...success, attempts: [{ ...success.attempts[0], candidate_integrity: "unresolved" }] }), null);
  assert.equal(candidateFromJob({ ...success, attempts: [{ ...success.attempts[0], result: { candidate: { candidate_relative_path: "candidates/4fbcae456a5242469ba3f82bded0dcf4", candidate_execution_id: "4fbcae456a5242469ba3f82bded0dcf4", deployment_authorized: true } } }] }), null);
  assert.equal(candidateFromJob({ ...success, attempts: [{ ...success.attempts[0], result: { candidate: { candidate_relative_path: "candidates/other", candidate_execution_id: "4fbcae456a5242469ba3f82bded0dcf4", deployment_authorized: false } } }] }), null);
  assert.equal(candidateFromJob({ ...success, attempts: [{ ...success.attempts[0], worker_execution_id: "invalid-worker-id" }] }), null);
});

test("management text is escaped before inserting into UI markup", () => {
  assert.equal(escapeManagementText(`<img src=x onerror='x'>`), "&lt;img src=x onerror=&#39;x&#39;&gt;");
});

test("registered model loading requests version details containing integrity and evaluation receipts", () => {
  assert.deepEqual(registryDetailPaths([{ model_id: "cobalt/micro", version_id: "v 1" }]), [
    "/models/versions/cobalt%2Fmicro/v%201",
  ]);
  assert.throws(() => registryDetailPaths([{ model_id: "cobalt" }]), /identity/);
});

test("evaluation receipt retrieval is bound to the exact model, version, and well-formed evaluation ID", () => {
  assert.equal(evaluationReceiptPath("cobalt-micro-model", "v1", "a".repeat(32)), "/evaluations/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa?model_id=cobalt-micro-model&version_id=v1");
  assert.equal(evaluationReceiptPath("cobalt-micro-model", "v1", "../other"), null);
  assert.equal(evaluationReceiptPath("", "v1", "a".repeat(32)), null);
});

test("rollback request uses the current active identity for authorization and stale-state protection", () => {
  assert.deepEqual(rollbackRequest({ active: { model_id: "another-model", version_id: "release-2" } }), {
    model_id: "another-model",
    version_id: "release-2",
    expected_active_model_id: "another-model",
    expected_active_version_id: "release-2",
  });
});

test("activation request carries the current runtime identity for stale-state protection", () => {
  assert.deepEqual(activationRequest("next-model", "v3", { active: { model_id: "current-model", version_id: "v2" } }), {
    model_id: "next-model", version_id: "v3", expected_active_model_id: "current-model", expected_active_version_id: "v2",
  });
  assert.deepEqual(activationRequest("next-model", "v3", { active: null }), {
    model_id: "next-model", version_id: "v3", expected_active_model_id: null, expected_active_version_id: null,
  });
  assert.throws(() => activationRequest("next-model", "v3", { active: { model_id: "current-model" } }), /malformed/);
  assert.throws(() => activationRequest("", "v3", { active: null }), /target model/);
});

test("rollback request fails closed when active identity is missing or malformed", () => {
  for (const status of [{ active: null }, {}, { active: { model_id: "m", version_id: " " } }]) {
    assert.throws(() => rollbackRequest(status), /No current active model identity/);
  }
});

test("rollback submission requires one confirmed request and releases its guard after API failure", async () => {
  const gate = new RollbackSubmissionGate();
  let release;
  let requests = 0;
  const first = gate.submit(async () => {
    requests += 1;
    await new Promise(resolve => { release = resolve; });
    throw new Error("stale active identity");
  });
  assert.deepEqual(await gate.submit(async () => { requests += 1; }), { submitted: false, pending: true });
  assert.equal(requests, 1);
  release();
  await assert.rejects(first, /stale active identity/);
  assert.equal(gate.pending, false);
});

test("training submission ignores concurrent submits and reuses the idempotency key after a transport failure", async () => {
  const keys = ["logical-submit-1", "logical-submit-2"];
  const gate = new TrainingSubmissionGate(() => keys.shift());
  let calls = 0;
  let release;
  const first = gate.submit('{"import_id":"a"}', async key => {
    calls += 1;
    assert.equal(key, "logical-submit-1");
    await new Promise(resolve => { release = resolve; });
    throw new Error("connection lost");
  });
  const duplicate = await gate.submit('{"import_id":"a"}', async () => { calls += 1; });
  assert.deepEqual(duplicate, { submitted: false, pending: true });
  assert.equal(calls, 1);
  release();
  await assert.rejects(first, /connection lost/);

  const retry = await gate.submit('{"import_id":"a"}', async key => {
    calls += 1;
    assert.equal(key, "logical-submit-1");
    return { job_id: "existing-or-created" };
  });
  assert.equal(retry.submitted, true);
  assert.equal(calls, 2);

  const deliberateNextSubmission = await gate.submit('{"import_id":"a"}', async key => key);
  assert.equal(deliberateNextSubmission.result, "logical-submit-2");
});
