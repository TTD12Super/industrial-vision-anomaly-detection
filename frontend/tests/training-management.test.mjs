import test from "node:test";
import assert from "node:assert/strict";
import { activationRequest, adminUiMode, candidateFromJob, escapeManagementText, evaluationReceiptPath, importCompletionMessage, managementMarkup, mountTrainingManagement, registryDetailPaths, rollbackRequest, RollbackSubmissionGate, TrainingSubmissionGate, ValidationSubmissionGate, validationFeedback } from "../src/training-management.mjs";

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
    validation_id: "v1", training_eligible: true });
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

  const noReceipt = validationFeedback({ state: "VALIDATED", training_eligible: true, validation_id: "v2" });
  assert.equal(noReceipt.trainingEligible, false);
  assert.match(noReceipt.message, /completed receipt is unavailable/);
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
