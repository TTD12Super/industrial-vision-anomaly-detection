import test from "node:test";
import assert from "node:assert/strict";
import { escapeManagementText, managementMarkup, registryDetailPaths, rollbackRequest, RollbackSubmissionGate, TrainingSubmissionGate } from "../src/training-management.mjs";

test("management markup exposes the controlled workflow without embedding credentials", () => {
  const html = managementMarkup();
  for (const id of ["management-auth", "management-import", "management-job", "management-evaluation", "management-activation"]) {
    assert.ok(html.includes(id));
  }
  assert.match(html, /not written to browser storage/i);
  assert.doesNotMatch(html, /localStorage\.setItem|Authorization\s*:\s*["']Bearer/i);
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

test("rollback request uses the current active identity for authorization and stale-state protection", () => {
  assert.deepEqual(rollbackRequest({ active: { model_id: "another-model", version_id: "release-2" } }), {
    model_id: "another-model",
    version_id: "release-2",
    expected_active_model_id: "another-model",
    expected_active_version_id: "release-2",
  });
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
