import test from "node:test";
import assert from "node:assert/strict";
import { addBatchFiles, processBatch, removeBatchItem } from "../src/batch.mjs";

const image = (name, overrides = {}) => ({ name, type: "image/png", size: 100, lastModified: 1, ...overrides });
const urls = file => `blob:${file.name}`;

test("accepts one image and keeps it available for the existing single-image path", () => {
  const { items, rejected } = addBatchFiles([], [image("one.png")], urls);
  assert.equal(items.length, 1);
  assert.equal(items[0].status, "waiting");
  assert.deepEqual(rejected, []);
});

test("accepts two images as a batch and retains each selected item", () => {
  const { items, rejected } = addBatchFiles([], [image("one.png"), image("two.png", { lastModified: 2 })], urls);
  assert.deepEqual(items.map(item => item.file.name), ["one.png", "two.png"]);
  assert.deepEqual(rejected, []);
});

test("accepts 10 images, rejects excess explicitly, and rejects unsupported files", () => {
  const first = addBatchFiles([], Array.from({ length: 10 }, (_, i) => image(`${i}.png`)), urls);
  assert.equal(first.items.length, 10);
  const second = addBatchFiles(first.items, [image("eleventh.png"), image("bad.gif", { type: "image/gif" })], urls);
  assert.equal(second.items.length, 10);
  assert.match(second.rejected[0].reason, /limit is 10/);
  assert.match(second.rejected[1].reason, /JPG, PNG or WEBP/);
});

test("rejects oversized and empty images using current upload limits", () => {
  const result = addBatchFiles([], [image("large.png", { size: 10 * 1024 * 1024 + 1 }), image("empty.png", { size: 0 })], urls);
  assert.equal(result.items.length, 0);
  assert.match(result.rejected[0].reason, /10 MB/);
  assert.match(result.rejected[1].reason, /empty/);
});

test("uses the backend-configured per-image limit when supplied", () => {
  const result = addBatchFiles([], [image("within.png", { size: 900_000 }), image("over.png", { size: 1_100_000 })], urls, 1_000_000);
  assert.deepEqual(result.items.map(item => item.file.name), ["within.png"]);
  assert.match(result.rejected[0].reason, /1 MB/);
});

test("rejects duplicates and removes one selected item", () => {
  const file = image("same.png");
  const first = addBatchFiles([], [file], urls);
  const duplicate = addBatchFiles(first.items, [file], urls);
  assert.equal(duplicate.items.length, 1);
  assert.match(duplicate.rejected[0].reason, /already in the selection/);
  const removed = removeBatchItem(duplicate.items, 0);
  assert.equal(removed.items.length, 0);
  assert.equal(removed.removed.file, file);
});

test("continues after one failed request and records independent results", async () => {
  const { items } = addBatchFiles([], [image("ok.png"), image("fail.png"), image("ok2.png")], urls);
  const calls = [];
  await processBatch(items, async file => {
    calls.push(file.name);
    if (file.name === "fail.png") throw new Error("mock failure");
    return { prediction_id: file.name, anomaly_score: 0.25, processing_time_ms: 4, result: {} };
  }, () => {});
  assert.deepEqual(calls, ["ok.png", "fail.png", "ok2.png"]);
  assert.deepEqual(items.map(item => item.status), ["completed", "failed", "completed"]);
  assert.equal(items[1].error, "mock failure");
  assert.equal(items[0].result.prediction_id, "ok.png");
});

test("batch inference stays sequential with one request in flight", async () => {
  const { items } = addBatchFiles([], [image("a.png"), image("b.png"), image("c.png")], urls);
  let active = 0;
  let peak = 0;
  await processBatch(items, async file => {
    active++;
    peak = Math.max(peak, active);
    await new Promise(resolve => setTimeout(resolve, 2));
    active--;
    return { prediction_id: file.name };
  }, () => {});
  assert.equal(peak, 1);
  assert.deepEqual(items.map(item => item.status), ["completed", "completed", "completed"]);
});

test("mixed GOOD and DEFECT batch results retain independent outcomes and progress", async () => {
  const { items } = addBatchFiles([], [image("good.png"), image("defect.png", { lastModified: 2 })], urls);
  const updates = [];
  await processBatch(items, async file => ({
    status: "completed", decision: file.name.startsWith("good") ? "GOOD" : "DEFECT",
    prediction_id: file.name,
  }), item => updates.push(`${item.file.name}:${item.status}`));
  assert.deepEqual(items.map(item => item.result.decision), ["GOOD", "DEFECT"]);
  assert.deepEqual(items.map(item => item.result.prediction_id), ["good.png", "defect.png"]);
  assert.deepEqual(updates, ["good.png:processing", "good.png:completed", "defect.png:processing", "defect.png:completed"]);
});

test("lifecycle admission rejection stops later submissions and marks them not submitted", async () => {
  const { items } = addBatchFiles([], [image("a.png"), image("b.png"), image("c.png")], urls);
  const calls = [];
  const error = Object.assign(new Error("closing"), {
    status: 503,
    body: { detail: "Inspectra is closing for its approved maintenance window." },
  });
  await processBatch(items, async file => {
    calls.push(file.name);
    throw error;
  }, () => {});
  assert.deepEqual(calls, ["a.png"]);
  assert.deepEqual(items.map(item => item.status), ["failed", "not_submitted", "not_submitted"]);
});

test("marks every image failed if every mocked request fails", async () => {
  const { items } = addBatchFiles([], [image("a.png"), image("b.png")], urls);
  await processBatch(items, async () => { throw new Error("offline"); }, () => {});
  assert.deepEqual(items.map(item => item.status), ["failed", "failed"]);
});

test("allows a second batch after the first has finished", async () => {
  const { items } = addBatchFiles([], [image("again.png")], urls);
  let calls = 0;
  const analyze = async () => ({ prediction_id: String(++calls), anomaly_score: 0.1, result: {} });
  await processBatch(items, analyze, () => {});
  items[0].status = "waiting";
  items[0].result = null;
  await processBatch(items, analyze, () => {});
  assert.equal(calls, 2);
  assert.equal(items[0].status, "completed");
});

test("stops updating when the batch is no longer current", async () => {
  const { items } = addBatchFiles([], [image("a.png"), image("b.png")], urls);
  let current = true;
  let calls = 0;
  await processBatch(items, async () => { calls++; current = false; return {}; }, () => {}, () => current);
  assert.equal(calls, 1);
  assert.deepEqual(items.map(item => item.status), ["completed", "waiting"]);
});

test("records unknown classification as a handled outcome without an anomaly score", async () => {
  const { items } = addBatchFiles([], [image("unknown.png")], urls);
  await processBatch(items, async () => ({ status: "unknown_product_category", reason: "low confidence" }), () => {});
  assert.equal(items[0].status, "unknown");
  assert.equal(items[0].result.reason, "low confidence");
});
