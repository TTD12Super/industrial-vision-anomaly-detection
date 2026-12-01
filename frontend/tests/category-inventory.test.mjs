import test from "node:test";
import assert from "node:assert/strict";
import { createCategoryInventory, validateCategoryInventory } from "../src/category-inventory.mjs";

const health = (modelId, categories, ready = true) => ({ ai: { model_id: modelId, categories, ready, category_count: categories.length } });

test("validates dynamic unfamiliar category inventories and preserves backend ordering", async () => {
  for (const count of [1, 2, 3, 15, 16]) {
    const names = Array.from({ length: count }, (_, i) => `widget-${count - i}`);
    const inventory = createCategoryInventory({ getCategories: async () => ({ categories: names }), getHealth: async () => health("model-A", names) });
    const result = await inventory.refresh();
    assert.equal(result.status, "ready");
    assert.deepEqual(result.categories, names);
    assert.equal(result.modelId, "model-A");
  }
});

test("successful empty inventory is distinct from unavailable", async () => {
  const empty = createCategoryInventory({ getCategories: async () => ({ categories: [] }), getHealth: async () => health("empty-model", []) });
  assert.equal((await empty.refresh()).status, "empty");
  const unavailable = createCategoryInventory({ getCategories: async () => { throw new Error("503"); }, getHealth: async () => null });
  assert.equal((await unavailable.refresh()).status, "unavailable");
  assert.deepEqual(unavailable.state.categories, []);
});

test("malformed and duplicate categories are rejected instead of accepted partially", async () => {
  for (const categories of [["ok", "ok"], [""], ["x", null], "not-an-array"]) {
    const inventory = createCategoryInventory({ getCategories: async () => ({ categories }), getHealth: async () => null });
    assert.equal((await inventory.refresh()).status, "unavailable");
    assert.deepEqual(inventory.state.categories, []);
  }
  assert.throws(() => validateCategoryInventory(["x", "x"]), /duplicates/);
});

test("retry after failure recovers with current categories", async () => {
  let fails = false;
  const names = ["custom_part"];
  const inventory = createCategoryInventory({ getCategories: async () => { if (fails) throw new Error("offline"); return { categories: names }; }, getHealth: async () => health("model", names) });
  assert.equal((await inventory.refresh()).status, "ready");
  fails = true;
  assert.equal((await inventory.refresh()).status, "unavailable");
  assert.deepEqual(inventory.state.categories, []);
  fails = false;
  assert.equal((await inventory.refresh()).status, "ready");
  assert.deepEqual(inventory.state.categories, names);
});

test("out-of-order category responses cannot overwrite the newer request", async () => {
  let resolveOld;
  let calls = 0;
  const inventory = createCategoryInventory({
    getCategories: () => ++calls === 1 ? new Promise(resolve => { resolveOld = resolve; }) : Promise.resolve({ categories: ["new-runtime"] }),
    getHealth: async () => health("model-new", ["new-runtime"]),
  });
  const oldRequest = inventory.refresh();
  const newRequest = inventory.refresh();
  assert.equal((await newRequest).status, "ready");
  resolveOld({ categories: ["stale-runtime"] });
  await oldRequest;
  assert.deepEqual(inventory.state.categories, ["new-runtime"]);
});

test("health and category responses changing model identity fail closed", async () => {
  let snapshots = 0;
  const inventory = createCategoryInventory({
    getCategories: async () => ({ categories: ["new-model-category"] }),
    getHealth: async () => ++snapshots === 1 ? health("old-model", ["new-model-category"]) : health("new-model", ["new-model-category"]),
  });
  assert.equal((await inventory.refresh()).status, "unavailable");
  assert.deepEqual(inventory.state.categories, []);
});

test("a stable model change on a later refresh adopts the newly verified inventory", async () => {
  let modelId = "model-A";
  const inventory = createCategoryInventory({ getCategories: async () => ({ categories: [modelId] }), getHealth: async () => health(modelId, [modelId]) });
  await inventory.refresh();
  modelId = "model-B";
  assert.equal((await inventory.refresh()).status, "ready");
  assert.equal(inventory.state.modelId, "model-B");
});
