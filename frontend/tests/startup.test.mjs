import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

test("mobile close button is hidden except in the open mobile sidebar", async () => {
  const css = await readFile(new URL("../src/styles.css", import.meta.url), "utf8");
  assert.match(css, /\.sidebar \.mobile-nav-close\s*\{\s*display:\s*none;\s*\}/);
  assert.match(css, /@media \(max-width: 760px\)\s*\{[\s\S]*?\.sidebar\.sidebar-open \.mobile-nav-close\s*\{[^}]*display:\s*grid;/);
  assert.doesNotMatch(css, /@media \(min-width: 761px\)\s*\{[^}]*\.mobile-nav-close[^}]*display:\s*grid;/);
});

test("dashboard initializes with readable degraded UI when initial API requests fail", async () => {
  const app = { innerHTML: "" };
  const predictionId = "a12bc34d-5678-4abc-9def-0123456789ab";
  const detection = { prediction_id: predictionId, category: "archived_custom_part", model_id: "model-archive-a", dataset_id: "dataset-archive", anomaly_score: 0.42, processing_time_ms: 18, created_at: "2026-10-31T00:00:00Z", result: { input_url: "/input", heatmap_url: "/heatmap", overlay_url: "/overlay" } };
  const sameCategoryOtherModel = { ...detection, prediction_id: "a12bc34d-5678-4abc-9def-0123456789ac", model_id: "model-archive-b" };
  let listRequests = 0, categoryRequests = 0, healthResponse = null;
  const historyUrls = [];
  const nodes = new Map();
  const listeners = new Map();
  const windowListeners = new Map();
  let mobileViewport = true;
  const reply = (body, status = 200) => ({ ok: status >= 200 && status < 300, status, headers: { get: () => "application/json" }, async json() { return body; } });
  let documentMock;
  const node = key => {
    if (!nodes.has(key)) {
      const classes = new Set(), attributes = {};
      nodes.set(key, { innerHTML: "", className: "", attributes,
        classList: { add: name => classes.add(name), remove: name => classes.delete(name), toggle: (name, force) => force ? classes.add(name) : classes.delete(name), contains: name => classes.has(name) },
        setAttribute(name, value) { attributes[name] = value; }, focus() { documentMock.activeElement = this; }, getClientRects() { return [1]; }, querySelectorAll() { return []; },
      });
    }
    return nodes.get(key);
  };
  globalThis.location = { hash: "" };
  globalThis.history = { replaceState() {} };
  globalThis.localStorage = { getItem() { return null; }, setItem() {} };
  globalThis.window = { addEventListener(type, listener) { windowListeners.set(type, listener); }, matchMedia() { return { matches: mobileViewport }; } };
  documentMock = globalThis.document = {
    querySelector(selector) { return selector === "#app" ? app : node(selector); },
    addEventListener(type, listener) { listeners.set(type, [...(listeners.get(type) || []), listener]); },
    createElement() { return node("created"); },
    body: { append() {} },
  };
  globalThis.fetch = async url => {
    const path = String(url);
    if (path.endsWith("/api/health")) { if (!healthResponse) throw new Error("mock backend unavailable"); return healthResponse; }
    if (path.includes("/api/detections?")) {
      historyUrls.push(path);
      listRequests++;
      return reply(listRequests === 1 ? { items: null, total: 0 } : { items: [detection, sameCategoryOtherModel], total: 2, page: 1, page_size: 10 });
    }
    if (path.endsWith("/api/categories")) {
      categoryRequests++;
      if (categoryRequests === 1) throw new Error("mock backend unavailable");
      return reply({ categories: ["wood", "cable"] });
    }
    if (path === `http://localhost:8000/api/detections/${predictionId}`) return reply(detection);
    throw new Error("mock backend unavailable");
  };

  await import("../src/main.js");
  await new Promise(resolve => setTimeout(resolve, 20));
  assert.match(app.innerHTML, /class="app-shell"/);
  assert.match(app.innerHTML, /class="api-indicator[^\"]*" role="status" aria-live="polite" aria-atomic="true"/);
  assert.doesNotMatch(app.innerHTML, /Loading inspection workspace/);
  assert.match(node("#dashboard-stats").innerHTML, /Category inventory unavailable/);
  assert.doesNotMatch(node("#dashboard-stats").innerHTML, /Fallback catalog|bottle|zipper/);
  assert.doesNotMatch(node("#dashboard-stats").innerHTML, /stat-mark|mark-green/);
  assert.match(node("#dashboard-history").innerHTML, /unexpected response/);
  assert.match(node("#page-content").innerHTML, /Readiness is reported by the System Status health check/);
  assert.doesNotMatch(node("#page-content").innerHTML, /engine-meta.*status-dot/);
  assert.match(node(".api-indicator").innerHTML, /API connection issue/);
  assert.match(node(".api-indicator").innerHTML, /class="status-dot" aria-hidden="true"/);
  assert.match(node(".api-indicator").innerHTML, /class="status-label"/);
  for (const label of ["Dashboard", "Inspect Product", "Inspection History", "Product Categories", "System Status"]) assert.match(app.innerHTML, new RegExp(label));
  assert.match(app.innerHTML, /aria-expanded="false" aria-controls="sidebar"/);
  assert.match(app.innerHTML, /data-action="close-navigation" aria-label="Close navigation menu"/);

  const clickTarget = (element, isNavigationLink = false) => ({ closest: selector => {
    if (selector === "[data-action]" && element.dataset?.action) return element;
    if (isNavigationLink && (selector === ".primary-nav a" || selector === "a[href^='#/']")) return element;
    return null;
  } });
  const menuToggle = node("#menu-toggle");
  menuToggle.dataset = { action: "menu-toggle" };
  const closeButton = { dataset: { action: "close-navigation" }, focus() { documentMock.activeElement = this; }, getClientRects() { return [1]; } };
  const firstLink = node("#sidebar .primary-nav a");
  const lastLink = { focus() { documentMock.activeElement = this; }, getClientRects() { return [1]; } };
  const sidebar = node("#sidebar");
  sidebar.querySelectorAll = () => [closeButton, firstLink, lastLink];
  sidebar.contains = element => [closeButton, firstLink, lastLink].includes(element);
  await listeners.get("click")[0]({ target: clickTarget(menuToggle) });
  assert.equal(node(".app-shell").classList.contains("menu-open"), true);
  assert.equal(node("#sidebar").classList.contains("sidebar-open"), true);
  assert.equal(menuToggle.attributes["aria-expanded"], "true");

  listeners.get("keydown")[0]({ key: "Escape" });
  assert.equal(node("#sidebar").classList.contains("sidebar-open"), false);
  assert.equal(menuToggle.attributes["aria-expanded"], "false");
  assert.equal(documentMock.activeElement, menuToggle);

  await listeners.get("click")[0]({ target: clickTarget(menuToggle) });
  await listeners.get("click")[0]({ target: clickTarget(closeButton) });
  assert.equal(node(".app-shell").classList.contains("menu-open"), false);

  await listeners.get("click")[0]({ target: clickTarget(menuToggle) });
  documentMock.activeElement = lastLink;
  let prevented = false;
  listeners.get("keydown")[0]({ key: "Tab", shiftKey: false, preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(documentMock.activeElement, closeButton);

  const backdrop = { dataset: { action: "close-navigation" } };
  await listeners.get("click")[0]({ target: clickTarget(backdrop) });
  assert.equal(node("#sidebar").classList.contains("sidebar-open"), false);

  await listeners.get("click")[0]({ target: clickTarget(menuToggle) });
  const navLink = { dataset: {} };
  await listeners.get("click")[0]({ target: clickTarget(navLink, true) });
  assert.equal(node(".app-shell").classList.contains("menu-open"), false);

  globalThis.location.hash = "#/inspect";
  windowListeners.get("hashchange")();
  await new Promise(resolve => setTimeout(resolve, 20));
  const inspectMarkup = node("#page-content").innerHTML;
  assert.doesNotMatch(inspectMarkup, /step-count|01\s*<i>\/\s*03/);
  assert.match(inspectMarkup, /classifier identifies its category/);
  assert.doesNotMatch(inspectMarkup, /id="category-select"/);
  assert.match(inspectMarkup, /id="file-input"[^>]*multiple/);
  assert.match(inspectMarkup, /id="analyze-button"/);
  assert.match(inspectMarkup, /Decision interpretation/);

  globalThis.location.hash = "#/history";
  windowListeners.get("hashchange")();
  await new Promise(resolve => setTimeout(resolve, 20));
  const historyMarkup = node("#history-content").innerHTML;
  assert.match(historyMarkup, /A12BC34D/);
  assert.match(historyMarkup, /Archived Custom Part/);
  assert.match(historyMarkup, /model-archive-a/);
  assert.match(historyMarkup, /model-archive-b/);
  assert.doesNotMatch(historyMarkup, /Category unavailable/);
  assert.doesNotMatch(historyMarkup, new RegExp(`<small>${predictionId}</small>`));
  assert.match(historyMarkup, new RegExp(`data-id="${predictionId}"`));
  node("#filter-category").value = "historic & custom part";
  node("#filter-dataset").value = "dataset / archive";
  node("#filter-model").value = "model?version=old";
  await listeners.get("submit")[0]({ target: { id: "history-filters" }, preventDefault() {} });
  const submittedFilters = new URL(historyUrls.at(-1)).searchParams;
  assert.equal(submittedFilters.get("category"), "historic & custom part");
  assert.equal(submittedFilters.get("dataset_id"), "dataset / archive");
  assert.equal(submittedFilters.get("model_id"), "model?version=old");
  await listeners.get("click")[0]({ target: clickTarget({ dataset: { action: "clear-history-filters" } }) });
  const clearedFilters = new URL(historyUrls.at(-1)).searchParams;
  assert.equal(clearedFilters.has("category"), false);
  assert.equal(clearedFilters.has("dataset_id"), false);
  assert.equal(clearedFilters.has("model_id"), false);

  const viewButton = { dataset: { action: "view-detection", id: predictionId } };
  await listeners.get("click")[0]({ target: clickTarget(viewButton) });
  assert.match(node("#modal-root").innerHTML, new RegExp(`<b class="mono">${predictionId}</b>`));

  globalThis.location.hash = "#/categories";
  windowListeners.get("hashchange")();
  await new Promise(resolve => setTimeout(resolve, 20));
  const categoriesMarkup = node("#category-grid").innerHTML;
  assert.match(node("#category-count").textContent, /2 active categories/);
  assert.match(categoriesMarkup, /<h3>Wood<\/h3>/);
  assert.match(categoriesMarkup, /href="#\/inspect" class="category-link"/);
  assert.doesNotMatch(categoriesMarkup, /category-tone-|MVTec AD · 01|Category entry from/);

  const categoryLink = { dataset: { category: "wood" } };
  await listeners.get("click")[0]({ target: clickTarget(categoryLink, true) });
  globalThis.location.hash = "#/inspect";
  windowListeners.get("hashchange")();
  await new Promise(resolve => setTimeout(resolve, 20));
  assert.match(node("#page-content").innerHTML, /classifier identifies its category/);

  healthResponse = reply({ status: "ok", service: "Inspectra API", database: "connected", ai: { status: "ready", ready: true, message: "pipeline ready", categories: ["wood", "cable"] } });
  globalThis.location.hash = "#/status";
  windowListeners.get("hashchange")();
  await new Promise(resolve => setTimeout(resolve, 20));
  assert.match(node("#page-content").innerHTML, /SERVICE HEALTH/);
  assert.match(node("#page-content").innerHTML, /API CONFIGURATION/);
  assert.match(node("#page-content").innerHTML, /MODEL INFORMATION/);
  assert.match(node("#page-content").innerHTML, /Readiness reflects the production artifact set/);
  assert.match(node("#status-grid").innerHTML, /Service is online/);
  assert.match(node("#status-grid").innerHTML, /HTTP 200/);
  assert.match(node("#status-grid").innerHTML, /Database connected/);
  assert.match(node("#page-content").innerHTML, /id="api-config-form"[\s\S]*Save address/);

  healthResponse = reply({ status: "ok", service: "Inspectra API", database: "disconnected", ai: { status: "ready", ready: true, message: "pipeline ready", categories: ["wood", "cable"] } });
  await listeners.get("click")[0]({ target: clickTarget({ dataset: { action: "refresh-status" } }) });
  assert.match(node("#status-grid").innerHTML, /HTTP 200/);
  assert.match(node("#status-grid").innerHTML, /Degraded mode/);

  healthResponse = reply({ status: "degraded", service: "Inspectra API", database: "disconnected", ai: { status: "not_ready", ready: false, message: "pipeline artifacts missing", categories: [] } }, 503);
  await listeners.get("click")[0]({ target: clickTarget({ dataset: { action: "refresh-status" } }) });
  assert.match(node("#status-grid").innerHTML, /Degraded/);
  assert.match(node("#status-grid").innerHTML, /Database connected|Degraded mode/);
  assert.match(node("#status-grid").innerHTML, /Disconnected/);
  assert.match(node("#status-grid").innerHTML, /Decision runtime unavailable/);

  healthResponse = null;
  await listeners.get("click")[0]({ target: clickTarget({ dataset: { action: "refresh-status" } }) });
  assert.match(node("#status-grid").innerHTML, /Could not connect to API/);
  assert.match(node("#status-grid").innerHTML, /Status unavailable/);
  assert.match(node("#status-grid").innerHTML, /Unknown/);

  const shell = node(".app-shell");
  mobileViewport = false;
  windowListeners.get("resize")();
  assert.equal(menuToggle.attributes["aria-label"], "Collapse navigation sidebar");
  assert.equal(menuToggle.attributes["aria-expanded"], "true");
  await listeners.get("click")[0]({ target: clickTarget(menuToggle) });
  assert.equal(shell.classList.contains("sidebar-collapsed"), true);
  assert.equal(menuToggle.attributes["aria-expanded"], "false");
  assert.equal(menuToggle.attributes["aria-label"], "Expand navigation sidebar");

  mobileViewport = true;
  windowListeners.get("resize")();
  assert.equal(shell.classList.contains("sidebar-collapsed"), true);
  assert.equal(shell.classList.contains("menu-open"), false);
  assert.equal(menuToggle.attributes["aria-expanded"], "false");
  await listeners.get("click")[0]({ target: clickTarget(menuToggle) });
  assert.equal(shell.classList.contains("menu-open"), true);
  assert.equal(shell.classList.contains("sidebar-collapsed"), true);

  mobileViewport = false;
  windowListeners.get("resize")();
  assert.equal(shell.classList.contains("menu-open"), false);
  assert.equal(shell.classList.contains("sidebar-open"), false);
  assert.equal(shell.classList.contains("sidebar-collapsed"), true);
  assert.equal(menuToggle.attributes["aria-expanded"], "false");

  await listeners.get("click")[0]({ target: clickTarget(menuToggle) });
  assert.equal(shell.classList.contains("sidebar-collapsed"), false);
  assert.equal(menuToggle.attributes["aria-expanded"], "true");
});
