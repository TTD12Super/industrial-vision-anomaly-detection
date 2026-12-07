import { absoluteUrl, analyzeImage, deleteDetection, getApiBase, getCategories, getDetection, getDetections, getHealth, isApiBaseAutomatic, saveApiBase } from "./api.js";
import { addBatchFiles, processBatch, removeBatchItem } from "./batch.mjs";
import { renderLocalizationNote, renderResultArtifacts } from "./localization.js";
import { createCategoryInventory } from "./category-inventory.mjs";
import { confidenceLabel, formatScore, modeLabel, renderProvenance, safeMetadata } from "./presentation.mjs";
import { clearAdminCredential, getAdminCredential, mountTrainingManagement } from "./training-management.mjs";
const NAV = [
  ["inspect", "New inspection", "scan"], ["history", "Inspection history", "clock"],
  ["datasets", "Datasets", "boxes"], ["training", "Training", "settings"],
  ["models", "Models", "grid"], ["settings", "Settings", "pulse"],
];
const PAGE_META = {
  dashboard: ["Overview", "Inspection dashboard"], inspect: ["Inspect", "New inspection"],
  history: ["Records", "Inspection history"], categories: ["Runtime", "Categories"], status: ["Settings", "System status"], training: ["Workspace", "Training"],
  datasets: ["Workspace", "Datasets"], models: ["Workspace", "Models"], settings: ["Workspace", "Settings"],
};
const ICONS = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.3"/><rect x="14" y="3" width="7" height="7" rx="1.3"/><rect x="3" y="14" width="7" height="7" rx="1.3"/><rect x="14" y="14" width="7" height="7" rx="1.3"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  scan: '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><path d="M7 12h10M12 7v10"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>',
  boxes: '<path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5M3 16l9 5 9-5M12 13v8"/>',
  pulse: '<path d="M3 12h4l2.5-7 5 14 2.5-7h4"/>',
  search: '<circle cx="10.8" cy="10.8" r="6.8"/><path d="m16 16 4.5 4.5"/>',
  arrow: '<path d="M5 12h14m-6-6 6 6-6 6"/>',
  upload: '<path d="M12 16V4m-5 5 5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
  image: '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9" r="1.5"/><path d="m21 15-5-5L5 20"/>',
  trash: '<path d="M4 7h16m-10 4v6m4-6v6M5 7l1 14h12l1-14M9 7V4h6v3"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  refresh: '<path d="M20 7v5h-5M4 17v-5h5"/><path d="M5.5 9a7 7 0 0 1 11.9-2L20 12M4 12l2.6 5a7 7 0 0 0 11.9-2"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  warning: '<path d="M10.3 4.3 2.8 17.2A2 2 0 0 0 4.5 20h15a2 2 0 0 0 1.7-2.8L13.7 4.3a2 2 0 0 0-3.4 0Z"/><path d="M12 9v4m0 3h.01"/>',
  chevron: '<path d="m9 18 6-6-6-6"/>',
  settings: '<circle cx="12" cy="12" r="3"/><path d="m19.4 15 .1.1 1.1.9-1.3 2.2-1.4-.5a7.9 7.9 0 0 1-1.6.9l-.3 1.5h-2.6l-.3-1.5a7.9 7.9 0 0 1-1.6-.9l-1.4.5-1.3-2.2 1.1-.9a7.4 7.4 0 0 1 0-1.8l-1.1-.9 1.3-2.2 1.4.5a7.9 7.9 0 0 1 1.6-.9l.3-1.5h2.6l.3 1.5a7.9 7.9 0 0 1 1.6.9l1.4-.5 1.3 2.2-1.1.9a7.4 7.4 0 0 1 0 1.8Z"/>',
};

const state = {
  route: location.hash.replace(/^#\/?/, "") || "dashboard", categories: [], categoryStatus: "loading", categoryModelId: null,
  file: null, previewUrl: "", selectedFiles: [], rejectedFiles: [], batchRunId: 0, analysis: null, submitting: false,
  historyPage: 1, history: null, historyError: "", filterCategory: "", filterDatasetId: "", filterModelId: "", minScore: "", maxScore: "", sortOrder: "desc",
  health: null, healthLoading: false, modal: null, modalOpener: null, mobileMenuOpen: false, desktopSidebarCollapsed: false, apiNotice: "",
};
const app = document.querySelector("#app");
const categoryInventory = createCategoryInventory({ getCategories, getHealth });
let managementCleanup = null;

function icon(name, size = 20) { return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ICONS.grid}</svg>`; }
function esc(value) { return String(value ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function titleCase(value) { return String(value || "").replaceAll("_", " ").replace(/\b\w/g, c => c.toUpperCase()); }
function score(value) { return formatScore(value); }
function dateTime(value) { const date = new Date(value); return Number.isNaN(date.getTime()) ? "—" : new Intl.DateTimeFormat("en", { dateStyle: "medium", timeStyle: "short" }).format(date); }
function duration(value) { return typeof value === "number" && Number.isFinite(value) ? `${value.toLocaleString()} ms` : "Not available"; }
function preferredTheme() { try { return localStorage.getItem("inspectraTheme") || "system"; } catch { return "system"; } }
function activeMeta() { return PAGE_META[state.route] || PAGE_META.dashboard; }
function navLink([route, label, glyph]) { return `<a class="nav-link ${state.route === route ? "active" : ""}" href="#/${route}" aria-label="${label}" title="${label}" ${state.route === route ? 'aria-current="page"' : ""}><span class="nav-icon">${icon(glyph, 18)}</span><span>${label}</span>${state.route === route ? '<span class="nav-active-dot"></span>' : ""}</a>`; }
function isMobileViewport() { return window.matchMedia?.("(max-width: 760px)").matches ?? false; }
function syncNavigationToggle() {
  const mobile = isMobileViewport();
  const expanded = mobile ? state.mobileMenuOpen : !state.desktopSidebarCollapsed;
  const toggle = document.querySelector("#menu-toggle");
  toggle?.setAttribute?.("aria-expanded", String(expanded));
  toggle?.setAttribute?.("aria-label", mobile ? (expanded ? "Close navigation menu" : "Open navigation menu") : (expanded ? "Collapse navigation sidebar" : "Expand navigation sidebar"));
}

function shell(content) {
  const [eyebrow, heading] = activeMeta();
  app.innerHTML = `<div class="app-shell${state.mobileMenuOpen ? " menu-open" : ""}${state.desktopSidebarCollapsed ? " sidebar-collapsed" : ""}">
    <aside class="sidebar${state.mobileMenuOpen ? " sidebar-open" : ""}" id="sidebar" aria-label="Site navigation">
      <button class="mobile-nav-close icon-button" type="button" data-action="close-navigation" aria-label="Close navigation menu">${icon("close")}</button>
      <a href="#/inspect" class="brand"><span class="brand-mark">I</span><span class="brand-copy"><b>INSPECTRA</b><small>VISION SYSTEMS</small></span></a>
      <div class="workspace-label">WORKSPACE</div><nav class="primary-nav" aria-label="Main navigation">${NAV.map(navLink).join("")}</nav>
      <section class="sidebar-recents" aria-label="Recent inspections"><div class="workspace-label">RECENT</div><div id="sidebar-recents"><span class="sidebar-recent-empty">Loading recent inspections…</span></div></section>
      <div class="sidebar-bottom"><div class="sidebar-model"><div><b>Active runtime</b><small id="active-runtime-label">${esc(state.health?.data?.ai?.active_model_version?.model_id || state.health?.data?.ai?.model_id || "Frozen baseline / unknown")}</small></div></div><div class="sidebar-foot">${state.health?.online ? "Connected to local API" : "API status unavailable"}</div></div>
    </aside><button class="nav-backdrop" type="button" data-action="close-navigation" aria-label="Close navigation menu" tabindex="-1" aria-hidden="true"></button>
    <div class="main-column"><header class="topbar"><button class="mobile-menu icon-button" id="menu-toggle" data-action="menu-toggle" type="button" aria-label="${isMobileViewport() ? (state.mobileMenuOpen ? "Close navigation menu" : "Open navigation menu") : (state.desktopSidebarCollapsed ? "Expand navigation sidebar" : "Collapse navigation sidebar")}" aria-expanded="${isMobileViewport() ? state.mobileMenuOpen : !state.desktopSidebarCollapsed}" aria-controls="sidebar">${icon("menu")}</button><div class="breadcrumb"><span>${eyebrow}</span>${icon("chevron", 14)}<b>${heading}</b></div><div class="topbar-right"><div class="api-indicator ${state.health?.online ? "is-online" : state.health ? "is-offline" : ""}" role="status" aria-live="polite" aria-atomic="true"><span class="status-dot" aria-hidden="true"></span><span class="status-label">${healthLabel(state.health)}</span></div><button class="avatar" title="Industrial Vision workspace">IV</button></div></header>
    <main class="page-content" id="page-content">${content}</main><footer class="app-footer"><span>INDUSTRIAL VISION ANOMALY DETECTION</span><span>Automatic product routing · Calibrated image decision</span></footer></div>
    <div id="modal-root"></div>
  </div>`;
}

function setMobileMenu(open, restoreFocus = true) {
  state.mobileMenuOpen = open;
  document.querySelector(".app-shell")?.classList.toggle("menu-open", open);
  document.querySelector("#sidebar")?.classList.toggle("sidebar-open", open);
  const toggle = document.querySelector("#menu-toggle");
  syncNavigationToggle();
  if (open) document.querySelector("#sidebar .primary-nav a")?.focus();
  else if (restoreFocus) toggle?.focus();
}

function setDesktopSidebarCollapsed(collapsed) {
  state.desktopSidebarCollapsed = collapsed;
  document.querySelector(".app-shell")?.classList.toggle("sidebar-collapsed", collapsed);
  syncNavigationToggle();
}

function errorPanel(message, retry = "") { return `<div class="inline-alert error-alert" role="alert">${icon("warning", 18)}<span>${esc(message)}</span>${retry ? `<button class="text-button" data-action="${retry}">Try again</button>` : ""}</div>`; }
function loadingBlock(label = "Loading live data…") { return `<div class="loading-block"><span class="spinner"></span><span>${esc(label)}</span></div>`; }
function emptyBlock(title, text, action = "") { return `<div class="empty-state"><span class="empty-icon">${icon("image", 22)}</span><b>${esc(title)}</b><p>${esc(text)}</p>${action}</div>`; }
function statCard(label, value, helper, glyph, statusBadge = "") { return `<article class="stat-card"><div class="stat-top"><span>${esc(label)}</span><span class="stat-icon">${icon(glyph, 18)}</span></div><div class="stat-value">${esc(value)}</div><div class="stat-helper"><span>${esc(helper)}</span>${statusBadge}</div></article>`; }
function healthBadge(health) {
  if (!health) return '<span class="badge badge-neutral">Not checked</span>';
  if (!health.online) return `<span class="badge ${health.errorType === "configuration" ? "badge-danger" : "badge-warning"}">${health.errorType === "configuration" ? "Invalid API URL" : health.errorType === "http" ? "Health check failed" : "Connection issue"}</span>`;
  const status = health.data?.status;
  return status === "ok" ? '<span class="badge badge-success">Online</span>' : '<span class="badge badge-warning">Degraded</span>';
}
function healthLabel(health) {
  if (!health) return "Checking API";
  if (health.online) return health.data?.status === "ok" ? "System ready" : "System degraded";
  if (health.errorType === "configuration") return "Invalid API URL";
  return health.errorType === "http" ? "API health check failed" : "API connection issue";
}

async function readHealth() {
  try { state.health = { online: true, data: await getHealth() }; }
  catch (error) {
    const degraded = error.status === 503 && error.body?.status === "degraded" && typeof error.body.service === "string" && typeof error.body.database === "string";
    state.health = degraded
      ? { online: true, data: error.body, error: error.message }
      : { online: false, error: error.message, errorType: error.kind || (error.status ? "http" : "network") };
  }
}
async function readCategories() {
  const result = await categoryInventory.refresh();
  state.categories = result.status === "ready" ? result.categories : [];
  state.categoryStatus = result.status;
  state.categoryModelId = result.modelId || null;
  return result;
}

async function refreshRecentSidebar() {
  const target = document.querySelector("#sidebar-recents");
  if (!target) return;
  try {
    const data = await getDetections({ page: 1, pageSize: 4 });
    if (!target.isConnected) return;
    target.innerHTML = data.items.length ? data.items.map(item => `<button class="sidebar-recent" type="button" data-action="view-detection" data-id="${esc(item.prediction_id)}"><span class="sidebar-recent-dot ${item.decision === "DEFECT" ? "defect" : ""}"></span><span><b>${esc(titleCase(item.category))}</b><small>${esc(item.decision || "Historical record")} · ${esc(dateTime(item.created_at))}</small></span></button>`).join("") : '<span class="sidebar-recent-empty">No saved inspections</span>';
  } catch { if (target.isConnected) target.textContent = "Recent history unavailable"; }
}

function categoryInventoryState() {
  if (state.categoryStatus === "loading") return "Loading active categories…";
  if (state.categoryStatus === "ready") return `${state.categories.length} active categories${safeMetadata(state.categoryModelId) ? ` · model ${state.categoryModelId.slice(0, 12)}${state.categoryModelId.length > 12 ? "…" : ""}` : ""}`;
  if (state.categoryStatus === "empty") return "No active categories";
  return "Category inventory unavailable";
}

function renderCategoryPageState() {
  const grid = document.querySelector("#category-grid");
  if (!grid) return;
  const count = document.querySelector("#category-count");
  if (count) count.textContent = categoryInventoryState();
  if (state.categoryStatus === "loading") { grid.innerHTML = loadingBlock("Loading active categories from backend…"); return; }
  if (state.categoryStatus === "empty") { grid.innerHTML = emptyBlock("No active categories", "The backend confirmed that the active runtime has no categories."); return; }
  if (state.categoryStatus === "unavailable") { grid.innerHTML = errorPanel("The active category inventory is unavailable. Retry after checking the backend and model readiness.", "categories-retry"); return; }
  grid.innerHTML = state.categories.map(category => `<article class="category-card"><div class="category-card-body"><h3>${esc(titleCase(category))}</h3><a href="#/inspect" class="category-link">Inspect product ${icon("arrow", 14)}</a></div></article>`).join("");
}


function historyCategoryLabel(item) { return esc(titleCase(item?.category)); }
function historyPreview(item) {
  const url = absoluteUrl(item?.result?.input_url);
  return url
    ? `<img class="history-thumb" src="${esc(url)}" alt="" data-image-fallback="Preview unavailable" />`
    : `<span class="id-mark" role="img" aria-label="Preview unavailable">${icon("scan", 15)}</span>`;
}

function detectionRows(items, compact = false, showFullIdentifier = true) {
  if (!items?.length) return emptyBlock("No inspections yet", "Your saved inspection records will appear here after the first analysis.", '<a class="button button-primary button-small" href="#/inspect">Inspect a product</a>');
  return `<div class="table-wrap"><table><thead><tr><th>INSPECTION</th><th>PRODUCT CATEGORY</th><th>DECISION</th><th>ANOMALY SCORE</th><th>PROCESS TIME</th><th>DATE</th><th></th></tr></thead><tbody>${items.map(item => `<tr>
    <td><div class="inspection-id">${historyPreview(item)}<span><b>${esc(item.prediction_id.slice(0, 8).toUpperCase())}</b>${showFullIdentifier ? `<small>${esc(item.prediction_id)}</small>` : ""}</span></div></td>
    <td><span class="category-chip">${historyCategoryLabel(item)}</span></td><td>${item.decision ? `<span class="badge ${item.decision === "DEFECT" ? "badge-danger" : "badge-success"}">${esc(item.decision)}</span>` : '<span class="muted">Legacy record</span>'}</td><td><span class="score-number">${score(item.anomaly_score)}</span></td><td>${Number(item.processing_time_ms || 0).toLocaleString()} <span class="muted">ms</span></td><td>${esc(dateTime(item.created_at))}</td>
    <td><button class="row-action" data-action="view-detection" data-id="${esc(item.prediction_id)}" aria-label="${showFullIdentifier ? "View inspection details" : `View inspection ${esc(item.prediction_id.slice(0, 8))} details`}">${icon("chevron", 17)}</button></td>
  </tr>`).join("")}</tbody></table></div>`;
}

async function renderDashboard(container) {
  container.innerHTML = `<section class="welcome-row"><div><div class="eyebrow"><span class="eyebrow-line"></span>INSPECTION OVERVIEW</div><h1>Inspection activity</h1><p>Review saved inspection results or begin a new product inspection.</p></div><a class="button button-primary" href="#/inspect">${icon("scan", 17)} Inspect a product ${icon("arrow", 16)}</a></section>
    <section class="stats-grid" id="dashboard-stats">${loadingBlock("Fetching live metrics…")}</section>
    <section class="panel recent-panel"><div class="panel-heading"><div><span class="eyebrow">LATEST ACTIVITY</span><h2>Recent inspections</h2></div><a class="text-link" href="#/history">View all inspections ${icon("arrow", 15)}</a></div><div id="dashboard-history">${loadingBlock()}</div></section>
    <section class="dashboard-bottom"><article class="engine-card"><div class="engine-copy"><span class="eyebrow">SCORING ENGINE</span><h3>Active classifier + decision runtime</h3><p>The backend-reported runtime identifies or assigns a category, then applies its configured anomaly decision method. Optional localization is reported separately.</p><small>Readiness is reported by the System Status health check.</small></div></article><article class="quick-card"><span class="quick-icon">${icon("upload", 20)}</span><b>Ready for an inspection?</b><p>Upload an image for automatic category routing and anomaly scoring.</p><a href="#/inspect" class="text-link">Start inspection ${icon("arrow", 15)}</a></article></section>`;
  const [healthResult, categoriesResult, historyResult] = await Promise.allSettled([readHealth(), readCategories(), getDetections({ page: 1, pageSize: 5 })]);
  if (healthResult.status === "fulfilled") {} else state.health = { online: false, error: "Health request failed." };
  if (categoriesResult.status === "rejected") { state.categories = []; state.categoryStatus = "unavailable"; }
  const stats = document.querySelector("#dashboard-stats");
  if (stats) {
    const history = historyResult.status === "fulfilled" ? historyResult.value : null;
    const categoryCount = state.categoryStatus === "ready" ? String(state.categories.length) : state.categoryStatus === "empty" ? "0" : state.categoryStatus === "loading" ? "…" : "Unavailable";
    stats.innerHTML = `<div class="stat-grid-inner">${statCard("TOTAL INSPECTIONS", history ? Number(history.total).toLocaleString() : "—", history ? "Saved inspection records" : "History unavailable", "scan")}${statCard("PRODUCT CATEGORIES", categoryCount, categoryInventoryState(), "boxes")}${statCard("RECENT ACTIVITY", history ? history.items.length : "—", history ? "Records on this page" : "History unavailable", "clock")}${statCard("BACKEND STATUS", state.health?.online ? state.health.data?.status || "Reachable" : state.health?.errorType === "configuration" ? "Invalid API URL" : state.health?.errorType === "http" ? "API error" : "Connection issue", state.health?.data?.database ? `MongoDB ${state.health.data.database}` : "Health detail unavailable", "pulse", healthBadge(state.health))}</div>`;
  }
  const recent = document.querySelector("#dashboard-history");
  if (recent) recent.innerHTML = historyResult.status === "fulfilled" ? detectionRows(historyResult.value.items, true) : errorPanel(historyResult.reason.message || "Inspection history is unavailable.");
  renderShellStatus();
}

function renderShellStatus() {
  const el = document.querySelector(".api-indicator");
  if (!el || !state.health) return;
  el.className = `api-indicator ${state.health.online ? "is-online" : "is-offline"}`;
  el.innerHTML = `<span class="status-dot" aria-hidden="true"></span><span class="status-label">${healthLabel(state.health)}</span>`;
  const sidebarStatus = document.querySelector(".sidebar-foot");
  if (sidebarStatus) sidebarStatus.textContent = state.health.online ? "Connected to local API" : "API status unavailable";
  const runtime = document.querySelector("#active-runtime-label");
  if (runtime && state.health.online) {
    const data = state.health.data?.ai;
    runtime.textContent = data?.active_model_version?.model_id
      || (data?.runtime_profile === "frozen_upgrade1" ? "Frozen MVTec baseline" : data?.model_id || "Runtime identity unavailable");
  }
}

async function renderInspect(container) {
  container.innerHTML = `<section class="page-intro"><div><div class="eyebrow"><span class="eyebrow-line"></span>IMAGE INSPECTION</div><h1>What would you like to inspect?</h1><p>Choose one product image. Inspectra identifies its category automatically and applies the active runtime's anomaly decision.</p></div></section>
  <div class="inspect-layout"><section class="panel inspect-form-panel"><div class="panel-heading compact-heading"><div><span class="eyebrow">NEW INSPECTION</span><h2>Analysis input</h2></div></div>
    <div class="field-label upload-label">Product image <span class="required">*</span></div><div class="dropzone" id="dropzone"><input type="file" id="file-input" accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp" aria-label="Choose one product image" hidden /><span class="upload-illustration">${icon("upload", 23)}</span><b>Drop one image here</b><span class="drop-copy">or <button class="browse-button" type="button" data-action="browse-file">browse files</button></span><small id="inspection-upload-limit">JPG, PNG or WEBP · checking configured file-size limit</small></div><div id="file-feedback"></div>
    <button class="button button-primary analyze-button" id="analyze-button" data-action="analyze" disabled>${icon("scan", 17)} Inspect image ${icon("arrow", 16)}</button><p class="privacy-note">Images are processed by the configured local inspection service. Successful results are saved to history.</p>
  </section><section class="preview-column"><div class="panel preview-panel"><div class="panel-heading compact-heading"><div><span class="eyebrow">IMAGE PREVIEW</span><h2>Input image</h2></div><span class="preview-tag">BEFORE ANALYSIS</span></div><div class="preview-stage" id="preview-stage">${emptyBlock("Image preview", "Choose an image file to preview it here before analysis.")}</div><div class="preview-caption"><span>${icon("image", 15)} Original image</span><span id="preview-dimensions">—</span></div></div><div class="score-explainer"><div><b>Decision interpretation</b><p>The system shows the classifier confidence, continuous anomaly score and category threshold used for the GOOD/DEFECT decision.</p></div></div></section></div>
  <section id="analysis-result" class="analysis-result" aria-live="polite"></section>`;
  renderSelectedFiles();
  if (state.selectedFiles.length > 1 && state.selectedFiles.some(item => item.status !== "waiting")) renderBatchResults();
  await readHealth();
  const limit = state.health?.data?.upload_max_bytes;
  const hint = document.querySelector("#inspection-upload-limit");
  if (hint) hint.textContent = `JPG, PNG or WEBP${Number.isInteger(limit) ? ` · maximum ${(limit / 1024 / 1024).toLocaleString(undefined, { maximumFractionDigits: 1 })} MiB` : " · configured size limit enforced by the backend"}`;
  renderShellStatus();
}

function renderSelectedFiles() {
  const stage = document.querySelector("#preview-stage");
  const feedback = document.querySelector("#file-feedback");
  const dimensions = document.querySelector("#preview-dimensions");
  const button = document.querySelector("#analyze-button");
  const input = document.querySelector("#file-input");
  const browse = document.querySelector('[data-action="browse-file"]');
  if (input) input.disabled = state.submitting;
  if (browse) browse.disabled = state.submitting;
  const files = state.selectedFiles;
  if (stage) stage.innerHTML = files.length ? `<div class="batch-preview-grid"><figure><img src="${esc(files[0].url)}" alt="Preview of ${esc(files[0].file.name)}" data-image-fallback="Preview unavailable" /><figcaption>${esc(files[0].file.name)}</figcaption></figure></div>` : emptyBlock("Image preview", "Choose one image to preview it here before inspection.");
  if (stage) bindImageFallbacks(stage);
  if (dimensions) dimensions.textContent = files.length ? "1 image selected" : "—";
  if (feedback) feedback.innerHTML = `${files.slice(0, 1).map((item, index) => `<div class="batch-file ${item.status === "failed" ? "batch-file-failed" : ""}"><img src="${esc(item.url)}" alt="" data-image-fallback="" /><span class="file-name"><b>${esc(item.file.name)}</b><small>${(item.file.size / 1024 / 1024).toFixed(2)} MB · ${item.status === "waiting" ? "Ready to inspect" : item.status === "processing" ? "Processing" : item.status === "completed" ? "Completed" : "Failed"}</small></span>${item.status === "completed" && item.result?.prediction_id ? `<a class="text-link" href="#/history" title="Inspection ${esc(item.result.prediction_id)}">History</a>` : ""}<button class="icon-button subtle" data-action="remove-file" data-index="${index}" aria-label="Remove ${esc(item.file.name)}" ${state.submitting ? "disabled" : ""}>${icon("close", 17)}</button></div>`).join("")}${state.rejectedFiles.map(item => `<div class="batch-rejected" role="alert"><b>${esc(item.name)}</b><span>${esc(item.reason)}</span></div>`).join("")}${files.length ? `<button class="text-button batch-clear" data-action="clear-file" ${state.submitting ? "disabled" : ""}>Remove selected image</button>` : ""}`;
  if (button) {
    button.disabled = !files.length || state.submitting;
    button.innerHTML = state.submitting ? '<span class="spinner spinner-light"></span> Inspecting image…' : `${icon("scan", 17)} Inspect image ${icon("arrow", 16)}`;
  }
}

function showPreview(file, url) {
  const stage = document.querySelector("#preview-stage");
  if (!stage) return;
  stage.innerHTML = `<img src="${esc(url)}" alt="Selected product image preview" class="selected-preview" data-image-fallback="Input image unavailable" />`;
  bindImageFallbacks(stage);
  const img = stage.querySelector("img");
  img.onload = () => { const label = document.querySelector("#preview-dimensions"); if (label) label.textContent = `${img.naturalWidth} × ${img.naturalHeight} px`; };
  const feedback = document.querySelector("#file-feedback");
  if (feedback) feedback.innerHTML = `<div class="file-summary"><span class="file-type">${icon("image", 16)}</span><span class="file-name"><b>${esc(file.name)}</b><small>${(file.size / 1024 / 1024).toFixed(2)} MB</small></span><button class="icon-button subtle" data-action="clear-file" aria-label="Remove selected image">${icon("close", 17)}</button></div>`;
  const button = document.querySelector("#analyze-button");
  if (button) button.disabled = !state.selectedFiles.length || state.submitting;
}

function bindImageFallbacks(container) {
  container.querySelectorAll("img[data-image-fallback]").forEach(image => {
    image.addEventListener("error", () => {
      const fallback = document.createElement("div");
      fallback.className = "image-unavailable";
      fallback.setAttribute("role", "status");
      fallback.textContent = image.dataset.imageFallback;
      image.replaceWith(fallback);
    }, { once: true });
  });
}

function displayAnalysis(result) {
  const target = document.querySelector("#analysis-result");
  if (!target) return;
  if (result.status === "unknown_product_category") {
    const unknownConfidence = Number.isFinite(result.classification_confidence) ? `${(result.classification_confidence * 100).toFixed(1)}%` : result.classifier_mode === "single_category" || result.assigned_category ? "Not applicable" : "Unavailable";
    target.innerHTML = `<section class="panel result-panel"><div class="panel-heading"><div><span class="eyebrow">IDENTIFICATION INCOMPLETE</span><h2>Product category is unknown</h2></div><span class="badge badge-warning">Not routed</span></div><p>The classifier did not meet its configured confidence requirement, so anomaly scoring was not run and no history record was created.</p><div class="result-meta"><div><span>Classifier prediction</span><b>${esc(result.predicted_category ? titleCase(result.predicted_category) : "Unavailable")}</b></div><div><span>Assigned category</span><b>${esc(result.assigned_category ? titleCase(result.assigned_category) : "Unavailable")}</b></div><div><span>Classifier confidence</span><b>${esc(unknownConfidence)}</b></div><div><span>Processing time</span><b>${duration(result.processing_time_ms)}</b></div></div>${renderProvenance(result)}<div class="inline-alert warning-alert" role="status">${esc(result.reason)}</div><div class="result-actions"><button class="button button-secondary button-small" data-action="new-analysis">Try another image</button></div></section>`;
    target.scrollIntoView({ behavior: "smooth", block: "start" });
    return;
  }
  const urls = result.result || {};
  const isDefect = result.decision === "DEFECT";
  const scoreLabel = result.decision_method === "exact_knn" ? "Exact-kNN anomaly score" : "Image anomaly score";
  const thresholdLabel = result.decision_method === "exact_knn" ? "Exact-kNN image threshold" : "Image-level threshold";
  target.innerHTML = `<section class="panel result-panel"><div class="panel-heading"><div><span class="eyebrow">ANALYSIS COMPLETE</span><h2>Inspection result</h2></div><span class="badge ${isDefect ? "badge-danger" : "badge-success"}">${esc(result.decision)}</span></div><div class="result-summary"><div class="result-score"><span class="eyebrow">${scoreLabel}</span><b>${score(result.anomaly_score)}</b><small>${thresholdLabel} ${score(result.threshold)}</small></div><div class="result-meta"><div><span>Decision</span><b>${esc(result.decision)}</b></div><div><span>Product category</span><b>${esc(titleCase(result.category))}</b></div><div><span>Classifier confidence</span><b>${esc(confidenceLabel(result))}</b></div>${result.decision_method ? `<div><span>Decision method</span><b>${esc(titleCase(result.decision_method))}</b></div>` : ""}<div><span>Processing time</span><b>${duration(result.processing_time_ms)}</b></div><div><span>Inspection ID</span><b class="mono">${esc(result.prediction_id)}</b></div></div></div>${renderProvenance(result)}<div class="result-images">${renderResultArtifacts(result)}</div>${renderLocalizationNote(result)}<div class="result-actions"><a href="#/history" class="text-link">View inspection history ${icon("arrow", 15)}</a><button class="button button-secondary button-small" data-action="new-analysis">New inspection</button></div></section>`;
  bindImageFallbacks(target);
  target.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function renderHistory(container) {
  container.innerHTML = `<section class="page-intro"><div><div class="eyebrow"><span class="eyebrow-line"></span>RECORDS</div><h1>Inspection history</h1><p>Browse saved analyses and open their original backend results.</p></div><a class="button button-primary" href="#/inspect">${icon("scan", 17)} New inspection</a></section>
    <section class="panel history-panel"><form class="filter-bar" id="history-filters"><div class="filter-control"><label for="filter-category">Category</label><input class="form-control" id="filter-category" type="text" maxlength="256" value="${esc(state.filterCategory)}" placeholder="Any recorded category" /></div><div class="filter-control"><label for="filter-dataset">Dataset ID</label><input class="form-control" id="filter-dataset" type="text" maxlength="256" value="${esc(state.filterDatasetId)}" placeholder="Any dataset" /></div><div class="filter-control"><label for="filter-model">Model ID</label><input class="form-control" id="filter-model" type="text" maxlength="256" value="${esc(state.filterModelId)}" placeholder="Any model" /></div><div class="filter-control short"><label for="min-score">Min score</label><input class="form-control" id="min-score" type="number" step="any" min="0" value="${esc(state.minScore)}" placeholder="Any" /></div><div class="filter-control short"><label for="max-score">Max score</label><input class="form-control" id="max-score" type="number" step="any" min="0" value="${esc(state.maxScore)}" placeholder="Any" /></div><div class="filter-control"><label for="sort-order">Sort by time</label><select class="form-control" id="sort-order"><option value="desc" ${state.sortOrder === "desc" ? "selected" : ""}>Newest first</option><option value="asc" ${state.sortOrder === "asc" ? "selected" : ""}>Oldest first</option></select></div><div class="filter-actions"><button class="button button-secondary filter-button" type="submit">${icon("search", 16)} Apply filters</button><button class="button button-secondary filter-button" type="button" data-action="clear-history-filters">Clear filters</button></div></form><div id="history-content">${loadingBlock("Loading inspection records…")}</div><div id="history-pagination"></div></section>`;
  await loadHistory();
}

async function loadHistory() {
  const body = document.querySelector("#history-content"); if (!body) return;
  body.innerHTML = loadingBlock("Loading inspection records…");
  try {
    const data = await getDetections({ page: state.historyPage, pageSize: 10, category: state.filterCategory, datasetId: state.filterDatasetId, modelId: state.filterModelId, minScore: state.minScore, maxScore: state.maxScore, sortOrder: state.sortOrder });
    state.history = data; state.historyError = ""; body.innerHTML = detectionRows(data.items, false, false); bindImageFallbacks(body);
    const pager = document.querySelector("#history-pagination");
    if (pager) pager.innerHTML = `<div class="pagination"><span>Showing ${data.total ? (data.page - 1) * data.page_size + 1 : 0}–${Math.min(data.page * data.page_size, data.total)} of ${data.total.toLocaleString()} records</span><div><button class="button button-secondary button-small" data-action="history-prev" ${data.page <= 1 ? "disabled" : ""}>Previous</button><span class="page-number">Page ${data.page} / ${Math.max(1, Math.ceil(data.total / data.page_size))}</span><button class="button button-secondary button-small" data-action="history-next" ${data.page * data.page_size >= data.total ? "disabled" : ""}>Next</button></div></div>`;
  } catch (error) {
    state.history = null; state.historyError = error.message;
    body.innerHTML = errorPanel(error.message, "history-retry");
    const pager = document.querySelector("#history-pagination"); if (pager) pager.innerHTML = "";
  }
}

async function renderCategories(container) {
  container.innerHTML = `<section class="page-intro"><div><div class="eyebrow"><span class="eyebrow-line"></span>ACTIVE MODEL INVENTORY</div><h1>Product categories</h1><p>Categories currently reported by the active backend runtime.</p></div><button class="button button-secondary" data-action="categories-retry">${icon("refresh", 16)} Refresh categories</button></section><div class="category-count" id="category-count" role="status" aria-live="polite"></div><section class="category-grid" id="category-grid"></section>`;
  renderCategoryPageState();
  await readCategories();
  renderCategoryPageState();
  const count = document.querySelector("#category-count");
  if (count) count.textContent = categoryInventoryState();
}

async function renderStatus(container) {
  const automaticApi = isApiBaseAutomatic();
  const apiConfiguration = automaticApi
    ? `<div class="api-config-automatic"><b>Automatic · same-origin</b><small>API requests use this page’s origin. No browser-specific API address is required.</small></div>`
    : `<form id="api-config-form" class="api-config-form"><label for="api-base">API base URL</label><div class="api-config-row"><input id="api-base" class="form-control" type="url" value="${esc(getApiBase())}" placeholder="http://localhost:8000" /><button class="button button-primary button-small" type="submit">Save address</button></div><small>This address is stored in this browser only. No credentials are stored.</small><div id="api-config-message" aria-live="polite"></div></form>`;
  container.innerHTML = `<section class="page-intro"><div><div class="eyebrow"><span class="eyebrow-line"></span>SYSTEM</div><h1>System status</h1><p>Health and connection details reported by the backend.</p></div><button class="button button-secondary" data-action="refresh-status">${icon("refresh", 16)} Refresh status</button></section><section class="status-section"><div class="status-section-heading"><span class="eyebrow">SERVICE HEALTH</span><h2>API and database</h2></div><div class="status-list" id="status-grid">${loadingBlock("Checking API, database and AI pipeline health…")}</div></section><section class="status-section config-section"><div class="status-section-heading"><span class="eyebrow">API CONFIGURATION</span><h2>Backend address</h2></div>${apiConfiguration}</section><section class="status-section model-section"><div class="status-section-heading"><span class="eyebrow">MODEL INFORMATION</span><h2>Inference pipeline</h2></div><div class="status-note"><b>Classifier, router and anomaly detector</b><p>Readiness reflects the production artifact set and pinned DINOv2 model reported by the API.</p></div><div class="status-note"><b>Detection history</b><p>Successful classified inspections are saved with score, decision and artifact links. Unknown products are not stored as completed inspections.</p></div></section>`;
  await refreshStatusContent();
}

async function refreshStatusContent() {
  const el = document.querySelector("#status-grid"); if (el) el.innerHTML = loadingBlock("Checking API and database health…");
  await readHealth();
  if (!el) return;
  const health = state.health;
  if (!health.online) {
    const invalidAddress = health.errorType === "configuration";
    const httpFailure = health.errorType === "http";
    el.innerHTML = `<article class="health-row health-error"><div><span class="eyebrow">BACKEND API</span><h3>${invalidAddress ? "API address is invalid" : httpFailure ? "Health check failed" : "Could not connect to API"}</h3><p>${esc(health.error)}</p><small>${esc(getApiBase())}/api/health</small></div>${healthBadge(health)}</article><article class="health-row health-unknown"><div><span class="eyebrow">MONGODB</span><h3>Status unavailable</h3><p>A successful health response was not received, so database availability cannot be confirmed.</p></div><span class="badge badge-neutral">Unknown</span></article><article class="health-row health-unknown"><div><span class="eyebrow">AI PIPELINE</span><h3>Status unavailable</h3><p>Pipeline readiness could not be confirmed because the health endpoint was unreachable.</p></div><span class="badge badge-neutral">Unknown</span></article>`;
  } else {
    const data = health.data || {};
    const apiOk = data.status === "ok";
    const dbOk = data.database === "connected";
    const aiReady = data.ai?.ready === true;
    const localization = data.ai?.localization;
    const localizationDisabled = localization?.method === "raw_patchcore" && (localization?.configured === false || localization?.status === "disabled");
    const localizationReady = localization?.method === "legacy_exact_knn" || localization?.ready === true;
    const httpStatus = data.status === "ok" ? "200" : health.error?.match(/HTTP (\d+)/)?.[1] || "503";
    const modelId = safeMetadata(data.ai?.model_id);
    el.innerHTML = `<article class="health-row ${apiOk ? "health-good" : "health-degraded"}"><div><span class="eyebrow">BACKEND API</span><h3>${apiOk ? "Service is online" : "Service is reachable"}</h3><p>Health response received from ${esc(data.service || "backend service")}.</p><small>HTTP ${httpStatus} · ${esc(getApiBase())}/api/health</small></div>${healthBadge(health)}</article><article class="health-row ${dbOk ? "health-good" : "health-degraded"}"><div><span class="eyebrow">MONGODB</span><h3>${dbOk ? "Database connected" : "Degraded mode"}</h3><p>${dbOk ? "History persistence is available according to the health endpoint." : "The API reports database disconnected; history and persistence may be unavailable."}</p><small>Health response value: ${esc(data.database || "not supplied")}</small></div><span class="badge ${dbOk ? "badge-success" : "badge-warning"}">${dbOk ? "Connected" : "Disconnected"}</span></article><article class="health-row ${aiReady ? "health-good" : "health-degraded"}"><div><span class="eyebrow">CORE AI PIPELINE</span><h3>${aiReady ? "Decision runtime ready" : "Decision runtime unavailable"}</h3><p>${esc(data.ai?.message || "AI readiness was not reported by the backend.")}</p><small>${data.ai?.categories?.length ? `${data.ai.categories.length} active categories` : "No active categories reported"}${data.ai?.category_count != null ? ` · count ${data.ai.category_count}` : ""} · ${esc(modeLabel(data.ai?.classifier_mode))}${modelId ? ` · model ${esc(modelId.slice(0, 12))}…` : " · model identity unavailable"}${safeMetadata(data.ai?.dataset_id) ? ` · dataset ${esc(data.ai.dataset_id)}` : ""}${data.ai?.deployment_authorized === false ? " · deployment not authorized" : ""}</small></div><span class="badge ${aiReady ? "badge-success" : "badge-warning"}">${aiReady ? "Ready" : "Unavailable"}</span></article><article class="health-row ${localizationReady ? "health-good" : "health-degraded"}"><div><span class="eyebrow">DEFECT LOCALIZATION</span><h3>${localization?.method === "raw_patchcore" ? localizationDisabled ? "Raw PatchCore disabled" : localizationReady ? "Raw PatchCore available" : "Core decisions available · localization degraded" : "Legacy Exact-kNN visualization"}</h3><p>${localization?.method === "raw_patchcore" ? localizationDisabled ? "Localization is disabled; core decisions remain available." : localizationReady ? "Raw PatchCore heatmaps are available for DEFECT results; GOOD results skip localization." : "Exact-kNN decisions remain available. Raw PatchCore localization is unavailable." : "Localization uses the existing Exact-kNN visualization path; this is not a Raw PatchCore map."}</p><small>${localization?.method === "raw_patchcore" ? localization?.artifact_bundle_id ? `Bundle ${esc(localization.artifact_bundle_id.slice(0, 12))}…` : esc(localization?.degradation_reason || "Configured readiness reported by API") : "No separate PatchCore localization is configured"}</small></div><span class="badge ${localizationReady ? "badge-success" : "badge-warning"}">${localizationReady ? localization?.method === "raw_patchcore" ? "Ready" : "Legacy" : localizationDisabled ? "Disabled" : "Unavailable"}</span></article>`;
  }
  renderShellStatus();
}

function renderModal(record) {
  const mount = document.querySelector("#modal-root"); if (!mount) return;
  if (!record) { mount.innerHTML = ""; return; }
  const urls = record.result || {};
  if (record.loading) { mount.innerHTML = `<div class="modal-backdrop"><section class="detail-modal" role="dialog" aria-modal="true" aria-label="Loading inspection details" tabindex="-1">${loadingBlock("Loading inspection details…")}</section></div>`; return; }
  const thresholdLabel = record.decision_method === "exact_knn" ? "Exact-kNN image threshold" : "Stored image threshold";
  const decisionContext = record.threshold == null ? "Legacy record · no image threshold stored" : `${thresholdLabel} ${score(record.threshold)}`;
  mount.innerHTML = `<div class="modal-backdrop" data-action="close-modal"><section class="detail-modal" role="dialog" aria-modal="true" aria-labelledby="modal-title"><div class="modal-header"><div><span class="eyebrow">INSPECTION RECORD</span><h2 id="modal-title">${esc(titleCase(record.category))}</h2></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon("close", 19)}</button></div><div class="modal-score"><span>EXACT-KNN ANOMALY SCORE</span><b>${score(record.anomaly_score)}</b><small>${decisionContext}</small></div><div class="modal-detail-grid"><div><span>Inspection ID</span><b class="mono">${esc(record.prediction_id)}</b></div><div><span>Created</span><b>${esc(dateTime(record.created_at))}</b></div><div><span>Processing time</span><b>${Number(record.processing_time_ms || 0).toLocaleString()} ms</b></div>${record.decision ? `<div><span>Decision</span><b>${esc(record.decision)}</b></div>` : ""}${record.decision_method ? `<div><span>Decision method</span><b>${esc(titleCase(record.decision_method))}</b></div>` : ""}</div>${renderProvenance(record)}<div class="modal-artifacts">${renderResultArtifacts(record)}</div>${renderLocalizationNote(record)}<div id="delete-message"></div><div class="modal-actions"><button class="button button-danger button-small" data-action="delete-detection" data-id="${esc(record.prediction_id)}">${icon("trash", 15)} Delete record</button><button class="button button-secondary button-small" data-action="close-modal">Close</button></div></section></div>`;
  if (state.health?.data?.deployment_mode === "protected_cloud" && !getAdminCredential()) {
    mount.querySelector("[data-action='delete-detection']")?.remove();
    mount.querySelector(".modal-actions")?.insertAdjacentHTML("afterbegin", '<span class="management-help">Administrator access is required to delete records.</span>');
  }
  bindImageFallbacks(mount);
}

function closeModal(restoreFocus = true) {
  const opener = state.modalOpener;
  state.modal = null; state.modalOpener = null; renderModal(null);
  if (restoreFocus && opener?.isConnected && !opener.disabled) opener.focus();
}

async function openDetection(id, opener) {
  state.modalOpener = opener;
  state.modal = { loading: true }; renderModal(state.modal);
  document.querySelector("#modal-root [role='dialog']")?.focus();
  try { state.modal = await getDetection(id); renderModal(state.modal); document.querySelector("#modal-root button[data-action='close-modal']")?.focus(); }
  catch (error) { closeModal(); showToast(error.message, "error"); }
}

async function route() {
  managementCleanup?.(); managementCleanup = null;
  const requested = location.hash.replace(/^#\/?/, "") || "inspect";
  state.route = [...NAV.map(([key]) => key), "dashboard", "categories", "status"].includes(requested) ? requested : "inspect";
  if (state.route !== "inspect" && state.selectedFiles.length) { clearSelectedFiles(); state.analysis = null; }
  if (!location.hash || requested !== state.route) history.replaceState(null, "", `#/${state.route}`);
  if (document.documentElement) document.documentElement.dataset.theme = preferredTheme();
  shell('<div class="route-loading">Loading workspace…</div>');
  const container = document.querySelector("#page-content");
  if (state.route === "dashboard") await renderDashboard(container);
  else if (state.route === "inspect") await renderInspect(container);
  else if (state.route === "history") await renderHistory(container);
  else if (state.route === "categories") await renderCategories(container);
  else if (["training", "datasets", "models", "settings", "status"].includes(state.route)) managementCleanup = mountTrainingManagement(container, state.route);
  else await renderStatus(container);
  await refreshRecentSidebar();
  renderModal(state.modal);
}

function showToast(message, kind = "success") {
  let toast = document.querySelector("#toast");
  if (!toast) { toast = document.createElement("div"); toast.id = "toast"; document.body.append(toast); }
  toast.className = `toast toast-${kind}`; toast.textContent = message; toast.classList.add("visible");
  clearTimeout(showToast.timer); showToast.timer = setTimeout(() => toast.classList.remove("visible"), 3600);
}

document.addEventListener("click", async event => {
  const anchor = event.target.closest("a[href^='#/']");
  if (event.target.closest(".primary-nav a") && state.mobileMenuOpen) setMobileMenu(false, false);
  const button = event.target.closest("[data-action]"); if (!button) return;
  const action = button.dataset.action;
  if (action === "browse-file") document.querySelector("#file-input")?.click();
  if (action === "clear-file") { event.preventDefault(); if (state.submitting) return; clearSelectedFiles(); state.analysis = null; const result = document.querySelector("#analysis-result"); if (result) result.innerHTML = ""; renderSelectedFiles(); }
  if (action === "remove-file") { if (state.submitting) return; removeSelectedFile(Number(button.dataset.index)); renderSelectedFiles(); const result = document.querySelector("#analysis-result"); if (state.selectedFiles.length > 1 && state.selectedFiles.some(item => item.status !== "waiting")) renderBatchResults(); else if (result) result.innerHTML = ""; }
  if (action === "analyze") await submitAnalysis();
  if (action === "new-analysis") { if (state.submitting) return; state.analysis = null; clearSelectedFiles(); await route(); }
  if (action === "history-prev" && state.historyPage > 1) { state.historyPage--; await loadHistory(); }
  if (action === "history-next" && state.history && state.historyPage * state.history.page_size < state.history.total) { state.historyPage++; await loadHistory(); }
  if (action === "history-retry") await loadHistory();
  if (action === "categories-retry") {
    button.disabled = true;
    state.categoryStatus = "loading"; state.categories = []; renderCategoryPageState();
    await readCategories(); renderCategoryPageState(); button.disabled = false;
  }
  if (action === "clear-history-filters") {
    state.filterCategory = ""; state.filterDatasetId = ""; state.filterModelId = "";
    state.minScore = ""; state.maxScore = ""; state.sortOrder = "desc"; state.historyPage = 1;
    for (const id of ["filter-category", "filter-dataset", "filter-model", "min-score", "max-score"]) { const input = document.querySelector(`#${id}`); if (input) input.value = ""; }
    const order = document.querySelector("#sort-order"); if (order) order.value = "desc";
    await loadHistory();
  }
  if (action === "view-detection") await openDetection(button.dataset.id, button);
  if (action === "close-modal") { if (event.target === button || button === event.target.closest("button")) closeModal(); else if (event.target.classList.contains("modal-backdrop")) closeModal(); }
  if (action === "delete-detection") {
    if (!confirm("Delete this inspection record and its stored images? This cannot be undone.")) return;
    button.disabled = true;
    try { await deleteDetection(button.dataset.id, getAdminCredential()); closeModal(state.route !== "history"); showToast("Inspection record deleted."); if (state.route === "history") await loadHistory(); }
    catch (error) { if (error.status === 401) { clearAdminCredential(); button.remove(); } const message = document.querySelector("#delete-message"); if (message) message.innerHTML = errorPanel(error.message); button.disabled = false; }
  }
  if (action === "refresh-status") await refreshStatusContent();
  if (action === "menu-toggle") {
    if (isMobileViewport()) setMobileMenu(!state.mobileMenuOpen);
    else setDesktopSidebarCollapsed(!state.desktopSidebarCollapsed);
  }
  if (action === "close-navigation") setMobileMenu(false);
});

document.addEventListener("change", event => {
  if (event.target.id === "file-input") { addSelectedFiles(Array.from(event.target.files || [])); event.target.value = ""; renderSelectedFiles(); }
});
document.addEventListener("submit", async event => {
  if (event.target.id === "history-filters") {
    event.preventDefault(); state.filterCategory = document.querySelector("#filter-category").value; state.filterDatasetId = document.querySelector("#filter-dataset").value; state.filterModelId = document.querySelector("#filter-model").value; state.minScore = document.querySelector("#min-score").value; state.maxScore = document.querySelector("#max-score").value; state.sortOrder = document.querySelector("#sort-order").value; state.historyPage = 1; await loadHistory();
  }
  if (event.target.id === "api-config-form") {
    event.preventDefault(); const target = document.querySelector("#api-config-message");
    try { saveApiBase(document.querySelector("#api-base").value); if (target) target.innerHTML = '<span class="config-saved">API address saved. Refreshing health…</span>'; await refreshStatusContent(); showToast("API address updated."); }
    catch (error) { if (target) target.innerHTML = `<span class="config-error">${esc(error.message)}</span>`; }
  }
});

function addSelectedFiles(files) {
  if (state.submitting) return;
  for (const item of state.selectedFiles) URL.revokeObjectURL(item.url);
  const source = Array.from(files || []);
  const selection = addBatchFiles([], source.slice(0, 1), file => URL.createObjectURL(file));
  const extra = source.slice(1).map(file => ({ name: file.name, reason: "Inspect one image per request. Choose one file at a time." }));
  const limit = state.health?.data?.upload_max_bytes;
  const accepted = limit && selection.items[0]?.file.size > limit ? [] : selection.items;
  if (!accepted.length && selection.items[0]) URL.revokeObjectURL(selection.items[0].url);
  state.selectedFiles = accepted;
  state.rejectedFiles = [...selection.rejected, ...extra];
  if (limit && selection.items[0]?.file.size > limit) state.rejectedFiles.push({ name: selection.items[0].file.name, reason: `Image exceeds the configured ${(limit / 1024 / 1024).toFixed(1)} MiB upload limit.` });
  state.file = state.selectedFiles[0]?.file || null;
  state.previewUrl = state.selectedFiles[0]?.url || "";
  state.analysis = null;
  const result = document.querySelector("#analysis-result"); if (result) result.innerHTML = "";
}

function removeSelectedFile(index) {
  const result = removeBatchItem(state.selectedFiles, index);
  state.selectedFiles = result.items;
  if (result.removed) URL.revokeObjectURL(result.removed.url);
  state.file = state.selectedFiles[0]?.file || null;
  state.previewUrl = state.selectedFiles[0]?.url || "";
  state.analysis = null;
}

function clearSelectedFiles() {
  state.batchRunId++;
  for (const item of state.selectedFiles) URL.revokeObjectURL(item.url);
  state.selectedFiles = [];
  state.rejectedFiles = [];
  state.file = null;
  state.previewUrl = "";
}

async function submitAnalysis() {
  if (!state.selectedFiles.length || state.submitting) return;
  if (state.selectedFiles.length > 1) return submitBatch();
  state.file = state.selectedFiles[0].file;
  const uploadLimit = state.health?.data?.upload_max_bytes;
  if (Number.isInteger(uploadLimit) && state.file.size > uploadLimit) {
    const target = document.querySelector("#analysis-result");
    if (target) target.innerHTML = errorPanel(`This image exceeds the configured ${(uploadLimit / 1024 / 1024).toFixed(1)} MiB upload limit.`);
    return;
  }
  state.submitting = true;
  renderSelectedFiles();
  const button = document.querySelector("#analyze-button"); if (button) { button.disabled = true; button.innerHTML = '<span class="spinner spinner-light"></span> Analyzing image…'; }
  const target = document.querySelector("#analysis-result"); if (target) target.innerHTML = `<div class="analysis-progress">${loadingBlock("Uploading image and identifying the product…")}<small>The classifier routes the image to its category detector before scoring.</small></div>`;
  try { state.analysis = await analyzeImage(state.file); displayAnalysis(state.analysis); await refreshRecentSidebar(); }
  catch (error) { if (target) target.innerHTML = errorPanel(error.message); }
  finally { state.submitting = false; renderSelectedFiles(); }
}

function renderBatchResults() {
  const target = document.querySelector("#analysis-result"); if (!target) return;
  const done = state.selectedFiles.filter(item => ["completed", "unknown", "failed"].includes(item.status)).length;
  target.innerHTML = `<section class="batch-results"><div class="panel-heading"><div><span class="eyebrow">BATCH INSPECTION</span><h2>${done} / ${state.selectedFiles.length} processed</h2></div><button class="button button-secondary button-small" data-action="new-analysis" ${state.submitting ? "disabled" : ""}>New batch</button></div><div class="batch-result-grid">${state.selectedFiles.map(item => {
    const result = item.result;
    const completed = item.status === "completed" && result?.status === "completed";
    return `<article class="panel batch-result-card"><div class="batch-result-heading"><b>${esc(item.file.name)}</b><span class="badge ${item.status === "completed" ? "badge-success" : item.status === "failed" ? "badge-danger" : item.status === "unknown" || item.status === "processing" ? "badge-warning" : "badge-neutral"}">${item.status === "waiting" ? "Waiting" : item.status === "processing" ? "Identifying and scoring" : item.status === "completed" ? result?.decision || "Completed" : item.status === "unknown" ? "Unknown product" : "Failed"}</span></div>${item.status === "processing" ? loadingBlock("Identifying product and running anomaly analysis…") : ""}${item.status === "failed" ? errorPanel(item.error) : ""}${item.status === "unknown" ? `<div class="inline-alert warning-alert" role="status">${esc(result?.reason || "Product category could not be identified with sufficient confidence.")}</div>${renderProvenance(result || {})}` : ""}${completed ? `<div class="batch-score"><span>Exact-kNN image anomaly score</span><b>${score(result.anomaly_score)}</b></div><div class="batch-result-meta"><span>${esc(titleCase(result.category))} · product confidence ${result.classification_confidence == null ? "unavailable" : `${(result.classification_confidence * 100).toFixed(1)}%`}</span>${result.decision_method ? `<span>Decision method: ${esc(titleCase(result.decision_method))}</span>` : ""}${result.processing_time_ms != null ? `<span>Processing time: ${Number(result.processing_time_ms).toLocaleString()} ms</span>` : ""}${result.prediction_id ? `<a class="text-link" href="#/history" title="${esc(result.prediction_id)}">Inspection ${esc(result.prediction_id.slice(0, 8).toUpperCase())} · History</a>` : ""}</div>${renderProvenance(result)}<div class="batch-artifacts">${renderResultArtifacts(result, { fallbackInputUrl: item.url })}</div>${renderLocalizationNote(result)}` : ""}</article>`;
  }).join("")}</div></section>`;
  bindImageFallbacks(target);
}

async function submitBatch() {
  if (!state.selectedFiles.length || state.submitting) return;
  const runId = ++state.batchRunId;
  state.submitting = true;
  state.analysis = null;
  for (const item of state.selectedFiles) { item.status = "waiting"; item.result = null; item.error = ""; }
  renderSelectedFiles(); renderBatchResults();
  try {
    await processBatch(state.selectedFiles, analyzeImage, () => { renderSelectedFiles(); renderBatchResults(); }, () => runId === state.batchRunId);
  } finally {
    if (runId === state.batchRunId) { state.submitting = false; renderSelectedFiles(); renderBatchResults(); }
  }
}

document.addEventListener("click", event => { const dropzone = event.target.closest("#dropzone"); if (dropzone && !event.target.closest("button")) document.querySelector("#file-input")?.click(); });
document.addEventListener("dragover", event => { if (event.target.closest("#dropzone")) { event.preventDefault(); document.querySelector("#dropzone")?.classList.add("drag-active"); } });
document.addEventListener("dragleave", event => { if (event.target.closest("#dropzone")) document.querySelector("#dropzone")?.classList.remove("drag-active"); });
document.addEventListener("drop", event => { if (event.target.closest("#dropzone")) { event.preventDefault(); document.querySelector("#dropzone")?.classList.remove("drag-active"); addSelectedFiles(Array.from(event.dataTransfer?.files || [])); renderSelectedFiles(); } });
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && state.mobileMenuOpen) { setMobileMenu(false); return; }
  if (event.key === "Escape" && state.modal) { closeModal(); return; }
  if (event.key === "Tab" && state.mobileMenuOpen) {
    const sidebar = document.querySelector("#sidebar");
    const items = Array.from(sidebar?.querySelectorAll("a[href],button:not([disabled])") || []).filter(item => item.getClientRects().length);
    const first = items[0], last = items[items.length - 1];
    if (!first) { event.preventDefault(); return; }
    if (!sidebar.contains(document.activeElement)) { event.preventDefault(); (event.shiftKey ? last : first).focus(); }
    else if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
    else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
    return;
  }
  if (event.key !== "Tab" || !state.modal) return;
  const dialog = document.querySelector("#modal-root [role='dialog']");
  const focusable = Array.from(dialog?.querySelectorAll("a[href],button:not([disabled]),input:not([disabled]),select:not([disabled]),textarea:not([disabled]),[tabindex]:not([tabindex='-1'])") || []).filter(el => !el.hidden && el.getClientRects().length);
  if (!focusable.length) { event.preventDefault(); dialog?.focus(); return; }
  const first = focusable[0], last = focusable[focusable.length - 1];
  if (!dialog.contains(document.activeElement)) { event.preventDefault(); (event.shiftKey ? last : first).focus(); }
  else if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
  else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
});
window.addEventListener("hashchange", () => { if (state.modal) closeModal(false); if (state.mobileMenuOpen) setMobileMenu(false, false); route(); });
window.addEventListener("inspectra:runtime-changed", async () => {
  await readHealth();
  const runtime = document.querySelector("#active-runtime-label");
  if (runtime) runtime.textContent = state.health?.data?.ai?.active_model_version?.model_id || state.health?.data?.ai?.model_id || "Runtime identity unavailable";
  renderShellStatus();
  await readCategories();
});
window.addEventListener("inspectra:health-refresh", async () => {
  await readHealth();
  renderShellStatus();
});
window.addEventListener("resize", () => {
  if (!isMobileViewport() && state.mobileMenuOpen) setMobileMenu(false, false);
  else syncNavigationToggle();
});
route();
