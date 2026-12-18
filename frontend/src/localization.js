import { resolveResourceUrl } from "./api.js";

function figure(url, label, alt, { allowBlob = false } = {}) {
  if (typeof url !== "string" || !url.trim()) return "";
  const safeUrl = allowBlob && url.startsWith("blob:") ? url : resolveResourceUrl(url);
  if (!safeUrl) return "";
  return `<figure><div class="result-image-wrap"><img src="${escapeHtml(safeUrl)}" alt="${escapeHtml(alt)}" data-image-fallback="${escapeHtml(label)} unavailable" /></div><figcaption><b>${escapeHtml(label)}</b></figcaption></figure>`;
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, character => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

export function renderResultArtifacts(result, { fallbackInputUrl = "" } = {}) {
  const links = result?.result || {};
  const localization = result?.localization;
  const images = [figure(links.input_url, "Input image", "Stored input image")];
  if (result?.decision === "GOOD") {
    // Historical GOOD rows may predate the no-map contract. Keep their
    // original image only without deleting or relabeling stored artifacts.
  } else if (localization?.method === "raw_patchcore") {
    if (localization.status === "success") {
      images.push(figure(links.heatmap_url, "Raw PatchCore heatmap", "Raw PatchCore anomaly heatmap"));
      images.push(figure(links.overlay_url, "Raw PatchCore overlay", "Original image with Raw PatchCore heatmap overlay"));
    }
  } else {
    images.push(figure(links.heatmap_url, "Legacy anomaly heatmap", "Legacy anomaly heatmap"));
    images.push(figure(links.overlay_url, "Legacy overlay", "Legacy anomaly overlay"));
  }
  if (!links.input_url && fallbackInputUrl) {
    images[0] = figure(fallbackInputUrl, "Input image", "Selected input image", { allowBlob: true });
  }
  return images.filter(Boolean).join("");
}

export function renderLocalizationNote(result) {
  if (result?.decision === "GOOD") return "";
  const localization = result?.localization;
  if (localization?.method !== "raw_patchcore") {
    if (result?.decision_method === "exact_knn" && (result?.result?.heatmap_url || result?.result?.overlay_url)) {
      return '<p class="localization-note">Legacy Exact-kNN visualization. It is not a Raw PatchCore map, and its colors are not calibrated probabilities.</p>';
    }
    return "";
  }
  if (localization.status === "success") {
    const threshold = Number.isFinite(localization.pixel_threshold)
      ? `<span>PatchCore pixel threshold: <b>${localization.pixel_threshold.toFixed(4)}</b></span>` : "";
    return `<div class="localization-note"><b>Raw PatchCore localization</b><span>Decision method: Exact-kNN</span>${threshold}<small>Heatmap colors are display-normalized and are not probabilities.</small></div>`;
  }
  if (localization.status === "not_run") {
    return '<p class="localization-note" role="status">Defect localization was not run for this GOOD result.</p>';
  }
  if (localization.status === "unavailable" || localization.status === "failed") {
    return '<p class="localization-note localization-warning" role="status">The Exact-kNN decision is available; defect localization could not be produced.</p>';
  }
  return "";
}
