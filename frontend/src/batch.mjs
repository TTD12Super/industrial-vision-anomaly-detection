export const MAX_BATCH_IMAGES = 10;

export function validateImageFile(file, maxBytes = 10 * 1024 * 1024) {
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) return "Choose a JPG, PNG or WEBP image.";
  if (file.size > maxBytes) return `This file exceeds the ${(maxBytes / 1024 / 1024).toLocaleString(undefined, { maximumFractionDigits: 1 })} MB upload limit.`;
  if (!file.size) return "This file is empty.";
  return "";
}

function fileKey(file) { return `${file.name}\u0000${file.size}\u0000${file.lastModified}`; }

export function addBatchFiles(selected, files, createPreviewUrl, maxBytes = 10 * 1024 * 1024) {
  const items = [...selected];
  const rejected = [];
  const known = new Set(items.map(item => fileKey(item.file)));
  for (const file of files) {
    let reason = validateImageFile(file, maxBytes);
    if (!reason && known.has(fileKey(file))) reason = "This file is already in the selection.";
    if (!reason && items.length >= MAX_BATCH_IMAGES) reason = "The batch limit is 10 images. Remove an image before adding another.";
    if (reason) rejected.push({ name: file.name, reason });
    else {
      known.add(fileKey(file));
      items.push({ file, url: createPreviewUrl(file), status: "waiting", result: null, error: "" });
    }
  }
  return { items, rejected };
}

export function removeBatchItem(items, index) {
  const next = [...items];
  const [removed] = next.splice(index, 1);
  return { items: next, removed };
}

export async function processBatch(items, analyze, onUpdate, isCurrent = () => true) {
  for (const item of items) {
    if (!isCurrent()) return;
    item.status = "processing";
    onUpdate(item);
    try {
      item.result = await analyze(item.file);
      item.status = item.result?.status === "unknown_product_category" ? "unknown" : "completed";
    } catch (error) {
      item.status = "failed";
      item.error = error?.message || "Inspection failed.";
      if (isLifecycleAdmissionRejection(error)) {
        onUpdate(item);
        for (const pending of items.slice(items.indexOf(item) + 1)) {
          pending.status = "not_submitted";
          pending.error = "Not submitted because the service is closing or its lifecycle state is unavailable.";
          onUpdate(pending);
        }
        return;
      }
    }
    if (!isCurrent()) return;
    onUpdate(item);
  }
}

function isLifecycleAdmissionRejection(error) {
  if (error?.status !== 503 || typeof error?.body?.detail !== "string") return false;
  return error.body.detail === "Inspectra is closing for its approved maintenance window."
    || error.body.detail === "Inspectra lifecycle state is unavailable.";
}
