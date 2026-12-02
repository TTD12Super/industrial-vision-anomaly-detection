import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const css = await readFile(new URL("../src/styles.css", import.meta.url), "utf8");
const main = await readFile(new URL("../src/main.js", import.meta.url), "utf8");
const management = await readFile(new URL("../src/training-management.mjs", import.meta.url), "utf8");

test("upload and empty preview surfaces use theme-aware foreground and background tokens", () => {
  assert.match(css, /\.dropzone\s*\{[^}]*background:\s*var\(--soft-surface\)[^}]*color:\s*var\(--ink\)/s);
  assert.match(css, /\.dropzone\s*>\s*b\s*\{\s*color:\s*var\(--ink\)/);
  assert.match(css, /\.dropzone \.upload-illustration\s*\{\s*display:\s*grid !important/s);
  assert.match(css, /:root\[data-theme="dark"\] \.dropzone:not\(\.drag-active\):not\(:focus-visible\)\s*\{\s*border-color:\s*color-mix\(/);
  assert.match(css, /\.preview-stage\s*\{[^}]*background:\s*var\(--soft-surface\)[^}]*color:\s*var\(--ink\)/s);
  assert.match(css, /\.preview-stage \.empty-state p\s*\{\s*color:\s*var\(--muted\)/);
  assert.match(css, /\.selected-preview\s*\{[^}]*object-fit:\s*contain/s);
});

test("form labels, filter boundaries, and sidebar icons track readable theme colors", () => {
  assert.match(css, /\.field-label, \.filter-control label, \.api-config-form > label\s*\{[^}]*color:\s*var\(--ink\)/s);
  assert.match(css, /\.filter-control \.form-control\s*\{\s*border-color:\s*color-mix\(/);
  assert.match(css, /\.form-control::placeholder\s*\{\s*color:\s*var\(--muted\);\s*opacity:\s*1;/);
  assert.match(css, /\.nav-icon\s*\{\s*color:\s*currentColor/);
  assert.match(css, /\.nav-link\.active \.nav-icon\s*\{\s*color:\s*currentColor/);
  assert.match(css, /@media\s*\(min-width:\s*761px\)\s*\{\s*\.mobile-menu\s*\{\s*display:\s*grid/s);
});

test("history thumbnails are bounded, responsive, and preserve image geometry", () => {
  assert.match(main, /class="history-thumb"/);
  assert.match(css, /\.history-thumb\s*\{[^}]*width:\s*72px[^}]*height:\s*72px[^}]*object-fit:\s*contain/s);
  assert.match(css, /@media\s*\(max-width:\s*760px\)\s*\{[^}]*\.history-thumb\s*\{[^}]*width:\s*56px[^}]*height:\s*56px/s);
});

test("training selector controls align and submission/rollback actions have deliberate spacing", () => {
  const mobileRules = css.slice(css.lastIndexOf("@media (max-width: 760px) {"));
  assert.match(management, /management-form-grid training-dataset-row/);
  assert.match(management, /training-submit-action/);
  assert.match(management, /model-rollback-actions/);
  assert.match(css, /\.training-dataset-row\s*\{[^}]*align-items:\s*end/s);
  assert.match(css, /\.training-submit-action\s*\{\s*display:\s*block;\s*margin-top:\s*20px/);
  assert.match(css, /\.model-rollback-actions\s*\{\s*margin-top:\s*18px/);
  assert.match(mobileRules, /\.training-dataset-row\s*\{[^}]*grid-template-columns:\s*minmax\(0, 1fr\)/s);
});
