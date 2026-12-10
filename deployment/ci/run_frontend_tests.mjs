import { readdirSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repositoryRoot = resolve(scriptDir, "../..");
const frontendDir = resolve(repositoryRoot, "frontend");
const testsDir = resolve(frontendDir, "tests");
const nodeVersion = process.versions.node;

if (Number(nodeVersion.split(".")[0]) !== 24) {
  console.error(`Expected Node.js 24.x; found ${nodeVersion}`);
  process.exit(1);
}

function findTestFiles(directory, relativeDirectory = "") {
  return readdirSync(directory, { withFileTypes: true })
    .sort((left, right) => (left.name < right.name ? -1 : left.name > right.name ? 1 : 0))
    .flatMap((entry) => {
      const relativePath = join(relativeDirectory, entry.name);
      const absolutePath = resolve(directory, entry.name);
      if (entry.isDirectory()) return findTestFiles(absolutePath, relativePath);
      return entry.isFile() && entry.name.endsWith(".test.mjs") ? [`tests/${relativePath}`] : [];
    });
}

let testFiles;
try {
  testFiles = findTestFiles(testsDir);
} catch (error) {
  console.error(`Unable to read frontend test inventory at ${testsDir}: ${error.message}`);
  process.exit(1);
}

if (testFiles.length === 0) {
  console.error(`No frontend test modules found in ${testsDir}`);
  process.exit(1);
}

console.log(`Node.js: ${nodeVersion}`);
console.log(`Frontend test modules: ${testFiles.length}`);
const result = spawnSync(
  process.execPath,
  ["--test", "--test-reporter=spec", ...testFiles],
  { cwd: frontendDir, encoding: "utf8", env: { ...process.env, NO_COLOR: "1" }, maxBuffer: 16 * 1024 * 1024 },
);

if (result.error) {
  console.error(`Unable to start Node.js test runner: ${result.error.message}`);
  process.exit(1);
}

if (result.stdout) process.stdout.write(result.stdout);
if (result.stderr) process.stderr.write(result.stderr);
if (result.status !== 0) process.exit(result.status ?? 1);

const summary = Object.fromEntries(
  ["tests", "pass", "fail", "cancelled", "skipped", "todo"].map((key) => {
    const match = result.stdout.match(new RegExp(`^ℹ ${key} (\\d+)$`, "m"));
    return [key, match ? Number(match[1]) : null];
  }),
);

if (Object.values(summary).some((count) => count === null) || summary.tests < 1) {
  console.error("Node test runner did not emit a complete non-empty summary.");
  process.exit(1);
}

if (summary.pass !== summary.tests || summary.fail !== 0 || summary.cancelled !== 0 || summary.skipped !== 0 || summary.todo !== 0) {
  console.error(`Frontend test acceptance failed: ${JSON.stringify(summary)}`);
  process.exit(1);
}
