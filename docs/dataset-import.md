# Local dataset import

Inspectra provides a local-only import service for an explicitly selected folder or ordinary ZIP archive. It copies source files into managed storage; it does not train a model, connect to MongoDB, expose an HTTP upload endpoint, or authorize model activation.

## Supported layouts and state

Import supports the existing `train_only_anomaly` and `labeled_evaluation` DatasetSpec profiles. Dataset content may be at the imported content root or inside one immediate enclosing directory. Discovery is shallow. If no compatible root is found, import may still complete and records `not_found`; if several candidates exist, the receipt reports `ambiguous`. A trusted local caller can choose a safe relative root explicitly.

`import_status: completed` means the content was copied, inventoried, and atomically promoted. It does not mean `DatasetSpec` full decoding validation ran, training/calibration eligibility was met, labeled evaluation is eligible, or a model can be deployed. The receipt records those later states as not established. Task 3.2 owns persistent full-validation reporting.

## Managed layout and receipt

Given a configured managed root, imports are published under `imports/<generated-import-id>/`, with content under `content/` and `import_manifest.json` beside it. Temporary work is isolated under `.staging/<generated-import-id>/`; safe failure receipts are placed under `failures/`. User dataset display names are metadata only and never form a directory name. Existing import IDs are not replaced.

The portable receipt records schema, generated identifier, source type, profile, UTC creation time, selected relative root, configured limits, sorted relative file paths, sizes and SHA-256 values, a source-independent import-content fingerprint, ZIP source hash when applicable, root-discovery outcome, and explicit validation/eligibility boundaries. The import fingerprint covers every copied file's relative path, size and hash; it is distinct from DatasetSpec's image/mask content fingerprint. Local absolute source paths are omitted.

## Security and limits

Folder inputs are copied as regular files only. Links, junctions, reparse points, special entries, unsafe path components, case or Unicode collisions, source/managed overlap and source mutation observed during the copy are rejected. The service rechecks file identity and the inventory after copying. Filesystem changes can still race between checks and opens, particularly on Windows; this local tool does not claim race-proof handling against a concurrently hostile process.

The importer assumes a trusted local operator selects the source and controls the import process. Folder content is copied as bytes into newly created regular files; source hard-link relationships are not preserved. The importer does not set or verify operating-system permissions. Operators must restrict the managed root with appropriate filesystem ACLs so only intended users and processes can read or change imported content. These controls do not protect against a privileged or concurrently hostile local process.

ZIP central-directory entries are checked before extraction. Absolute, drive, UNC, traversal, backslash, reserved-name, ADS, trailing-dot/space, duplicate/colliding, symlink, special-file, encrypted and unsupported-compression entries are rejected. Only stored and deflated entries are accepted. Entry bytes are streamed with actual per-file and aggregate limits, and Python's ZIP reader validates CRCs as entries are consumed. Nested archives are retained as ordinary files and are never recursively extracted.

Default quotas are 20 GiB input archive, 100,000 entries, 80,000 files, 8 GiB per file, 50 GiB total uncompressed/copy bytes, compression ratio 200, path length 240 characters, depth 32 and a 2 GiB free-space reserve. These are explicit initial bounds, not a statement that every host has that capacity; operators may raise them for a trusted larger import after checking storage. The service checks declared and observed sizes. Storage availability may change during a long copy.

Limits and the free-space reserve apply per import. The importer does not reserve aggregate storage across concurrent imports or impose a process-wide concurrency limit. A calling application must limit concurrent jobs and enforce any shared upload/storage quota; these are prerequisites for a future application upload path.

Staging and final imports are siblings on the managed filesystem. Promotion uses a same-volume rename, so consumers see either a complete import directory or none on the supported Windows deployment. On other operating systems the importer fails closed with `ATOMIC_PROMOTION_UNAVAILABLE` until a no-replace directory promotion is separately verified. This is atomic visibility, not a promise of persistence after sudden power loss. Failed task-owned staging is removed only after its ownership marker and containment are checked; a compact failure receipt is retained. Interrupted imports that never reach the handled failure path may leave an untrusted staging directory for explicit operator review; this tool does not resume or automatically delete stale staging.

## CLI

Run from the repository root with the supported Python environment:

```powershell
$env:PYTHONPATH = "src;."
$env:PYTHONDONTWRITEBYTECODE = "1"
python scripts/import_dataset.py `
  --source-folder <local-folder> `
  --managed-root <managed-storage> `
  --dataset-name "Line A samples" `
  --profile train_only_anomaly
```

For ZIP input, replace `--source-folder` with `--source-zip <archive.zip>`. Exactly one source option is required. `--dataset-root-relative` selects a known safe root inside imported content when shallow discovery is ambiguous. Quotas can be overridden with the corresponding `--max-*` options. JSON output is printed by default; `--output-json` must point outside both source and managed storage. Import errors return a nonzero exit code and structured issue code.

The operation is a trusted local filesystem capability. A future browser/API integration must not treat a client-provided server path as authorization. Uploaded bytes must first enter controlled staging under application-enforced ownership, authentication and quotas. A stored manifest cannot authorize itself, and import completion never authorizes training or deployment.

## Scope

Task 3.1 establishes import and provenance only. Task 3.2 must consume the imported root and existing DatasetSpec validator, then record full validation, mutation/revalidation state and eligibility. Windows behavior is the verified target; POSIX runtime and filesystem semantics require separate verification.
