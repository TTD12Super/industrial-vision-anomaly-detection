# Training management interface

The frontend includes an administrator page for managed dataset import and validation, queued training jobs, progress and logs, controlled evaluation, model registry inspection, and isolated activation requests. The administrator bearer token is held in page memory only and is not saved to browser storage.

The management API is under `/api/v3` and is disabled unless `INSPECTRA_ADMIN_TOKEN` is configured and trusted backend code attaches a `TrainingManagementServices` bundle to the FastAPI application. Without that service composition the API returns a safe `503`; this repository's current application startup does not yet compose the bundle, so the management panel is not operational in the regular deployment.

When service composition is provided by a controlled local deployment, keep it bound to a trusted network, use a unique token of at least 32 printable non-space ASCII characters, and configure managed imports, SQLite job storage, worker storage, registry storage, and evaluation output as separate writable directories. Do not point these paths at frozen model artifacts, source datasets, the regular prediction directory, or live application history.

Training submissions are queued through the management API and are not run synchronously by an HTTP request. Dataset import is limited by the configured importer quotas. Generic candidates remain unauthorized for deployment; evaluation evidence and runtime activation are separate gates. The current job dispatcher restart and process-safety acceptance remains incomplete, so do not expose this interface as a public upload or production model-management service.
