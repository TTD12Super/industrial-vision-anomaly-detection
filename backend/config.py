"""Typed, redacted deployment configuration for the Inspectra API.

Precedence is process environment, selected literal KEY=value file, then safe
defaults. This module never executes or expands environment-file values.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


class ConfigurationError(ValueError):
    """Invalid or conflicting deployment configuration."""


ENV_KEYS = frozenset({
    "APP_HOST", "APP_PORT", "CORS_ORIGINS", "MAX_UPLOAD_SIZE_MB",
    "INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB",
    "INSPECTRA_DATASET_IMPORT_MAX_FILE_MB",
    "INSPECTRA_DATASET_IMPORT_MAX_TOTAL_MB", "BANK_DIR",
    "INSPECTRA_EXACT_KNN_ARTIFACT_DIR", "MVTEC_PIPELINE_ARTIFACT_DIR",
    "INSPECTRA_LOCALIZATION_METHOD", "PATCHCORE_LOCALIZATION_ARTIFACT_DIR",
    "PREDICTIONS_DIR", "MONGODB_URI", "MONGODB_DATABASE", "MONGODB_COLLECTION",
    "MONGODB_TIMEOUT_MS", "INSPECTRA_PYTHON", "INSPECTRA_FRONTEND_HOST",
    "INSPECTRA_FRONTEND_PORT", "INSPECTRA_ADMIN_TOKEN",
    "INSPECTRA_ADMIN_ACCESS_MODE",
    "INSPECTRA_DEPLOYMENT_MODE", "INSPECTRA_ACCESS_ISSUER", "INSPECTRA_ACCESS_AUDIENCE",
    "INSPECTRA_ACCESS_OPERATOR_EMAILS", "INSPECTRA_ACCESS_ADMIN_EMAILS",
    "INSPECTRA_ACCESS_READINESS_SERVICE_IDS",
    "INSPECTRA_ALLOWED_BROWSER_ORIGINS", "INSPECTRA_MAX_CONCURRENT_INFERENCE",
    "INSPECTRA_MAX_IMAGE_PIXELS",
    "INSPECTRA_TRAINING_MANAGEMENT_ENABLED", "INSPECTRA_TRAINING_MANAGEMENT_ROOT",
    "INSPECTRA_TRAINING_DINO_CACHE_DIR", "INSPECTRA_TRAINING_NAMESPACE",
    "INSPECTRA_TRAINING_DISPATCH_POLL_MS", "INSPECTRA_TRAINING_ACTIVATION_ALLOWLIST",
})
ALIASES = {"INSPECTRA_EXACT_KNN_ARTIFACT_DIR": "MVTEC_PIPELINE_ARTIFACT_DIR"}


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse the repository's deliberately small, non-executable env format."""
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ConfigurationError("Selected environment file is missing, unreadable, or not UTF-8.") from exc
    values: dict[str, str] = {}
    for line_no, line in enumerate(lines, 1):
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)", item)
        if not match:
            raise ConfigurationError(f"Environment file line {line_no} is invalid; use KEY=value.")
        key, raw = match.groups()
        if key not in ENV_KEYS:
            raise ConfigurationError(f"Environment file line {line_no} uses unsupported key {key}.")
        if key in values:
            raise ConfigurationError(f"Environment file declares {key} more than once.")
        value = raw.strip()
        if value.startswith(("'", '"')) or value.endswith(("'", '"')):
            if len(value) < 2 or value[0] not in "'\"" or value[-1] != value[0]:
                raise ConfigurationError(f"Environment file line {line_no} has unbalanced quotes.")
            value = value[1:-1]
        values[key] = value
    return values


def _effective_values(
    environ: dict[str, str], project_root: Path, env_file: Path | None = None
) -> tuple[dict[str, str], dict[str, str], Path | None]:
    selector = environ.get("INSPECTRA_ENV_FILE")
    selected: Path | None
    explicit = selector is not None
    if explicit:
        if not selector.strip():
            raise ConfigurationError("INSPECTRA_ENV_FILE is explicitly set but empty.")
        selected = Path(selector).expanduser()
        if not selected.is_absolute():
            selected = project_root / selected
        selected = selected.resolve(strict=False)
        if not selected.is_file():
            raise ConfigurationError("The explicitly selected environment file is missing or unreadable.")
    elif env_file is not None:
        selected = env_file.expanduser()
        if not selected.is_absolute():
            selected = project_root / selected
        selected = selected.resolve(strict=False)
        if not selected.is_file():
            raise ConfigurationError("The explicitly selected environment file is missing or unreadable.")
    else:
        selected = (project_root / ".env").resolve(strict=False)
        if not selected.exists():
            selected = None

    file_values = parse_env_file(selected) if selected is not None else {}
    process_values = {key: value for key, value in environ.items() if key in ENV_KEYS}
    values = dict(file_values)
    sources = {key: f"env_file:{selected.name}" for key in file_values}
    # A process-level canonical/legacy artifact setting overrides the file as
    # one setting, while conflicting names at the same precedence fail closed.
    for canonical, legacy in ALIASES.items():
        proc = {key: process_values[key] for key in (canonical, legacy) if key in process_values}
        if len(set(proc.values())) > 1:
            raise ConfigurationError(f"Conflicting process values for {canonical} and its legacy alias.")
        file_pair = {key: file_values[key] for key in (canonical, legacy) if key in file_values}
        if len(set(file_pair.values())) > 1:
            raise ConfigurationError(f"Conflicting environment-file values for {canonical} and its legacy alias.")
        if proc:
            for key in (canonical, legacy):
                values.pop(key, None)
                sources.pop(key, None)
            values[canonical] = next(iter(proc.values()))
            sources[canonical] = "process_environment"
        elif file_pair:
            values[canonical] = next(iter(file_pair.values()))
            sources[canonical] = f"env_file:{selected.name}" if selected else "safe_default"
            values.pop(legacy, None)
            sources.pop(legacy, None)
    for key, value in process_values.items():
        if key in ALIASES.values() or key in ALIASES:
            continue
        values[key] = value
        sources[key] = "process_environment"
    return values, sources, selected


def _resolve_path(value: str, root: Path, setting: str) -> Path:
    if not value.strip():
        raise ConfigurationError(f"{setting} is explicitly empty.")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    # Resolve existing redirections without requiring an artifact to exist.
    resolved = path.resolve(strict=False)
    probe = path
    while probe != probe.parent:
        try:
            attributes = getattr(probe.lstat(), "st_file_attributes", 0)
        except FileNotFoundError:
            attributes = 0
        except OSError as exc:
            raise ConfigurationError(f"{setting} path cannot be inspected safely.") from exc
        if probe.is_symlink() or attributes & 0x400:
            raise ConfigurationError(f"{setting} traverses a symbolic link or filesystem redirection.")
        probe = probe.parent
    if resolved.exists() and not resolved.is_dir():
        raise ConfigurationError(f"{setting} is a file, not a directory.")
    return resolved


def _positive_int(raw: str, name: str, maximum: int | None = None) -> int:
    try:
        value = int(raw, 10)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be a base-10 integer.") from exc
    if value < 1 or (maximum is not None and value > maximum):
        bound = f"1 through {maximum}" if maximum is not None else "a positive integer"
        raise ConfigurationError(f"{name} must be {bound}.")
    return value


def _validate_host(value: str, name: str) -> str:
    host = value.strip()
    if not host or host != value or any(ch in host for ch in "/\\?#@ "):
        raise ConfigurationError(f"{name} must be a hostname or IP address.")
    if host in {"0.0.0.0", "::", "localhost"}:
        return host
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        if len(host) > 253 or not re.fullmatch(r"(?i)[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", host):
            raise ConfigurationError(f"{name} must be a hostname or IP address.")
        if any(not part or len(part) > 63 or part.startswith("-") or part.endswith("-") for part in host.split(".")):
            raise ConfigurationError(f"{name} must be a hostname or IP address.")
        return host


def _validate_mongo_uri(value: str) -> str:
    if not value or any(ch in value for ch in "\r\n\x00"):
        raise ConfigurationError("MONGODB_URI must be a nonempty MongoDB connection URI.")
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in {"mongodb", "mongodb+srv"} or not parsed.hostname:
            raise ValueError
        _ = parsed.port
    except ValueError as exc:
        raise ConfigurationError("MONGODB_URI must use mongodb:// or mongodb+srv:// with a valid host/port.") from exc
    return value


def _cors_origins(raw: str) -> list[str]:
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    for origin in origins:
        if origin == "*":
            raise ConfigurationError("Credentialed CORS cannot use a wildcard origin.")
        try:
            parsed = urlsplit(origin)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
                raise ValueError
            _ = parsed.port
        except ValueError as exc:
            raise ConfigurationError("CORS_ORIGINS must be comma-separated HTTP(S) origins.") from exc
    return origins


@dataclass(frozen=True)
class Settings:
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:5173"])
    max_upload_size_mb: int = 10
    dataset_import_max_archive_mb: int = 10
    dataset_import_max_file_mb: int = 10
    dataset_import_max_total_mb: int = 10
    bank_dir: Path = field(default_factory=lambda: _project_root() / "artifacts" / "dinov2_knn" / "banks")
    exact_knn_artifact_dir: Path = field(default_factory=lambda: _project_root() / "artifacts" / "production" / "mvtec_ad_candidate_20261126T153603Z")
    localization_method: str = "disabled"
    patchcore_localization_artifact_dir: Path = field(default_factory=lambda: _project_root() / "artifacts" / "production" / "patchcore_localization")
    predictions_dir: Path = field(default_factory=lambda: _project_root() / "artifacts" / "predictions")
    mongodb_uri: str = field(default="mongodb://localhost:27017", repr=False)
    mongodb_database: str = "industrial_anomaly_detection"
    mongodb_collection: str = "detections"
    mongodb_timeout_ms: int = 2000
    frontend_host: str = "localhost"
    frontend_port: int = 5173
    python_executable: str | None = None
    training_admin_token: str | None = field(default=None, repr=False)
    training_admin_access_mode: str = "local"
    deployment_mode: str = "trusted_local"
    access_issuer: str | None = None
    access_audience: str | None = field(default=None, repr=False)
    access_operator_emails: tuple[str, ...] = ()
    access_admin_emails: tuple[str, ...] = ()
    access_readiness_service_ids: tuple[str, ...] = ()
    allowed_browser_origins: tuple[str, ...] = ()
    max_concurrent_inference: int = 1
    max_image_pixels: int = 40_000_000
    training_management_enabled: bool = False
    training_management_root: Path | None = None
    training_dino_cache_dir: Path | None = None
    training_namespace: str = "inspectra-local"
    training_dispatch_poll_ms: int = 250
    training_activation_allowlist: tuple[tuple[str, str, str, str], ...] = ()
    env_file: Path | None = None
    sources: dict[str, str] = field(default_factory=dict, repr=False, compare=False)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def dataset_import_max_archive_bytes(self) -> int:
        return self.dataset_import_max_archive_mb * 1024 * 1024

    @property
    def dataset_import_max_file_bytes(self) -> int:
        return self.dataset_import_max_file_mb * 1024 * 1024

    @property
    def dataset_import_max_total_bytes(self) -> int:
        return self.dataset_import_max_total_mb * 1024 * 1024

    @property
    def dataset_import_max_request_bytes(self) -> int:
        # Reserve a fixed, bounded allowance for multipart headers and form fields.
        return self.dataset_import_max_archive_bytes + 1024 * 1024

    @property
    def mvtec_pipeline_artifact_dir(self) -> Path:
        """Compatibility property; new consumers should use the generic name."""
        return self.exact_knn_artifact_dir


def build_settings(
    environ: dict[str, str] | None = None,
    *,
    project_root: Path | None = None,
    env_file: Path | None = None,
) -> Settings:
    """Build and validate settings, with injectable sources for tests."""
    env = dict(os.environ if environ is None else environ)
    root = (project_root or _project_root()).resolve()
    values, sources, selected_file = _effective_values(env, root, env_file)

    def text(name: str, default: str) -> str:
        if name not in values:
            sources.setdefault(name, "safe_default")
            return default
        return values[name]

    host = _validate_host(text("APP_HOST", "127.0.0.1"), "APP_HOST")
    front_host = _validate_host(text("INSPECTRA_FRONTEND_HOST", "localhost"), "INSPECTRA_FRONTEND_HOST")
    port = _positive_int(text("APP_PORT", "8000"), "APP_PORT", 65535)
    front_port = _positive_int(text("INSPECTRA_FRONTEND_PORT", "5173"), "INSPECTRA_FRONTEND_PORT", 65535)
    max_upload = _positive_int(text("MAX_UPLOAD_SIZE_MB", "10"), "MAX_UPLOAD_SIZE_MB", 128)
    for key in (
        "INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB",
        "INSPECTRA_DATASET_IMPORT_MAX_FILE_MB",
        "INSPECTRA_DATASET_IMPORT_MAX_TOTAL_MB",
    ):
        if key not in values:
            sources[key] = f"compatibility_default:{sources.get('MAX_UPLOAD_SIZE_MB', 'safe_default')}"
    dataset_archive = _positive_int(
        text("INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB", str(max_upload)),
        "INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB", 1024,
    )
    dataset_single_file = _positive_int(
        text("INSPECTRA_DATASET_IMPORT_MAX_FILE_MB", str(max_upload)),
        "INSPECTRA_DATASET_IMPORT_MAX_FILE_MB", 8192,
    )
    dataset_total = _positive_int(
        text("INSPECTRA_DATASET_IMPORT_MAX_TOTAL_MB", str(max_upload)),
        "INSPECTRA_DATASET_IMPORT_MAX_TOTAL_MB", 51200,
    )
    mongo_timeout = _positive_int(text("MONGODB_TIMEOUT_MS", "2000"), "MONGODB_TIMEOUT_MS")
    cors = _cors_origins(text("CORS_ORIGINS", "http://localhost:5173"))
    localization = text("INSPECTRA_LOCALIZATION_METHOD", "disabled").strip().lower()
    if localization not in {"disabled", "raw_patchcore"}:
        raise ConfigurationError("INSPECTRA_LOCALIZATION_METHOD must be 'disabled' or 'raw_patchcore'.")
    exact_value = text("INSPECTRA_EXACT_KNN_ARTIFACT_DIR", "artifacts/production/mvtec_ad_candidate_20261126T153603Z")
    exact_path = _resolve_path(exact_value, root, "INSPECTRA_EXACT_KNN_ARTIFACT_DIR")
    patch_path = _resolve_path(text("PATCHCORE_LOCALIZATION_ARTIFACT_DIR", "artifacts/production/patchcore_localization"), root, "PATCHCORE_LOCALIZATION_ARTIFACT_DIR")
    bank_path = _resolve_path(text("BANK_DIR", "artifacts/dinov2_knn/banks"), root, "BANK_DIR")
    predictions_path = _resolve_path(text("PREDICTIONS_DIR", "artifacts/predictions"), root, "PREDICTIONS_DIR")
    for output in (predictions_path,):
        for protected in (exact_path, patch_path, bank_path):
            if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
                raise ConfigurationError("PREDICTIONS_DIR must be separate from model artifact directories.")
    mongo_uri = _validate_mongo_uri(text("MONGODB_URI", "mongodb://localhost:27017"))
    db = text("MONGODB_DATABASE", "industrial_anomaly_detection")
    collection = text("MONGODB_COLLECTION", "detections")
    forbidden_db = set("./\\$*<>:|?\"\x00")
    if not db or any(ch in forbidden_db for ch in db):
        raise ConfigurationError("MONGODB_DATABASE is empty or contains unsupported characters.")
    if not collection or any(ch in forbidden_db for ch in collection):
        raise ConfigurationError("MONGODB_COLLECTION is empty or contains unsupported characters.")
    python = values.get("INSPECTRA_PYTHON")
    if python is not None and not python.strip():
        raise ConfigurationError("INSPECTRA_PYTHON is explicitly empty.")
    if python is not None:
        sources.setdefault("INSPECTRA_PYTHON", "process_environment" if "INSPECTRA_PYTHON" in env else f"env_file:{selected_file.name if selected_file else '.env'}")
    admin_token = values.get("INSPECTRA_ADMIN_TOKEN")
    if admin_token is not None and (len(admin_token) < 32 or any(ord(ch) < 33 or ord(ch) > 126 for ch in admin_token)):
        raise ConfigurationError("INSPECTRA_ADMIN_TOKEN must be at least 32 printable non-space ASCII characters.")
    admin_access_mode = text("INSPECTRA_ADMIN_ACCESS_MODE", "local").strip().lower()
    if admin_access_mode not in {"local", "protected_https"}:
        raise ConfigurationError("INSPECTRA_ADMIN_ACCESS_MODE must be 'local' or 'protected_https'.")
    enabled_raw = text("INSPECTRA_TRAINING_MANAGEMENT_ENABLED", "false").strip().lower()
    if enabled_raw not in {"true", "false"}:
        raise ConfigurationError("INSPECTRA_TRAINING_MANAGEMENT_ENABLED must be 'true' or 'false'.")
    management_enabled = enabled_raw == "true"
    if admin_access_mode == "protected_https" and not management_enabled:
        raise ConfigurationError("protected_https administrator access requires INSPECTRA_TRAINING_MANAGEMENT_ENABLED=true.")
    deployment_mode = text("INSPECTRA_DEPLOYMENT_MODE", "trusted_local").strip().lower()
    if deployment_mode not in {"trusted_local", "protected_cloud"}:
        raise ConfigurationError("INSPECTRA_DEPLOYMENT_MODE must be 'trusted_local' or 'protected_cloud'.")
    if deployment_mode == "trusted_local" and host not in {"localhost", "127.0.0.1", "::1"}:
        raise ConfigurationError("trusted_local mode must bind APP_HOST to a loopback address.")
    if deployment_mode == "protected_cloud" and host not in {"0.0.0.0", "::"}:
        raise ConfigurationError("protected_cloud must bind APP_HOST to the private container interface; keep the backend port unpublished.")
    access_issuer = text("INSPECTRA_ACCESS_ISSUER", "").strip().rstrip("/") or None
    access_audience = text("INSPECTRA_ACCESS_AUDIENCE", "").strip() or None
    def identity_list(name: str) -> tuple[str, ...]:
        raw = text(name, "[]")
        try:
            values = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"{name} must be a JSON array of email addresses.") from exc
        if not isinstance(values, list) or any(not isinstance(item, str) or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", item) for item in values):
            raise ConfigurationError(f"{name} must be a JSON array of email addresses.")
        normalized = tuple(item.strip().lower() for item in values)
        if len(set(normalized)) != len(normalized):
            raise ConfigurationError(f"{name} must not contain duplicate email addresses.")
        return normalized
    access_operator_emails = identity_list("INSPECTRA_ACCESS_OPERATOR_EMAILS")
    access_admin_emails = identity_list("INSPECTRA_ACCESS_ADMIN_EMAILS")
    try:
        service_ids = json.loads(text("INSPECTRA_ACCESS_READINESS_SERVICE_IDS", "[]"))
    except json.JSONDecodeError as exc:
        raise ConfigurationError("INSPECTRA_ACCESS_READINESS_SERVICE_IDS must be a JSON array.") from exc
    if (not isinstance(service_ids, list)
            or any(not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}\.access", item)
                   for item in service_ids)
            or len(set(service_ids)) != len(service_ids)):
        raise ConfigurationError("INSPECTRA_ACCESS_READINESS_SERVICE_IDS must contain unique Access client IDs.")
    access_readiness_service_ids = tuple(service_ids)
    if not set(access_admin_emails).issubset(access_operator_emails):
        raise ConfigurationError("Every INSPECTRA_ACCESS_ADMIN_EMAILS identity must also be an operator.")
    if deployment_mode == "protected_cloud":
        if admin_access_mode != "protected_https":
            raise ConfigurationError("protected_cloud requires INSPECTRA_ADMIN_ACCESS_MODE=protected_https.")
        if not access_issuer or not access_audience or not access_operator_emails or not access_admin_emails:
            raise ConfigurationError("protected_cloud requires Access issuer, audience, operator identities, and administrator identities.")
        parsed_issuer = urlsplit(access_issuer)
        if parsed_issuer.scheme != "https" or not parsed_issuer.hostname or parsed_issuer.path or parsed_issuer.query or parsed_issuer.fragment:
            raise ConfigurationError("INSPECTRA_ACCESS_ISSUER must be an HTTPS origin.")
        if not re.fullmatch(r"[A-Za-z0-9_-]{8,256}", access_audience):
            raise ConfigurationError("INSPECTRA_ACCESS_AUDIENCE has an invalid format.")
    origins_raw = text("INSPECTRA_ALLOWED_BROWSER_ORIGINS", "")
    browser_origins = tuple(_cors_origins(origins_raw)) if origins_raw else ()
    if deployment_mode == "protected_cloud" and not browser_origins:
        raise ConfigurationError("protected_cloud requires INSPECTRA_ALLOWED_BROWSER_ORIGINS for same-origin mutation checks.")
    if deployment_mode == "protected_cloud" and set(browser_origins) != set(cors):
        raise ConfigurationError("protected_cloud requires CORS_ORIGINS to exactly match INSPECTRA_ALLOWED_BROWSER_ORIGINS.")
    max_concurrent_inference = _positive_int(text("INSPECTRA_MAX_CONCURRENT_INFERENCE", "1"), "INSPECTRA_MAX_CONCURRENT_INFERENCE", 4)
    max_image_pixels = _positive_int(text("INSPECTRA_MAX_IMAGE_PIXELS", "40000000"), "INSPECTRA_MAX_IMAGE_PIXELS", 100_000_000)
    management_root = None
    dino_cache = None
    namespace = text("INSPECTRA_TRAINING_NAMESPACE", "inspectra-local")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", namespace):
        raise ConfigurationError("INSPECTRA_TRAINING_NAMESPACE must be a safe 1–64 character identifier.")
    dispatch_poll_ms = _positive_int(text("INSPECTRA_TRAINING_DISPATCH_POLL_MS", "250"),
                                     "INSPECTRA_TRAINING_DISPATCH_POLL_MS", 5000)
    allowlist_raw = text("INSPECTRA_TRAINING_ACTIVATION_ALLOWLIST", "[]")
    try:
        raw_bindings = json.loads(allowlist_raw)
    except json.JSONDecodeError as exc:
        raise ConfigurationError("INSPECTRA_TRAINING_ACTIVATION_ALLOWLIST must be a JSON array.") from exc
    if not isinstance(raw_bindings, list):
        raise ConfigurationError("INSPECTRA_TRAINING_ACTIVATION_ALLOWLIST must be a JSON array.")
    bindings: list[tuple[str, str, str, str]] = []
    seen_bindings: set[tuple[str, str]] = set()
    for item in raw_bindings:
        if (not isinstance(item, dict) or set(item) != {"model_id", "version_id", "exact_knn_manifest_sha256", "raw_patchcore_manifest_sha256"}
                or any(not isinstance(item.get(name), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", item[name])
                       for name in ("model_id", "version_id"))
                or any(not isinstance(item.get(name), str) or not re.fullmatch(r"[0-9a-f]{64}", item[name])
                       for name in ("exact_knn_manifest_sha256", "raw_patchcore_manifest_sha256"))):
            raise ConfigurationError("Training activation allowlist contains an invalid exact-version binding.")
        key = (item["model_id"], item["version_id"])
        if key in seen_bindings:
            raise ConfigurationError("Training activation allowlist contains a duplicate model version.")
        seen_bindings.add(key)
        bindings.append((item["model_id"], item["version_id"],
                         item["exact_knn_manifest_sha256"], item["raw_patchcore_manifest_sha256"]))
    if management_enabled:
        if not admin_token:
            raise ConfigurationError("Enabled training management requires INSPECTRA_ADMIN_TOKEN.")
        root_value = values.get("INSPECTRA_TRAINING_MANAGEMENT_ROOT")
        cache_value = values.get("INSPECTRA_TRAINING_DINO_CACHE_DIR")
        if not root_value or not cache_value:
            raise ConfigurationError("Enabled training management requires its isolated data root and DINO cache path.")
        management_root = _resolve_path(root_value, root, "INSPECTRA_TRAINING_MANAGEMENT_ROOT")
        dino_cache = _resolve_path(cache_value, root, "INSPECTRA_TRAINING_DINO_CACHE_DIR")
        protected_roots = (root, exact_path, patch_path, bank_path, predictions_path)
        if any(management_root == item or management_root.is_relative_to(item) or item.is_relative_to(management_root)
               for item in protected_roots):
            raise ConfigurationError("Training management storage must be isolated from the repository and configured runtime resources.")
        if any(dino_cache == item or dino_cache.is_relative_to(item) or item.is_relative_to(dino_cache)
               for item in (management_root, root)):
            raise ConfigurationError("Training DINO cache must be separate from management data and the repository.")
    for name in ALIASES:
        if name in values:
            sources.setdefault(name, sources.get(name, "safe_default"))
    return Settings(
        app_host=host, app_port=port, cors_origins=cors, max_upload_size_mb=max_upload,
        dataset_import_max_archive_mb=dataset_archive,
        dataset_import_max_file_mb=dataset_single_file,
        dataset_import_max_total_mb=dataset_total,
        bank_dir=bank_path, exact_knn_artifact_dir=exact_path,
        localization_method=localization, patchcore_localization_artifact_dir=patch_path,
        predictions_dir=predictions_path, mongodb_uri=mongo_uri, mongodb_database=db,
        mongodb_collection=collection, mongodb_timeout_ms=mongo_timeout,
        frontend_host=front_host, frontend_port=front_port, python_executable=python,
        training_admin_token=admin_token, training_admin_access_mode=admin_access_mode,
        deployment_mode=deployment_mode, access_issuer=access_issuer, access_audience=access_audience,
        access_operator_emails=access_operator_emails, access_admin_emails=access_admin_emails,
        access_readiness_service_ids=access_readiness_service_ids,
        allowed_browser_origins=browser_origins, max_concurrent_inference=max_concurrent_inference,
        max_image_pixels=max_image_pixels,
        training_management_enabled=management_enabled,
        training_management_root=management_root, training_dino_cache_dir=dino_cache,
        training_namespace=namespace, training_dispatch_poll_ms=dispatch_poll_ms,
        training_activation_allowlist=tuple(bindings), env_file=selected_file, sources=sources,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return validated settings for the active process."""
    return build_settings()


def configuration_diagnostics(settings: Settings | None = None) -> dict[str, object]:
    """Return local-safe effective settings; never return connection secrets."""
    cfg = settings or get_settings()
    return {
        "valid": True,
        "precedence": ["process_environment", "selected_environment_file", "safe_defaults"],
        "environment_file": cfg.env_file.name if cfg.env_file else None,
        "settings": {
            "APP_HOST": {"value": cfg.app_host, "source": cfg.sources.get("APP_HOST", "safe_default")},
            "APP_PORT": {"value": cfg.app_port, "source": cfg.sources.get("APP_PORT", "safe_default")},
            "CORS_ORIGINS": {"value": cfg.cors_origins, "source": cfg.sources.get("CORS_ORIGINS", "safe_default")},
            "MAX_UPLOAD_SIZE_MB": {"value": cfg.max_upload_size_mb, "source": cfg.sources.get("MAX_UPLOAD_SIZE_MB", "safe_default")},
            "INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB": {"value": cfg.dataset_import_max_archive_mb, "source": cfg.sources.get("INSPECTRA_DATASET_IMPORT_MAX_ARCHIVE_MB", "safe_default")},
            "INSPECTRA_DATASET_IMPORT_MAX_FILE_MB": {"value": cfg.dataset_import_max_file_mb, "source": cfg.sources.get("INSPECTRA_DATASET_IMPORT_MAX_FILE_MB", "safe_default")},
            "INSPECTRA_DATASET_IMPORT_MAX_TOTAL_MB": {"value": cfg.dataset_import_max_total_mb, "source": cfg.sources.get("INSPECTRA_DATASET_IMPORT_MAX_TOTAL_MB", "safe_default")},
            "BANK_DIR": {"value": str(cfg.bank_dir), "source": cfg.sources.get("BANK_DIR", "safe_default")},
            "INSPECTRA_EXACT_KNN_ARTIFACT_DIR": {"value": str(cfg.exact_knn_artifact_dir), "source": cfg.sources.get("INSPECTRA_EXACT_KNN_ARTIFACT_DIR", "safe_default")},
            "INSPECTRA_LOCALIZATION_METHOD": {"value": cfg.localization_method, "source": cfg.sources.get("INSPECTRA_LOCALIZATION_METHOD", "safe_default")},
            "PATCHCORE_LOCALIZATION_ARTIFACT_DIR": {"value": str(cfg.patchcore_localization_artifact_dir), "source": cfg.sources.get("PATCHCORE_LOCALIZATION_ARTIFACT_DIR", "safe_default")},
            "PREDICTIONS_DIR": {"value": str(cfg.predictions_dir), "source": cfg.sources.get("PREDICTIONS_DIR", "safe_default")},
            "MONGODB_URI": {"value": "configured; credentials redacted", "source": cfg.sources.get("MONGODB_URI", "safe_default")},
            "MONGODB_DATABASE": {"value": cfg.mongodb_database, "source": cfg.sources.get("MONGODB_DATABASE", "safe_default")},
            "MONGODB_COLLECTION": {"value": cfg.mongodb_collection, "source": cfg.sources.get("MONGODB_COLLECTION", "safe_default")},
            "MONGODB_TIMEOUT_MS": {"value": cfg.mongodb_timeout_ms, "source": cfg.sources.get("MONGODB_TIMEOUT_MS", "safe_default")},
            "INSPECTRA_FRONTEND_HOST": {"value": cfg.frontend_host, "source": cfg.sources.get("INSPECTRA_FRONTEND_HOST", "safe_default")},
            "INSPECTRA_FRONTEND_PORT": {"value": cfg.frontend_port, "source": cfg.sources.get("INSPECTRA_FRONTEND_PORT", "safe_default")},
            "INSPECTRA_PYTHON": {"value": "configured" if cfg.python_executable else None, "source": cfg.sources.get("INSPECTRA_PYTHON", "safe_default")},
            "INSPECTRA_ADMIN_TOKEN": {"value": "configured; redacted" if cfg.training_admin_token else None, "source": cfg.sources.get("INSPECTRA_ADMIN_TOKEN", "safe_default")},
            "INSPECTRA_ADMIN_ACCESS_MODE": {"value": cfg.training_admin_access_mode, "source": cfg.sources.get("INSPECTRA_ADMIN_ACCESS_MODE", "safe_default")},
            "INSPECTRA_DEPLOYMENT_MODE": {"value": cfg.deployment_mode, "source": cfg.sources.get("INSPECTRA_DEPLOYMENT_MODE", "safe_default")},
            "INSPECTRA_ACCESS_ISSUER": {"value": cfg.access_issuer, "source": cfg.sources.get("INSPECTRA_ACCESS_ISSUER", "safe_default")},
            "INSPECTRA_ACCESS_AUDIENCE": {"value": "configured; redacted" if cfg.access_audience else None, "source": cfg.sources.get("INSPECTRA_ACCESS_AUDIENCE", "safe_default")},
            "INSPECTRA_ACCESS_OPERATOR_EMAILS": {"value": len(cfg.access_operator_emails), "source": cfg.sources.get("INSPECTRA_ACCESS_OPERATOR_EMAILS", "safe_default")},
            "INSPECTRA_ACCESS_ADMIN_EMAILS": {"value": len(cfg.access_admin_emails), "source": cfg.sources.get("INSPECTRA_ACCESS_ADMIN_EMAILS", "safe_default")},
            "INSPECTRA_ALLOWED_BROWSER_ORIGINS": {"value": list(cfg.allowed_browser_origins), "source": cfg.sources.get("INSPECTRA_ALLOWED_BROWSER_ORIGINS", "safe_default")},
            "INSPECTRA_MAX_CONCURRENT_INFERENCE": {"value": cfg.max_concurrent_inference, "source": cfg.sources.get("INSPECTRA_MAX_CONCURRENT_INFERENCE", "safe_default")},
            "INSPECTRA_MAX_IMAGE_PIXELS": {"value": cfg.max_image_pixels, "source": cfg.sources.get("INSPECTRA_MAX_IMAGE_PIXELS", "safe_default")},
        },
        "readiness": {
            "exact_knn_path_exists": cfg.exact_knn_artifact_dir.is_dir(),
            "patchcore_path_exists": cfg.patchcore_localization_artifact_dir.is_dir(),
            "localization_enabled": cfg.localization_method == "raw_patchcore",
            "artifacts_are_verified_or_authorized": False,
        },
        "note": "This configuration-only diagnostic does not verify manifests, initialize models, connect to MongoDB, or authorize artifacts.",
    }


def _main() -> int:
    try:
        print(json.dumps(configuration_diagnostics(), indent=2))
        return 0
    except ConfigurationError as exc:
        print(json.dumps({"valid": False, "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(_main())
