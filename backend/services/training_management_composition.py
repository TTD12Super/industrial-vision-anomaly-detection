"""Trusted, opt-in composition for local managed training operations.

The factory is called only by the application lifespan when the explicit
management switch is enabled. All mutable service state is placed below one
operator-selected root outside the repository and configured model/dataset
roots. It does not connect to MongoDB.
"""
from __future__ import annotations

import logging
import hashlib
import os
import threading
from pathlib import Path
from typing import Any

from backend.api.training_management import TrainingManagementServices
from backend.services.active_runtime_service import ActiveRuntimeService
from backend.services.lifecycle_admission import LifecycleClosed, LifecycleGate

logger = logging.getLogger(__name__)


class LocalTrainingDispatcher:
    """One bounded local dispatcher owning the configured worker namespace."""

    def __init__(self, manager: Any, *, namespace: str, poll_seconds: float,
                 lifecycle_gate: LifecycleGate | None = None) -> None:
        self.manager = manager
        self.context = _local_context(namespace)
        self.poll_seconds = poll_seconds
        self.lifecycle_gate = lifecycle_gate
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lease = None
        self._observer_failures: dict[str, tuple[str, str]] = {}

    def _observe_job(self, item: Any) -> None:
        job_id = str(getattr(item, "job_id", "unknown"))[:64]
        execution_id = "unknown"
        attempts = getattr(item, "attempts", ())
        if attempts:
            execution_id = str(attempts[-1].get("worker_execution_id", "unknown"))[:64]
        try:
            self.manager.refresh(self.context, job_id)
        except Exception as exc:
            code = str(getattr(exc, "code", type(exc).__name__))[:96]
            detail = str(getattr(exc, "message", type(exc).__name__))[:512]
            fingerprint = hashlib.sha256(detail.encode("utf-8", errors="replace")).hexdigest()[:12]
            current = (code, fingerprint)
            if self._observer_failures.get(job_id) != current:
                logger.warning("Training observer unresolved job=%s execution=%s code=%s detail_id=%s error_type=%s",
                               job_id, execution_id, code, fingerprint, type(exc).__name__)
                self._observer_failures[job_id] = current
            return
        previous = self._observer_failures.pop(job_id, None)
        if previous is not None:
            logger.info("Training observer recovered job=%s execution=%s previous_code=%s",
                        job_id, execution_id, previous[0])

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("training dispatcher is already started")
        lease = (self.lifecycle_gate.admit_internal(purposes={"release_maintenance"})
                 if self.lifecycle_gate is not None else None)
        if lease is not None:
            lease.__enter__()
        try:
            self.manager.recover(self.context)
            self.manager.reconcile_all(self.context)
            if self.lifecycle_gate is not None:
                gate_state = self.lifecycle_gate.state()
                if (gate_state.get("status") == "CLOSING"
                        and gate_state.get("purpose") == "release_maintenance"):
                    self.manager.certify_maintenance_quiescence(
                        self.context, storage_uuid=__import__("os").environ.get(
                            "INSPECTRA_STORAGE_UUID", ""))
        finally:
            if lease is not None:
                lease.__exit__(None, None, None)
        self._thread = threading.Thread(target=self._run, name="inspectra-training-dispatcher", daemon=False)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if self._lease is not None and self.lifecycle_gate is not None:
                    gate_state = self.lifecycle_gate.state()
                    if gate_state.get("status") == "CLOSING":
                        # A closed gate is the only point at which the observer
                        # may certify quiescence. Failure retains the active
                        # lease, so host shutdown cannot infer idleness.
                        records = self.manager.list(self.context, limit=100, offset=0)
                        for item in records:
                            if item.state in {"STARTING", "RUNNING", "CANCEL_REQUESTED"}:
                                self._observe_job(item)
                        self.manager.certify_maintenance_quiescence(
                            self.context, storage_uuid=__import__("os").environ.get(
                                "INSPECTRA_STORAGE_UUID", ""))
                        self._lease.__exit__(None, None, None)
                        self._lease = None
                        self._stop.wait(self.poll_seconds)
                        continue
                if self._lease is None and self.lifecycle_gate is not None:
                    lease = self.lifecycle_gate.admit()
                    lease.__enter__()
                    self._lease = lease
                records = self.manager.list(self.context, limit=100, offset=0)
                active = [item for item in records if item.state in {
                    "STARTING", "RUNNING", "CANCEL_REQUESTED", "UNRESOLVED",
                }]
                for item in active:
                    self._observe_job(item)
                if not active:
                    # A lease used to observe an earlier active job cannot
                    # authorize a later queued dispatch after host closure.
                    # Drop it and pass through the serialized OPEN check again
                    # immediately before starting any queued work.
                    if self._lease is not None:
                        self._lease.__exit__(None, None, None)
                        self._lease = None
                    if self.lifecycle_gate is not None:
                        lease = self.lifecycle_gate.admit()
                        lease.__enter__()
                        self._lease = lease
                    self.manager.dispatch_next(self.context)
                    records = self.manager.list(self.context, limit=100, offset=0)
                    active = [item for item in records if item.state in {
                        "STARTING", "RUNNING", "CANCEL_REQUESTED", "UNRESOLVED",
                    }]
                if self._lease is not None and not active:
                    self._lease.__exit__(None, None, None)
                    self._lease = None
            except LifecycleClosed:
                # Admission was denied. No lease was acquired by that attempt.
                pass
            except Exception as exc:
                # Keep an acquired lease when status is unknown. A host stop
                # must not infer idle from an unreadable gate or job registry.
                logger.warning("Training dispatcher iteration failed (%s).", type(exc).__name__)
            self._stop.wait(self.poll_seconds)

    def close(self, *, timeout_seconds: float) -> None:
        self._stop.set()
        try:
            records = self.manager.list(self.context, limit=100, offset=0)
        except Exception:
            records = ()
        for item in records:
            if item.state in {"STARTING", "RUNNING", "CANCEL_REQUESTED"}:
                try:
                    self.manager.cancel(self.context, item.job_id)
                    if item.attempts:
                        handle = self.manager._handles.get(item.attempts[-1]["worker_execution_id"])
                        if handle is not None:
                            handle.wait(timeout=timeout_seconds)
                except Exception as exc:
                    logger.warning("Training shutdown retained unresolved job state (%s).", type(exc).__name__)
        if self._thread is not None:
            self._thread.join(timeout=timeout_seconds)
            if self._thread.is_alive():
                raise RuntimeError("training dispatcher did not stop within its configured bound")
            self._thread = None
        if self._lease is not None:
            self._lease.__exit__(None, None, None)
            self._lease = None


class ActivationRuntimeProxy:
    """Route inference through one leased activation snapshot or frozen baseline."""

    def __init__(self, baseline: Any, activation: Any) -> None:
        self.baseline = baseline
        self.activation = activation

    def _current_runtime(self) -> Any:
        runtime = self.activation._runtime
        return self.baseline if runtime is None else runtime

    @property
    def context(self) -> Any | None:
        runtime = self._current_runtime()
        delegate = getattr(runtime, "delegate", runtime)
        return getattr(delegate, "context", None)

    @property
    def categories(self) -> list[str]:
        return list(getattr(self._current_runtime(), "categories", ()))

    def status(self) -> dict[str, Any]:
        runtime = self._current_runtime()
        status = dict(runtime.status())
        active = self.activation.status().get("active")
        status["active_model_version"] = active
        status["runtime_profile"] = "isolated_activation" if active or runtime is not self.baseline else status.get("runtime_profile")
        return status

    def infer(self, image_path: str | Path) -> dict[str, Any]:
        with self.activation.runtime_lease() as (runtime, _active):
            selected = self.baseline if runtime is None else runtime
            return selected.infer(image_path)

    def provenance(self, inference: dict[str, Any]) -> dict[str, Any]:
        context = self.context
        if context is None:
            return {}
        dataset = context.dataset_identity or {}
        return {
            "dataset_id": dataset.get("identifier") or dataset.get("dataset_id"),
            "dataset_fingerprint": dataset.get("content_fingerprint") or dataset.get("dataset_fingerprint"),
            "dataset_fingerprint_scope": dataset.get("fingerprint_scope"),
            "model_id": context.bundle_identity,
            "classifier_mode": context.classifier_mode,
            "category_source": inference.get("category_source"),
            "decision_manifest_sha256": context.bundle_identity,
            "localization_manifest_sha256": ActiveRuntimeService._localization_manifest_id(context)
                if isinstance(inference.get("localization"), dict)
                and inference["localization"].get("status") == "success" else None,
            "localization_pair_compatible": context.pair_compatible,
        }

    def initialize(self) -> bool:
        runtime = self._current_runtime()
        initialize = getattr(runtime, "initialize", None)
        if callable(initialize):
            initialize()
        return self.status().get("ready") is True

    def close(self) -> None:
        self.activation.close()
        self.baseline.close()


def _local_context(namespace: str):
    from mvtec_system.training_jobs import local_operator_context
    return local_operator_context("configured-local-administrator", namespace)


def compose_training_management(settings: Any) -> tuple[TrainingManagementServices, LocalTrainingDispatcher]:
    """Create real management services from validated opt-in Settings."""
    if not getattr(settings, "training_management_enabled", False):
        raise ValueError("training management composition requires its explicit enable switch")
    root = getattr(settings, "training_management_root", None)
    cache = getattr(settings, "training_dino_cache_dir", None)
    if root is None or cache is None or not settings.training_admin_token:
        raise ValueError("training management trusted roots and administrator credential are required")
    root = Path(root).resolve(strict=False)
    cache = Path(cache).resolve(strict=False)
    repository = Path(__file__).resolve().parents[2]
    protected_roots = [repository.resolve(strict=True)]
    artifact_roots = (
        Path(settings.exact_knn_artifact_dir).resolve(strict=False),
        Path(settings.patchcore_localization_artifact_dir).resolve(strict=False),
    )
    for artifact_root in artifact_roots:
        if artifact_root.exists():
            protected_roots.append(artifact_root.resolve(strict=True))
            for parent in artifact_root.parents:
                if (parent / "datasets").is_dir():
                    protected_roots.append(parent.resolve(strict=True))
                    break
    protected = tuple(dict.fromkeys(protected_roots))
    if any(root == item or root.is_relative_to(item) or item.is_relative_to(root) for item in protected):
        raise ValueError("training management root intersects a protected resource")
    if cache == root or cache.is_relative_to(root) or root.is_relative_to(cache):
        raise ValueError("DINO cache must be separate from mutable management storage")
    for path in (root, cache):
        current = path
        while current != current.parent:
            if current.is_symlink() or (hasattr(Path, "is_junction") and current.is_junction()):
                raise ValueError("training management path traverses a filesystem redirection")
            current = current.parent

    from mvtec_system.data.dataset_import import DatasetImportLimits
    from mvtec_system.data.managed_validation import DatasetValidationConfig
    from mvtec_system.training_jobs import TrainingJobManager, TrainingJobPolicy, TrainingJobRepository
    from mvtec_system.namespace_handoff import production_execution
    from mvtec_system.production_recovery import TICKET_NAME
    from mvtec_system.training_progress import TrainingProgressService
    from mvtec_system.training_worker import WorkerSupervisor, WorkerSupervisorConfig
    from mvtec_system.model_registry import ModelRegistry
    from mvtec_system.model_activation import ActivationPolicy, ModelActivationService
    from mvtec_system.training_evaluation import BoundedEvaluationExecutor, CandidateEvaluator

    managed = root / "managed"
    upload_root = root / "upload-staging"
    registry_root = root / "workers"
    recovered = (getattr(settings, "deployment_mode", "local") == "protected_cloud"
                 and os.path.lexists(root.parent / TICKET_NAME))
    worker_root = registry_root / settings.training_namespace if recovered else registry_root
    if recovered:
        # Resolve the authority before creating any destination directories.
        with production_execution(root / "jobs.sqlite", worker_root):
            repository = TrainingJobRepository(root / "jobs.sqlite")
    else:
        repository = TrainingJobRepository(root / "jobs.sqlite")
    candidates = worker_root / "candidates"
    for path in (root, managed, upload_root, worker_root, candidates, root / "evaluations"):
        path.mkdir(parents=True, exist_ok=True)

    archive_limit = settings.dataset_import_max_archive_bytes
    import_limits = DatasetImportLimits(
        max_input_bytes=archive_limit, max_files=1000, max_entries=2000,
        max_single_file_bytes=settings.dataset_import_max_file_bytes,
        max_total_bytes=settings.dataset_import_max_total_bytes,
        min_free_bytes=1024 * 1024 * 1024,
    )
    supervisor_config = WorkerSupervisorConfig(
        worker_root=worker_root, managed_root=managed, torch_hub_cache=cache,
        protected_roots=protected, python_executable=Path(settings.python_executable or __import__("sys").executable),
        cpu_threads=2,
    )
    supervisor = WorkerSupervisor(supervisor_config)
    lifecycle_gate = (LifecycleGate(root / "lifecycle")
                      if getattr(settings, "deployment_mode", "local") == "protected_cloud" else None)
    jobs = TrainingJobManager(
        repository, supervisor,
        policy=TrainingJobPolicy(maximum_queued_jobs=10, maximum_active_workers=1, maximum_attempts=3),
        namespace=settings.training_namespace, lifecycle_gate=lifecycle_gate, production_recovery=recovered,
    )
    progress = TrainingProgressService(jobs)
    registry = ModelRegistry(root / "registry.sqlite", registry_root)

    def encoder_factory(manifest: dict[str, Any]):
        from mvtec_system.core.dinov2 import DINOv2Config, SharedDINOv2
        raw = manifest.get("encoder", {})
        config = DINOv2Config(
            model_name=raw.get("model_name", "dinov2_vitb14"),
            model_revision=raw.get("model_revision", "7764ea0f912e53c92e82eb78a2a1631e92725fc8"),
            patch_feature_key=raw.get("patch_feature_key", "x_norm_patchtokens"),
            global_feature_key=raw.get("global_feature_key", "x_norm_clstoken"),
            image_size=tuple(raw.get("image_size", (256, 256))),
            mean=tuple(raw.get("mean", (0.485, 0.456, 0.406))),
            std=tuple(raw.get("std", (0.229, 0.224, 0.225))),
            l2_normalize_patches=raw.get("l2_normalize_patches", True),
            feature_layers=tuple(raw.get("feature_layers", ())),
        )
        return SharedDINOv2(config=config, torch_hub_dir=cache, offline=True)

    evaluator = CandidateEvaluator(encoder_factory, protected_roots=protected,
                                   evaluation_root=root / "evaluations")
    evaluation = BoundedEvaluationExecutor(evaluator, maximum_pending=1, lifecycle_gate=lifecycle_gate)
    allowlist = {
        (model_id, version_id): (exact_sha, patch_sha)
        for model_id, version_id, exact_sha, patch_sha in settings.training_activation_allowlist
    }

    def runtime_factory(candidate_root: Path, _record: dict[str, Any]):
        from mvtec_system.runtime_artifacts import ManifestDrivenAIRuntime
        return ManifestDrivenAIRuntime(candidate_root / "exact_knn", candidate_root / "raw_patchcore",
                                       encoder=encoder_factory({
                                           "encoder": __import__("json").loads(
                                               (candidate_root / "exact_knn" / "manifest.json").read_text("utf-8")
                                           ).get("encoder", {})
                                       }), trusted_activation=True)

    def baseline_factory():
        from mvtec_system.runtime_artifacts import ManifestDrivenAIRuntime
        return ManifestDrivenAIRuntime(settings.exact_knn_artifact_dir,
                                       settings.patchcore_localization_artifact_dir
                                       if settings.localization_method == "raw_patchcore" else None)

    activation = ModelActivationService(
        root / "activation.sqlite", registry,
        ActivationPolicy(allowlist, frozenset({"configured-local-administrator"}), require_evaluation=True),
        runtime_factory, baseline_factory=baseline_factory,
    )
    baseline_service = __import__("backend.dependencies", fromlist=["get_active_runtime_service"]).get_active_runtime_service()
    activation.restore()
    proxy = ActivationRuntimeProxy(baseline_service.runtime, activation)
    selected_service = ActiveRuntimeService(proxy, allow_test_runtime=True)
    services = TrainingManagementServices(
        managed_root=managed, upload_staging_root=upload_root, import_limits=import_limits,
        validation_config=DatasetValidationConfig(), training_jobs=jobs, progress=progress,
        registry=registry, activation=activation, evaluation_executor=evaluation,
        active_runtime_service=selected_service,
    )
    dispatcher = LocalTrainingDispatcher(jobs, namespace=settings.training_namespace,
                                         poll_seconds=settings.training_dispatch_poll_ms / 1000.0,
                                         lifecycle_gate=lifecycle_gate)
    # The caller swaps this process-local dependency only in the explicitly
    # enabled isolated application lifespan and restores it on shutdown.
    return services, dispatcher
