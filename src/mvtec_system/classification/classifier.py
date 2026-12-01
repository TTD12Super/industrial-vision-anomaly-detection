"""Lightweight linear product classifier on frozen DINOv2 embeddings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch


@dataclass(frozen=True)
class LinearClassifierConfig:
    """Reproducible training settings for the routing classifier."""

    C: float = 1.0
    max_iter: int = 2000
    solver: str = "lbfgs"
    random_state: int = 42


def _validate_training_data(
    train_artifact: dict[str, Any],
    class_mapping: dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    embeddings = train_artifact.get("embeddings")
    labels = train_artifact.get("labels")
    if not isinstance(embeddings, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise ValueError("Training artifact must contain tensor embeddings and labels.")
    if embeddings.ndim != 2 or labels.ndim != 1 or embeddings.shape[0] != labels.shape[0]:
        raise ValueError("Embedding and label shapes do not match.")
    if embeddings.shape[0] == 0 or not torch.isfinite(embeddings).all().item():
        raise ValueError("Training embeddings must be non-empty and finite.")
    if labels.dtype != torch.int64:
        raise ValueError("Training labels must use int64 class indexes.")
    expected_labels = set(class_mapping.values())
    if not expected_labels or any(type(index) is not int for index in class_mapping.values()):
        raise ValueError("Class mapping must contain valid integer indexes.")
    if expected_labels != set(range(len(class_mapping))):
        raise ValueError("Class mapping indexes must be contiguous from zero.")
    actual_labels = set(labels.tolist())
    if actual_labels != expected_labels:
        raise ValueError(f"Training labels do not match class mapping: {actual_labels}")
    return embeddings.float().cpu(), labels.cpu()


def fit_linear_classifier(
    train_artifact: dict[str, Any],
    class_mapping: dict[str, int],
    config: LinearClassifierConfig | None = None,
) -> dict[str, Any]:
    """Fit binary or multiclass LogisticRegression on frozen embeddings.

    A one-category inventory is a selected-category operating policy, not a
    one-class LogisticRegression problem; prepare it with the training API.
    """

    config = config or LinearClassifierConfig()
    if config.C <= 0 or config.max_iter < 1:
        raise ValueError("C must be positive and max_iter must be at least one.")
    embeddings, labels = _validate_training_data(train_artifact, class_mapping)
    if len(class_mapping) < 2:
        raise ValueError("Single-category mode does not fit LogisticRegression.")
    model = LogisticRegression(
        C=config.C,
        max_iter=config.max_iter,
        random_state=config.random_state,
        solver=config.solver,
    )
    model.fit(embeddings.numpy(), labels.numpy())
    classes = torch.from_numpy(model.classes_.astype(np.int64))
    if classes.tolist() != sorted(class_mapping.values()):
        raise ValueError(f"Classifier classes do not match mapping: {classes.tolist()}")
    binary = len(class_mapping) == 2
    return {
        "classifier_mode": "binary_logistic_regression" if binary else "multiclass_logistic_regression",
        "representation_version": 2 if binary else 1,
        "weights": torch.from_numpy(model.coef_.copy()).double() if binary else torch.from_numpy(model.coef_).float(),
        "bias": torch.from_numpy(model.intercept_.copy()).double() if binary else torch.from_numpy(model.intercept_).float(),
        "classes": classes,
        "feature_dimension": embeddings.shape[1],
        "class_count": len(class_mapping),
        "coefficient_rows": int(model.coef_.shape[0]),
        "probability_dimension": len(model.classes_),
        "n_iter": model.n_iter_.tolist(),
    }


def predict_linear_classifier(
    classifier: dict[str, Any],
    embeddings: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return class-ordered logits and probabilities for a supported format."""

    weights = classifier.get("weights")
    bias = classifier.get("bias")
    if not isinstance(weights, torch.Tensor) or not isinstance(bias, torch.Tensor):
        raise ValueError("Classifier artifact is missing tensor weights or bias.")
    if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional tensor.")
    if not torch.isfinite(embeddings).all().item():
        raise ValueError("Embeddings must contain only finite values.")
    if weights.ndim != 2 or embeddings.shape[1] != weights.shape[1]:
        raise ValueError("Embedding dimension does not match classifier weights.")
    if not torch.isfinite(weights).all().item() or not torch.isfinite(bias).all().item():
        raise ValueError("Classifier weights and intercepts must be finite.")

    mode = classifier.get("classifier_mode")
    version = classifier.get("representation_version")
    classes = classifier.get("classes")
    if mode == "single_category":
        raise ValueError("Single-category mode has no classifier probabilities.")
    if mode == "binary_logistic_regression":
        if version != 2 or weights.shape[0] != 1 or bias.shape != (1,):
            raise ValueError("Binary classifier metadata or one-logit tensor shapes are incompatible.")
        if not isinstance(classes, torch.Tensor) or classes.dtype != torch.int64 or classes.shape != (2,):
            raise ValueError("Binary classifier requires an explicit two-class int64 order.")
        if classes.tolist() != [0, 1]:
            raise ValueError("Binary classifier class order must match the persisted contiguous mapping.")
        if classifier.get("class_count") != 2 or classifier.get("coefficient_rows") != 1:
            raise ValueError("Binary classifier class and coefficient metadata are inconsistent.")
        x = embeddings.to(dtype=torch.float64, device="cpu")
        weight64 = weights.to(dtype=torch.float64, device="cpu")
        bias64 = bias.to(dtype=torch.float64, device="cpu")
        positive_logit = x @ weight64.t() + bias64
        logits = torch.cat((torch.zeros_like(positive_logit), positive_logit), dim=1)
        if not torch.isfinite(logits).all().item():
            raise ValueError("Binary classifier logits are non-finite.")
        probabilities = torch.softmax(logits, dim=1)
        return logits, probabilities

    if mode not in (None, "multiclass_logistic_regression"):
        raise ValueError(f"Unsupported classifier mode: {mode!r}.")
    if mode is None and weights.shape[0] < 3:
        raise ValueError("Ambiguous legacy binary/single-row classifier artifacts are not supported.")
    if mode == "multiclass_logistic_regression" and version not in (None, 1):
        raise ValueError("Multiclass classifier representation version is incompatible.")
    if weights.shape[0] < 3 or bias.shape != (weights.shape[0],):
        raise ValueError("Multiclass classifier weight and intercept shapes are incompatible.")
    if isinstance(classes, torch.Tensor):
        if classes.dtype != torch.int64 or classes.shape != (weights.shape[0],):
            raise ValueError("Multiclass class-order metadata is incompatible with coefficient rows.")
    elif mode is not None:
        raise ValueError("New multiclass classifier requires explicit class-order metadata.")
    logits = embeddings.float().cpu() @ weights.float().t() + bias.float()
    if not torch.isfinite(logits).all().item():
        raise ValueError("Multiclass classifier logits are non-finite.")
    return logits, torch.softmax(logits, dim=1)


def save_linear_classifier(
    output_dir: str | Path,
    classifier: dict[str, Any],
    class_mapping: dict[str, int],
    config: LinearClassifierConfig,
    embedding_metadata: dict[str, Any],
) -> None:
    """Save weights and a human-readable training record beside the cache."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(classifier, output_dir / "classifier.pt")
    mapping_path = output_dir / "class_mapping.json"
    if mapping_path.is_file():
        stored_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        if stored_mapping.get("category_to_index") != class_mapping:
            raise ValueError("Existing class mapping is incompatible with classifier output.")
    else:
        mapping_path.write_text(
            json.dumps(
                {
                    "categories": list(class_mapping),
                    "category_to_index": class_mapping,
                    "index_to_category": {
                        str(index): category for category, index in class_mapping.items()
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    mode = classifier.get("classifier_mode", "multiclass_logistic_regression")
    if mode not in {"binary_logistic_regression", "multiclass_logistic_regression"}:
        raise ValueError("Only fitted binary/multiclass classifiers can be serialized here.")
    training_record = {
        "artifact_version": "v2" if mode == "binary_logistic_regression" else "v1",
        "classifier_mode": mode,
        "classifier_type": "binary_logistic_regression" if mode == "binary_logistic_regression" else "multinomial_logistic_regression",
        "encoder_frozen": True,
        "class_mapping": class_mapping,
        "class_order": classifier["classes"].tolist(),
        "feature_dimension": classifier["feature_dimension"],
        "class_count": classifier["class_count"],
        "coefficient_rows": classifier["coefficient_rows"],
        "probability_dimension": classifier["probability_dimension"],
        "n_iter": classifier["n_iter"],
        "config": asdict(config),
        "embedding_artifact_version": embedding_metadata.get("artifact_version"),
        "embedding_manifest_sha256": embedding_metadata.get("manifest_sha256"),
        "embedding_encoder": embedding_metadata.get("encoder", {}),
    }
    (output_dir / "classifier_training_config.json").write_text(
        json.dumps(training_record, indent=2) + "\n",
        encoding="utf-8",
    )
