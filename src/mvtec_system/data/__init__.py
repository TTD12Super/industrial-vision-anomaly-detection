"""Dataset discovery, validation, and preprocessing."""

from .preprocessing import (
    IMAGE_SIZE,
    SUPPORTED_IMAGE_EXTENSIONS,
    dataset_manifest,
    image_files,
    prepare_mvtec_dataset,
    preprocess_dataset,
    validate_processed_dataset,
    validate_raw_dataset,
)
from .dataset_spec import (
    DATASET_SPEC_SCHEMA,
    DatasetCategory,
    DatasetFile,
    DatasetSpec,
    DatasetValidationResult,
    DatasetValidationLimits,
    MaskAssociation,
    ValidationIssue,
    discover_category_directories,
    discover_image_files,
    mapping_from_category_inventory,
    resolve_dataset_root,
    validate_category_mapping,
    validate_category_name,
    validate_dataset,
)
from .managed_validation import (
    VALIDATION_SCHEMA,
    DatasetValidationConfig,
    DatasetValidationReceipt,
    ManagedDatasetValidationRequest,
    ManagedValidationError,
    ValidationCurrentness,
    require_current_training_dataset,
    validate_managed_dataset,
    verify_validation_current,
)

__all__ = [
    "IMAGE_SIZE",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "dataset_manifest",
    "image_files",
    "prepare_mvtec_dataset",
    "preprocess_dataset",
    "validate_processed_dataset",
    "validate_raw_dataset",
    "DATASET_SPEC_SCHEMA",
    "DatasetCategory",
    "DatasetFile",
    "DatasetSpec",
    "DatasetValidationResult",
    "DatasetValidationLimits",
    "MaskAssociation",
    "ValidationIssue",
    "discover_category_directories",
    "discover_image_files",
    "mapping_from_category_inventory",
    "resolve_dataset_root",
    "validate_category_mapping",
    "validate_category_name",
    "validate_dataset",
    "VALIDATION_SCHEMA",
    "DatasetValidationConfig",
    "DatasetValidationReceipt",
    "ManagedDatasetValidationRequest",
    "ManagedValidationError",
    "ValidationCurrentness",
    "require_current_training_dataset",
    "validate_managed_dataset",
    "verify_validation_current",
]
from .preprocessing import (
    create_classification_manifest,
    discover_dataset_root,
)

__all__ = ["create_classification_manifest", "discover_dataset_root"]

from .dataset_import import (
    IMPORT_SCHEMA,
    DatasetImportError,
    DatasetImportFile,
    DatasetImportLimits,
    DatasetImportManifest,
    DatasetImportRequest,
    DatasetImportResult,
    import_dataset,
)

__all__ += [
    "IMPORT_SCHEMA",
    "DatasetImportError",
    "DatasetImportFile",
    "DatasetImportLimits",
    "DatasetImportManifest",
    "DatasetImportRequest",
    "DatasetImportResult",
    "import_dataset",
]
