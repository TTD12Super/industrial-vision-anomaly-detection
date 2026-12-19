"""Typed discovery and validation contracts for compatible MVTec-style datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import unicodedata
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError
from .preprocessing import SUPPORTED_IMAGE_EXTENSIONS


DatasetProfile = Literal["train_only_anomaly", "labeled_evaluation"]
ValidationLevel = Literal["structural", "full"]
DATASET_SPEC_SCHEMA = "inspectra-dataset-spec-v1"
DATASET_VALIDATION_POLICY = "inspectra-dataset-validation-policy-v1"
_IGNORED_DIRECTORY_NAMES = {"__macosx"}
_METADATA_FILE_NAMES = {
    "license.txt", "readme.txt", "readme.md", "license.md",
    ".ds_store", "thumbs.db", "desktop.ini", "dataset.json", "metadata.json",
}
_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}
_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    severity: Literal["error", "warning"]
    message: str
    relative_path: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "relative_path": self.relative_path,
        }


@dataclass(frozen=True)
class DatasetFile:
    relative_path: str
    size_bytes: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class MaskAssociation:
    image_path: str
    mask_path: str

    def to_dict(self) -> dict[str, str]:
        return {"image_path": self.image_path, "mask_path": self.mask_path}


@dataclass(frozen=True)
class DatasetCategory:
    name: str
    index: int
    train_good: tuple[DatasetFile, ...]
    test_good: tuple[DatasetFile, ...]
    test_defects: tuple[DatasetFile, ...]
    defect_subtypes: tuple[str, ...]
    masks: tuple[DatasetFile, ...]
    mask_associations: tuple[MaskAssociation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "index": self.index,
            "train_good": [item.to_dict() for item in self.train_good],
            "test_good": [item.to_dict() for item in self.test_good],
            "test_defects": [item.to_dict() for item in self.test_defects],
            "defect_subtypes": list(self.defect_subtypes),
            "masks": [item.to_dict() for item in self.masks],
            "mask_associations": [item.to_dict() for item in self.mask_associations],
            "counts": {
                "train_good": len(self.train_good),
                "test_good": len(self.test_good),
                "test_defect": len(self.test_defects),
                "masks": len(self.masks),
                "associated_masks": len(self.mask_associations),
                "defect_subtypes": len(self.defect_subtypes),
            },
        }


@dataclass(frozen=True)
class DatasetSpec:
    schema_version: str
    dataset_identifier: str
    display_name: str
    profile: DatasetProfile
    validation_level: ValidationLevel
    content_fingerprint: str
    categories: tuple[DatasetCategory, ...]
    training_eligible: bool
    evaluation_eligible: bool
    current_production_classifier_eligible: bool
    evaluation_capabilities: tuple[str, ...]
    supported_image_extensions: tuple[str, ...]
    validation_errors: tuple[ValidationIssue, ...] = ()
    validation_warnings: tuple[ValidationIssue, ...] = ()
    ignored_entries: tuple[tuple[str, str], ...] = ()
    _canonical_root: Path = field(default=Path("."), repr=False, compare=False)

    @property
    def category_to_index(self) -> dict[str, int]:
        return {category.name: category.index for category in self.categories}

    @property
    def category_count(self) -> int:
        return len(self.categories)

    @property
    def canonical_root(self) -> Path:
        """Return the local root for trusted internal consumers only."""

        return self._canonical_root

    def to_dict(self) -> dict[str, Any]:
        """Serialize portable relative-path data; omit the local root path."""

        return {
            "schema_version": self.schema_version,
            "dataset_identifier": self.dataset_identifier,
            "display_name": self.display_name,
            "profile": self.profile,
            "validation_level": self.validation_level,
            "content_fingerprint": self.content_fingerprint,
            "category_count": self.category_count,
            "category_to_index": self.category_to_index,
            "categories": [category.to_dict() for category in self.categories],
            "training_eligible": self.training_eligible,
            "evaluation_eligible": self.evaluation_eligible,
            "current_production_classifier_eligible": self.current_production_classifier_eligible,
            "evaluation_capabilities": list(self.evaluation_capabilities),
            "supported_image_extensions": list(self.supported_image_extensions),
            "validation_errors": [issue.to_dict() for issue in self.validation_errors],
            "validation_warnings": [issue.to_dict() for issue in self.validation_warnings],
            "ignored_entries": [
                {"relative_path": path, "reason": reason}
                for path, reason in self.ignored_entries
            ],
        }


@dataclass(frozen=True)
class DatasetValidationResult:
    status: Literal["valid", "invalid"]
    profile: DatasetProfile
    validation_level: ValidationLevel
    dataset_identifier: str | None
    display_name: str | None
    category_count: int
    category_to_index: dict[str, int]
    category_counts: dict[str, dict[str, int]]
    normal_training_eligible: bool
    training_eligible: bool
    evaluation_eligible: bool
    current_production_classifier_eligible: bool
    evaluation_capabilities: tuple[str, ...]
    content_fingerprint: str | None
    fingerprint_scope: str
    errors: tuple[ValidationIssue, ...]
    warnings: tuple[ValidationIssue, ...]
    ignored_entries: tuple[tuple[str, str], ...]
    spec: DatasetSpec | None

    @property
    def valid(self) -> bool:
        return self.status == "valid"

    def to_dict(self, *, include_spec: bool = True) -> dict[str, Any]:
        return {
            "status": self.status,
            "profile": self.profile,
            "validation_level": self.validation_level,
            "dataset_identifier": self.dataset_identifier,
            "display_name": self.display_name,
            "category_count": self.category_count,
            "category_to_index": self.category_to_index,
            "category_counts": self.category_counts,
            "normal_training_eligible": self.normal_training_eligible,
            "training_eligible": self.training_eligible,
            "evaluation_eligible": self.evaluation_eligible,
            "current_production_classifier_eligible": self.current_production_classifier_eligible,
            "evaluation_capabilities": list(self.evaluation_capabilities),
            "content_fingerprint": self.content_fingerprint,
            "fingerprint_scope": self.fingerprint_scope,
            "errors": [issue.to_dict() for issue in self.errors],
            "warnings": [issue.to_dict() for issue in self.warnings],
            "ignored_entries": [
                {"relative_path": path, "reason": reason}
                for path, reason in self.ignored_entries
            ],
            "dataset_spec": self.spec.to_dict() if include_spec and self.spec else None,
        }


@dataclass(frozen=True)
class DatasetValidationLimits:
    """Resource bounds for a sequential full image/mask validation pass."""

    max_files: int = 80_000
    max_total_file_bytes: int = 50 * 1024**3
    max_file_bytes: int = 8 * 1024**3
    max_pixels_per_image: int = 40_000_000
    max_decoded_memory_bytes: int = 160_000_000
    max_total_pixels: int = 500_000_000

    def __post_init__(self) -> None:
        for name in (
            "max_files", "max_total_file_bytes", "max_file_bytes",
            "max_pixels_per_image", "max_decoded_memory_bytes", "max_total_pixels",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")


def validate_category_name(name: Any) -> str:
    """Validate one portable filesystem category/subtype component."""

    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("Category names must be non-empty strings without surrounding whitespace.")
    if name in {".", ".."} or "/" in name or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe category name: {name!r}.")
    if any(ord(character) < 32 or ord(character) == 127 for character in name):
        raise ValueError(f"Unsafe control character in category name: {name!r}.")
    if any(character in '<>"|?*' for character in name):
        raise ValueError(f"Category name contains a non-portable path character: {name!r}.")
    if name.endswith((".", " ")) or unicodedata.normalize("NFC", name) != name:
        raise ValueError(f"Category name is not portable across supported filesystems: {name!r}.")
    windows = PureWindowsPath(name)
    if windows.drive or windows.is_absolute():
        raise ValueError(f"Unsafe category name: {name!r}.")
    if name.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Category name is reserved on Windows: {name!r}.")
    return name


def validate_category_mapping(mapping: Any) -> list[str]:
    """Validate a nonempty category mapping and return names in stored-index order."""

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Category mapping must be a non-empty object.")
    for category, index in mapping.items():
        validate_category_name(category)
        if type(index) is not int or index < 0:
            raise ValueError(
                f"Invalid class index for category {category!r}; expected a non-negative integer."
            )
    indices = list(mapping.values())
    if len(set(indices)) != len(indices):
        raise ValueError("Category mapping contains duplicate class indexes.")
    if set(indices) != set(range(len(mapping))):
        raise ValueError("Category mapping indexes must be contiguous from zero.")
    return [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]


def mapping_from_category_inventory(category_inventory: Any) -> dict[str, int]:
    """Create the deterministic alphabetical mapping from a unique inventory."""

    if not isinstance(category_inventory, (list, tuple)) or not category_inventory:
        raise ValueError("Category inventory must be a non-empty list.")
    for name in category_inventory:
        validate_category_name(name)
    if len(set(category_inventory)) != len(category_inventory):
        raise ValueError("Category inventory contains duplicate names.")
    mapping = {name: index for index, name in enumerate(sorted(category_inventory))}
    validate_category_mapping(mapping)
    return mapping


def _component_collision_key(name: str) -> str:
    return unicodedata.normalize("NFC", name).rstrip(" .").casefold()


def _is_reparse_or_link(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    if getattr(info, "st_file_attributes", 0) & reparse_flag:
        return True
    is_junction = getattr(os.path, "isjunction", None)
    return bool(is_junction(path)) if is_junction is not None else False


def _is_hidden_or_system_directory(name: str) -> bool:
    return name.startswith(".") or name.casefold() in _IGNORED_DIRECTORY_NAMES


def _portable_relative(path: Path, root: Path) -> str:
    try:
        resolved = path.resolve(strict=True)
        relative = resolved.relative_to(root)
    except (OSError, ValueError) as error:
        raise ValueError("Dataset path is outside the selected root or cannot be resolved.") from error
    return relative.as_posix()


def _scan_tree(root: Path) -> tuple[list[Path], list[tuple[str, str]]]:
    """List regular files without following links; return relative safety failures."""

    files: list[Path] = []
    failures: list[tuple[str, str]] = []
    stack = [root]
    while stack:
        directory = stack.pop()
        try:
            children = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError:
            failures.append((directory.relative_to(root).as_posix() if directory != root else ".", "directory_read_failed"))
            continue

        by_key: dict[str, list[str]] = {}
        for entry in children:
            by_key.setdefault(_component_collision_key(entry.name), []).append(entry.name)
        for names in by_key.values():
            if len(names) > 1:
                for name in names:
                    path = Path(directory, name)
                    relative = path.relative_to(root).as_posix()
                    failures.append((relative, "case_or_unicode_path_collision"))

        for entry in reversed(children):
            path = Path(entry.path)
            relative = path.relative_to(root).as_posix()
            if _is_reparse_or_link(path):
                failures.append((relative, "link_or_reparse_point_not_allowed"))
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    if _is_hidden_or_system_directory(entry.name):
                        failures.append((relative, "ignored_hidden_or_system_directory"))
                    else:
                        stack.append(path)
                elif entry.is_file(follow_symlinks=False):
                    if not _portable_relative(path, root):
                        failures.append((relative, "path_outside_dataset_root"))
                    else:
                        files.append(path)
                else:
                    failures.append((relative, "unsupported_filesystem_entry"))
            except OSError:
                failures.append((relative, "filesystem_entry_read_failed"))
    return sorted(files), failures


def discover_image_files(directory: str | Path) -> list[Path]:
    """Return supported regular image files recursively in deterministic order."""

    root = Path(directory)
    if not root.is_dir():
        return []
    files, failures = _scan_tree(root.resolve())
    unsafe = [path for path, reason in failures if reason != "ignored_hidden_or_system_directory"]
    if unsafe:
        raise ValueError(f"Unsafe or unreadable entries under image directory: {unsafe[0]}.")
    return [path for path in files if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS]


def discover_category_directories(
    dataset_root: str | Path,
    profile: DatasetProfile = "labeled_evaluation",
) -> list[Path]:
    """Return direct category directories; validation owns profile-specific errors."""

    root = Path(dataset_root)
    if not root.is_dir() or _is_reparse_or_link(root):
        raise ValueError("Dataset root must be an existing directory and cannot be a link.")
    result = []
    for child in sorted(root.iterdir(), key=lambda item: item.name):
        if _is_hidden_or_system_directory(child.name):
            continue
        if _is_reparse_or_link(child):
            raise ValueError(f"Dataset category entry is a link or reparse point: {child.name!r}.")
        if child.is_dir():
            result.append(child)
    if profile not in {"train_only_anomaly", "labeled_evaluation"}:
        raise ValueError(f"Unsupported dataset profile: {profile!r}.")
    return result


def resolve_dataset_root(
    *,
    dataset_root: str | Path | None = None,
    datasets_root: str | Path | None = None,
) -> Path:
    """Resolve an explicit dataset or one immediate child of a dataset container.

    Discovery is intentionally shallow. Every visible directory directly under
    ``datasets_root`` is a candidate so a malformed category layout is selected
    and reported by validation instead of being silently discarded.
    """

    if dataset_root is not None:
        selected = Path(dataset_root).expanduser()
        if not selected.exists():
            raise FileNotFoundError("Selected dataset root does not exist.")
        if not selected.is_dir() or _is_reparse_or_link(selected):
            raise ValueError("Selected dataset root must be a regular directory.")
        return selected.resolve(strict=True)
    if datasets_root is None:
        raise ValueError("Provide dataset_root or datasets_root.")
    parent = Path(datasets_root).expanduser()
    if not parent.is_dir() or _is_reparse_or_link(parent):
        raise FileNotFoundError("Dataset container must be an existing regular directory.")
    candidates = []
    for child in sorted(parent.iterdir(), key=lambda path: path.name):
        if _is_hidden_or_system_directory(child.name) or child.name.casefold().endswith("_processed"):
            continue
        if _is_reparse_or_link(child):
            raise ValueError("Dataset discovery found a link or reparse point.")
        if child.is_dir():
            candidates.append(child.resolve(strict=True))
    if not candidates:
        raise FileNotFoundError("No immediate dataset directories were found.")
    if len(candidates) != 1:
        raise ValueError("Multiple dataset directories were found; select --dataset-root explicitly.")
    return candidates[0]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _extension_matches_format(suffix: str, image_format: str | None) -> bool:
    expected = {
        ".png": {"PNG"},
        ".jpg": {"JPEG"},
        ".jpeg": {"JPEG"},
        ".bmp": {"BMP"},
        ".tif": {"TIFF"},
        ".tiff": {"TIFF"},
    }
    return image_format in expected.get(suffix.lower(), set())


def _new_issue(
    issues: list[ValidationIssue],
    code: str,
    severity: Literal["error", "warning"],
    message: str,
    relative_path: str | None = None,
) -> None:
    issues.append(ValidationIssue(code, severity, message, relative_path))


def _label_directories(
    directory: Path,
    root: Path,
    issues: list[ValidationIssue],
    *,
    malformed_severity: Literal["error", "warning"] = "error",
) -> list[Path]:
    if not directory.exists():
        return []
    if not directory.is_dir() or _is_reparse_or_link(directory):
        _new_issue(issues, "UNSAFE_SPLIT_DIRECTORY", "error", "Split path must be a regular directory.", directory.relative_to(root).as_posix())
        return []
    labels = []
    children = sorted(directory.iterdir(), key=lambda item: item.name)
    _report_name_collisions(children, root, issues)
    for child in children:
        relative = child.relative_to(root).as_posix()
        if _is_hidden_or_system_directory(child.name):
            _new_issue(issues, "IGNORED_HIDDEN_ENTRY", "warning", "Hidden/system directory is not part of the dataset inventory.", relative)
            continue
        if _is_reparse_or_link(child):
            _new_issue(issues, "PATH_LINK_NOT_ALLOWED", "error", "Dataset links and reparse points are not supported.", relative)
            continue
        if not child.is_dir():
            _new_issue(issues, "UNEXPECTED_SPLIT_ENTRY", malformed_severity, "Split folders may contain label directories, not direct files.", relative)
            continue
        try:
            validate_category_name(child.name)
        except ValueError:
            _new_issue(issues, "UNSAFE_SUBTYPE_NAME", malformed_severity, "Label/subtype name is not portable and safe.", relative)
            continue
        labels.append(child)
    return labels


def _report_name_collisions(entries: list[Path], root: Path, issues: list[ValidationIssue]) -> None:
    names_by_key: dict[str, list[str]] = {}
    for entry in entries:
        names_by_key.setdefault(_component_collision_key(entry.name), []).append(entry.name)
    for names in names_by_key.values():
        if len(names) > 1:
            for name in names:
                _new_issue(issues, "PATH_NAME_COLLISION", "error", "Directory entries collide under case-insensitive or Unicode-normalized comparison.", (entries[0].parent / name).relative_to(root).as_posix())


def _record_files(
    category_root: Path,
    split: str,
    label: str,
    root: Path,
    files_by_path: dict[str, DatasetFile],
    issues: list[ValidationIssue],
    *,
    severity: Literal["error", "warning"],
) -> tuple[DatasetFile, ...]:
    leaf = category_root / split / label
    if not leaf.is_dir() or _is_reparse_or_link(leaf):
        return ()
    files, scan_failures = _scan_tree(leaf.resolve())
    for path, reason in scan_failures:
        relative = (leaf / Path(path)).relative_to(root).as_posix() if path != "." else leaf.relative_to(root).as_posix()
        if reason == "ignored_hidden_or_system_directory":
            _new_issue(issues, "IGNORED_HIDDEN_ENTRY", "warning", "Hidden/system directory is excluded from the dataset inventory.", relative)
            continue
        code = "PATH_LINK_NOT_ALLOWED" if "link" in reason or "reparse" in reason else "UNSAFE_DATASET_PATH"
        _new_issue(issues, code, "error", "Dataset entry is unsafe, ambiguous, or unreadable.", relative)
    records: list[DatasetFile] = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        if path.parent != leaf.resolve():
            _new_issue(issues, "UNSUPPORTED_NESTED_IMAGE_PATH", severity, "Images and masks must be directly inside their category label directory.", relative)
            continue
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
            if path.name.casefold() in _METADATA_FILE_NAMES:
                _new_issue(issues, "IGNORED_METADATA_FILE", "warning", "Documentation/metadata file is excluded from the image inventory.", relative)
            else:
                _new_issue(issues, "UNSUPPORTED_IMAGE_FORMAT", severity, "File in an image/mask label folder has an unsupported format.", relative)
            continue
        size = path.stat().st_size
        if size <= 0:
            _new_issue(issues, "EMPTY_IMAGE_FILE", severity, "Image/mask file is empty.", relative)
            continue
        digest = _sha256_file(path)
        record = DatasetFile(relative, size, digest)
        files_by_path[relative] = record
        records.append(record)
    return tuple(sorted(records, key=lambda item: item.relative_path))


def _fingerprint(files: dict[str, DatasetFile]) -> str:
    rows = [
        {"relative_path": path, "size_bytes": record.size_bytes, "sha256": record.sha256}
        for path, record in sorted(files.items())
    ]
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _split_counts(sample_count: int, fraction: float, seed: int, category: str) -> tuple[int, int]:
    """Mirror the existing deterministic train/validation count policy without moving files."""

    if sample_count <= 1:
        return sample_count, 0
    validation_count = max(1, round(sample_count * fraction))
    validation_count = min(validation_count, sample_count - 1)
    return sample_count - validation_count, validation_count


def _safe_dataset_identifier(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _DATASET_ID_RE.fullmatch(value):
        raise ValueError("Dataset identifier must be 1-64 portable ASCII letters, digits, dot, underscore, or hyphen.")
    if value in {".", ".."} or value.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        raise ValueError("Dataset identifier is reserved or unsafe.")
    return value


def _safe_display_name(value: str | None, default: str) -> str:
    name = default if value is None else value
    if not isinstance(name, str) or not name.strip() or any(ord(ch) < 32 for ch in name):
        raise ValueError("Dataset display name must be a non-empty string without control characters.")
    return name.strip()


def _relative_or_none(path: Path | None, root: Path) -> str | None:
    if path is None:
        return None
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return None


class _ValidationResourceLimit(ValueError):
    """Raised internally when a decoded image exceeds configured safety bounds."""


def _decode_full(
    path: Path,
    relative: str,
    is_mask: bool,
    issues: list[ValidationIssue],
    severity: Literal["error", "warning"],
    limits: DatasetValidationLimits,
    pixels_already_decoded: int,
) -> tuple[int, int] | None:
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                # Pillow's JPEG decoder may not expose n_frames for ordinary
                # single-frame images. Missing metadata means one frame; when
                # the decoder reports a count, multi-frame inputs still fail.
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("Multi-frame images are not supported by this dataset profile.")
                size = image.size
                if len(size) != 2 or min(size) < 1:
                    raise ValueError("Image dimensions must be positive.")
                pixel_count = size[0] * size[1]
                # Conservative bound for decoder storage plus RGB conversion
                # intermediates; masks also use this estimate for uniformity.
                bytes_per_pixel = 8
                if pixel_count > limits.max_pixels_per_image:
                    raise _ValidationResourceLimit("Image exceeds the configured per-image pixel limit.")
                if pixel_count * bytes_per_pixel > limits.max_decoded_memory_bytes:
                    raise _ValidationResourceLimit("Image exceeds the configured decoded-memory estimate.")
                if pixels_already_decoded + pixel_count > limits.max_total_pixels:
                    raise _ValidationResourceLimit("Dataset exceeds the configured full-validation pixel-work limit.")
                image.load()
                if not is_mask:
                    expected_formats = {
                        ".png": {"PNG"}, ".jpg": {"JPEG"}, ".jpeg": {"JPEG"},
                        ".bmp": {"BMP"}, ".tif": {"TIFF"}, ".tiff": {"TIFF"},
                    }
                    if image.format not in expected_formats.get(path.suffix.lower(), set()):
                        raise ValueError("File contents do not match the declared image extension.")
                    image.convert("RGB").load()
                else:
                    if path.suffix.lower() != ".png" or image.mode not in {"1", "L", "P"}:
                        raise ValueError("Masks must be single-channel PNG files using mode 1, L, or P.")
                    histogram = image.histogram()
                    values = {value for value, count in enumerate(histogram) if count}
                    if not values.issubset({0, 1, 255}):
                        raise ValueError("Mask contains labels other than background/defect (0, 1, 255).")
                    if not any(value > 0 for value in values):
                        raise ValueError("A defect mask must contain at least one foreground pixel.")
                return size
    except _ValidationResourceLimit as error:
        _new_issue(issues, "VALIDATION_RESOURCE_LIMIT_EXCEEDED", "error", str(error), relative)
        return None
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        _new_issue(issues, "CORRUPT_IMAGE" if not is_mask else "INVALID_MASK", severity,
                   f"Full validation could not accept this file ({type(error).__name__}).", relative)
        return None


def _warn_or_error(
    profile: DatasetProfile,
    optional_evaluation: bool,
) -> Literal["error", "warning"]:
    return "warning" if profile == "train_only_anomaly" and optional_evaluation else "error"


def validate_dataset(
    dataset_root: str | Path,
    *,
    profile: DatasetProfile,
    validation_level: ValidationLevel = "structural",
    dataset_identifier: str | None = None,
    display_name: str | None = None,
    validation_fraction: float = 0.30,
    seed: int = 42,
    resource_limits: DatasetValidationLimits | None = None,
) -> DatasetValidationResult:
    """Discover, hash, and validate a compatible dataset without changing it."""

    if profile not in {"train_only_anomaly", "labeled_evaluation"}:
        raise ValueError(f"Unsupported dataset profile: {profile!r}.")
    if validation_level not in {"structural", "full"}:
        raise ValueError(f"Unsupported validation level: {validation_level!r}.")
    limits = resource_limits or DatasetValidationLimits()
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one.")
    supplied_root = Path(dataset_root).expanduser()
    issues: list[ValidationIssue] = []
    ignored: list[tuple[str, str]] = []

    if _is_reparse_or_link(supplied_root):
        _new_issue(issues, "PATH_LINK_NOT_ALLOWED", "error", "Dataset root cannot be a symbolic link, junction, or reparse point.")
        return _empty_result(profile, validation_level, issues)
    if not supplied_root.exists():
        _new_issue(issues, "DATASET_ROOT_NOT_FOUND", "error", "Selected dataset root does not exist.")
        return _empty_result(profile, validation_level, issues)
    if not supplied_root.is_dir():
        _new_issue(issues, "DATASET_ROOT_NOT_DIRECTORY", "error", "Selected dataset root must be a directory.")
        return _empty_result(profile, validation_level, issues)

    root = supplied_root.resolve(strict=True)
    root_entries = sorted(root.iterdir(), key=lambda item: item.name)
    root_names_by_key: dict[str, list[str]] = {}
    for entry in root_entries:
        root_names_by_key.setdefault(_component_collision_key(entry.name), []).append(entry.name)
    for names in root_names_by_key.values():
        if len(names) > 1:
            for name in names:
                _new_issue(issues, "PATH_NAME_COLLISION", "error", "Root entries collide under case-insensitive or Unicode-normalized comparison.", name)
    candidate_paths: list[Path] = []
    for entry in root_entries:
        relative = entry.relative_to(root).as_posix()
        if _is_hidden_or_system_directory(entry.name):
            ignored.append((relative, "hidden_or_system_entry"))
            _new_issue(issues, "IGNORED_HIDDEN_ENTRY", "warning", "Hidden/system entry is excluded from category discovery.", relative)
            continue
        if _is_reparse_or_link(entry):
            _new_issue(issues, "PATH_LINK_NOT_ALLOWED", "error", "Dataset links and reparse points are not supported.", relative)
            continue
        if entry.is_file():
            if entry.name.casefold() in _METADATA_FILE_NAMES:
                ignored.append((relative, "root_level_documentation_or_metadata"))
                _new_issue(issues, "IGNORED_ROOT_FILE", "warning", "Recognized root-level documentation/metadata file is not a category.", relative)
            else:
                _new_issue(issues, "UNEXPECTED_ROOT_FILE", "error", "Unrecognized files at dataset root are not part of supported layouts.", relative)
            continue
        if not entry.is_dir():
            _new_issue(issues, "UNSUPPORTED_FILESYSTEM_ENTRY", "error", "Root entry is not a regular file or directory.", relative)
            continue
        try:
            validate_category_name(entry.name)
        except ValueError:
            _new_issue(issues, "UNSAFE_CATEGORY_NAME", "error", "Category name is not portable and safe.", relative)
        candidate_paths.append(entry)

    try:
        mapping = mapping_from_category_inventory([path.name for path in candidate_paths])
        ordered_categories = validate_category_mapping(mapping)
    except ValueError as error:
        _new_issue(issues, "NO_VALID_CATEGORIES" if not candidate_paths else "INVALID_CATEGORY_INVENTORY", "error", str(error))
        mapping = {}
        ordered_categories = []
    category_paths = {path.name: path for path in candidate_paths}
    files_by_path: dict[str, DatasetFile] = {}
    category_data: dict[str, dict[str, Any]] = {}
    input_categories = []
    test_sample_count = good_sample_count = defect_sample_count = 0
    all_masks_associated = True
    optional_evaluation_present = False

    for category_name in ordered_categories:
        category_root = category_paths[category_name]
        category_relative = category_root.relative_to(root).as_posix()
        train_root = category_root / "train"
        test_root = category_root / "test"
        masks_root = category_root / "ground_truth"
        optional = profile == "train_only_anomaly"

        try:
            validate_category_name(category_name)
        except ValueError:
            # Already reported at root discovery; keep the invalid category out of usable metadata.
            continue
        category_children = sorted(category_root.iterdir(), key=lambda item: item.name)
        _report_name_collisions(category_children, root, issues)
        for child in category_children:
            if child.name in {"train", "test", "ground_truth"}:
                if _is_reparse_or_link(child):
                    _new_issue(issues, "PATH_LINK_NOT_ALLOWED", "error", "Split directory cannot be a link or reparse point.", child.relative_to(root).as_posix())
            elif _is_hidden_or_system_directory(child.name):
                ignored.append((child.relative_to(root).as_posix(), "hidden_or_system_directory"))
                _new_issue(issues, "IGNORED_HIDDEN_ENTRY", "warning", "Hidden/system category entry is excluded.", child.relative_to(root).as_posix())
            elif child.is_file() and child.name.casefold() in _METADATA_FILE_NAMES:
                ignored.append((child.relative_to(root).as_posix(), "documentation_or_license"))
                _new_issue(issues, "IGNORED_METADATA_FILE", "warning", "Category documentation/license file is excluded from image inputs.", child.relative_to(root).as_posix())
            else:
                _new_issue(issues, "UNEXPECTED_CATEGORY_ENTRY", "error", "Category directory may contain only train, test, ground_truth, and recognized documentation files.", child.relative_to(root).as_posix())

        if not train_root.is_dir() or _is_reparse_or_link(train_root):
            _new_issue(issues, "MISSING_TRAIN_GOOD", "error", "Category must contain a regular train/good directory.", f"{category_relative}/train/good")
            train_labels = []
        else:
            train_labels = _label_directories(train_root, root, issues)
            if not any(label.name == "good" for label in train_labels):
                _new_issue(issues, "MISSING_TRAIN_GOOD", "error", "Category must contain train/good.", f"{category_relative}/train/good")
            for label in train_labels:
                if label.name != "good":
                    _new_issue(issues, "UNEXPECTED_TRAIN_LABEL", "error", "Only normal samples are supported under train/good.", label.relative_to(root).as_posix())

        train_files = _record_files(category_root, "train", "good", root, files_by_path, issues, severity="error")
        if not train_files:
            _new_issue(issues, "EMPTY_TRAIN_GOOD", "error", "Category has no supported normal training images.", f"{category_relative}/train/good")

        if profile == "labeled_evaluation":
            for split_name, split_root in (("test", test_root), ("ground_truth", masks_root)):
                if not split_root.is_dir() or _is_reparse_or_link(split_root):
                    _new_issue(issues, "MISSING_TEST_STRUCTURE", "error", f"Labeled-evaluation profile requires a regular {split_name} directory.", f"{category_relative}/{split_name}")
        else:
            optional_evaluation_present |= test_root.exists() or masks_root.exists()
            for split_name, optional_root in (("test", test_root), ("ground_truth", masks_root)):
                if optional_root.exists() and (not optional_root.is_dir() or _is_reparse_or_link(optional_root)):
                    _new_issue(issues, "OPTIONAL_EVALUATION_STRUCTURE_INVALID", "warning", "Optional evaluation path is not a regular directory; it is excluded from training and evaluation inventory.", f"{category_relative}/{split_name}")

        if test_root.is_dir() and not _is_reparse_or_link(test_root):
            test_labels = _label_directories(
                test_root, root, issues,
                malformed_severity=_warn_or_error(profile, optional_evaluation=True),
            )
        else:
            test_labels = []
        test_good: list[DatasetFile] = []
        test_defects: list[DatasetFile] = []
        defect_subtypes: list[str] = []
        for label_dir in test_labels:
            if label_dir.name == "good":
                label_files = _record_files(category_root, "test", "good", root, files_by_path, issues, severity=_warn_or_error(profile, optional_evaluation=True))
                test_good.extend(label_files)
                if not label_files:
                    _new_issue(issues, "EMPTY_TEST_LABEL", _warn_or_error(profile, optional_evaluation=True), "Test label directory contains no supported images.", label_dir.relative_to(root).as_posix())
            else:
                defect_subtypes.append(label_dir.name)
                label_files = _record_files(category_root, "test", label_dir.name, root, files_by_path, issues, severity=_warn_or_error(profile, optional_evaluation=True))
                test_defects.extend(label_files)
                if not label_files:
                    _new_issue(issues, "EMPTY_TEST_LABEL", _warn_or_error(profile, optional_evaluation=True), "Test label directory contains no supported images.", label_dir.relative_to(root).as_posix())

        masks: list[DatasetFile] = []
        ground_truth_labels = _label_directories(
            masks_root, root, issues,
            malformed_severity=_warn_or_error(profile, optional_evaluation=True),
        ) if masks_root.is_dir() and not _is_reparse_or_link(masks_root) else []
        for label_dir in ground_truth_labels:
            if label_dir.name == "good":
                severity = _warn_or_error(profile, optional_evaluation=True)
                _new_issue(issues, "UNEXPECTED_GOOD_MASK", severity, "GOOD test images do not use defect masks.", label_dir.relative_to(root).as_posix())
                continue
            if label_dir.name not in defect_subtypes:
                _new_issue(issues, "ORPHAN_MASK_SUBTYPE", _warn_or_error(profile, optional_evaluation=True), "Mask subtype has no matching defect test folder.", label_dir.relative_to(root).as_posix())
            subtype_masks = _record_files(category_root, "ground_truth", label_dir.name, root, files_by_path, issues, severity=_warn_or_error(profile, optional_evaluation=True))
            if not subtype_masks:
                _new_issue(issues, "EMPTY_MASK_SUBTYPE", _warn_or_error(profile, optional_evaluation=True), "Mask subtype directory contains no supported mask files.", label_dir.relative_to(root).as_posix())
            for record in subtype_masks:
                if Path(record.relative_path).suffix.lower() != ".png" or not Path(record.relative_path).stem.endswith("_mask"):
                    _new_issue(issues, "INVALID_MASK_NAME", _warn_or_error(profile, optional_evaluation=True), "Mask names must use the exact <image_stem>_mask.png convention.", record.relative_path)
                masks.append(record)

        expected_masks: dict[str, list[str]] = {}
        for record in test_defects:
            relative = Path(record.relative_path)
            expected = (relative.parent.parent.parent / "ground_truth" / relative.parent.name / f"{relative.stem}_mask.png").as_posix()
            expected_masks.setdefault(expected, []).append(record.relative_path)
        actual_mask_paths = {record.relative_path for record in masks}
        associations: list[MaskAssociation] = []
        for expected, image_paths in sorted(expected_masks.items()):
            if len(image_paths) != 1:
                _new_issue(issues, "AMBIGUOUS_MASK_ASSOCIATION", _warn_or_error(profile, optional_evaluation=True), "Multiple defect images resolve to the same required mask path.", expected)
                all_masks_associated = False
                continue
            if expected not in actual_mask_paths:
                _new_issue(issues, "MISSING_DEFECT_MASK", _warn_or_error(profile, optional_evaluation=True), "Required defect mask is missing.", expected)
                all_masks_associated = False
            else:
                associations.append(MaskAssociation(image_paths[0], expected))
        for actual in sorted(actual_mask_paths - set(expected_masks)):
            _new_issue(issues, "ORPHAN_MASK", _warn_or_error(profile, optional_evaluation=True), "Mask does not correspond to a defect test image.", actual)
            all_masks_associated = False

        category_data[category_name] = {
            "index": mapping[category_name],
            "train_good": tuple(train_files),
            "test_good": tuple(sorted(test_good, key=lambda item: item.relative_path)),
            "test_defects": tuple(sorted(test_defects, key=lambda item: item.relative_path)),
            "defect_subtypes": tuple(sorted(set(defect_subtypes))),
            "masks": tuple(sorted(masks, key=lambda item: item.relative_path)),
            "mask_associations": tuple(sorted(associations, key=lambda item: item.image_path)),
        }
        input_categories.append(category_name)
        test_sample_count += len(test_good) + len(test_defects)
        good_sample_count += len(test_good)
        defect_sample_count += len(test_defects)
        if profile == "labeled_evaluation" and not test_good and not test_defects:
            _new_issue(issues, "EMPTY_CATEGORY_TEST_INVENTORY", "error", "Each category in a labeled-evaluation profile must contain at least one supported test image.", f"{category_relative}/test")

    if not ordered_categories:
        _new_issue(issues, "NO_VALID_CATEGORIES", "error", "Dataset root contains no category directories.")

    if profile == "labeled_evaluation" and test_sample_count == 0:
        _new_issue(issues, "EMPTY_TEST_INVENTORY", "error", "Labeled-evaluation profile contains no supported test images.")
    if test_sample_count and not good_sample_count:
        _new_issue(issues, "GOOD_TEST_MISSING", "warning", "GOOD test samples are absent; metrics requiring both classes are undefined.")
    if test_sample_count and not defect_sample_count:
        _new_issue(issues, "DEFECT_TEST_MISSING", "warning", "DEFECT test samples are absent; metrics requiring both classes are undefined.")
    if profile == "train_only_anomaly" and optional_evaluation_present and not all_masks_associated:
        _new_issue(issues, "OPTIONAL_EVALUATION_INCOMPLETE", "warning", "Optional evaluation files are inventoried but do not form a complete labeled evaluation profile.")

    # Exact-content duplicate checks use the hashed image records and never drop inputs.
    image_records = [
        record
        for data in category_data.values()
        for record in (*data["train_good"], *data["test_good"], *data["test_defects"])
    ]
    by_digest: dict[str, list[tuple[DatasetFile, str, str, str]]] = {}
    for category_name, data in category_data.items():
        for split_name, label_name, records in (
            ("train", "good", data["train_good"]),
            ("test", "good", data["test_good"]),
            ("test", "defect", data["test_defects"]),
        ):
            for record in records:
                subtype = Path(record.relative_path).parts[2] if split_name == "test" else label_name
                by_digest.setdefault(record.sha256, []).append((record, category_name, split_name, subtype))
    for duplicate_records in by_digest.values():
        if len(duplicate_records) < 2:
            continue
        locations = {(category, split, label) for _, category, split, label in duplicate_records}
        paths = sorted(record.relative_path for record, _, _, _ in duplicate_records)
        splits = {split for _, split, _ in locations}
        category_labels = {(category, label) for category, _, label in locations}
        if len(splits) > 1:
            _new_issue(issues, "CROSS_SPLIT_DUPLICATE", "error", "Identical image content appears in different dataset splits.", paths[0])
        if len(category_labels) > 1:
            _new_issue(issues, "CONFLICTING_CATEGORY_OR_LABEL_DUPLICATE", "error", "Identical image content appears under conflicting category or defect labels.", paths[0])
        elif len(splits) == 1:
            _new_issue(issues, "DUPLICATE_IMAGE_CONTENT_SAME_LABEL_SAME_SPLIT", "warning", "Identical image content is repeated within the same category, label, and split; entries are retained.", paths[0])

    # Full validation decodes one image at a time and never rewrites source files.
    decoded_sizes: dict[str, tuple[int, int]] = {}
    if validation_level == "full":
        validation_records = list(files_by_path.values())
        total_file_bytes = sum(record.size_bytes for record in validation_records)
        within_inventory_budget = (
            len(validation_records) <= limits.max_files
            and total_file_bytes <= limits.max_total_file_bytes
            and all(record.size_bytes <= limits.max_file_bytes for record in validation_records)
        )
        if not within_inventory_budget:
            _new_issue(
                issues,
                "VALIDATION_RESOURCE_LIMIT_EXCEEDED",
                "error",
                "Dataset inventory exceeds the configured full-validation file or byte budget.",
            )
        decoded_pixels = 0
        for category_name, data in category_data.items():
            decoded_mask_sizes: dict[str, tuple[int, int]] = {}
            for record in ((*data["train_good"], *data["test_good"], *data["test_defects"])
                           if within_inventory_budget else ()):
                severity = "error" if profile == "labeled_evaluation" or record in data["train_good"] else "warning"
                size = _decode_full(
                    root / Path(record.relative_path), record.relative_path, False,
                    issues, severity, limits, decoded_pixels,
                )
                if size is not None:
                    decoded_sizes[record.relative_path] = size
                    decoded_pixels += size[0] * size[1]
            for mask in data["masks"] if within_inventory_budget else ():
                severity = "error" if profile == "labeled_evaluation" else "warning"
                mask_size = _decode_full(
                    root / Path(mask.relative_path), mask.relative_path, True,
                    issues, severity, limits, decoded_pixels,
                )
                if mask_size is not None:
                    decoded_mask_sizes[mask.relative_path] = mask_size
                    decoded_pixels += mask_size[0] * mask_size[1]
            for association in data["mask_associations"]:
                mask_size = decoded_mask_sizes.get(association.mask_path)
                source_size = decoded_sizes.get(association.image_path)
                if mask_size is not None and source_size is not None and mask_size != source_size:
                    _new_issue(issues, "MASK_IMAGE_GEOMETRY_MISMATCH", "error" if profile == "labeled_evaluation" else "warning", "Mask dimensions must match the paired source image.", association.mask_path)

    fingerprint = _fingerprint(files_by_path) if files_by_path else None
    if fingerprint is None:
        _new_issue(issues, "NO_SUPPORTED_INPUT_FILES", "error", "No supported non-empty image or mask files were found.")
    if dataset_identifier is not None:
        try:
            safe_identifier = _safe_dataset_identifier(dataset_identifier)
        except ValueError as error:
            _new_issue(issues, "INVALID_DATASET_IDENTIFIER", "error", str(error))
            safe_identifier = None
    else:
        safe_identifier = f"ds-{fingerprint[:16]}" if fingerprint else None
    try:
        safe_display_name = _safe_display_name(display_name, root.name)
    except ValueError as error:
        _new_issue(issues, "INVALID_DATASET_DISPLAY_NAME", "error", str(error))
        safe_display_name = root.name

    category_counts: dict[str, dict[str, int]] = {}
    category_specs: list[DatasetCategory] = []
    split_eligible = bool(ordered_categories)
    normal_training_eligible = bool(ordered_categories)
    for category_name in ordered_categories:
        data = category_data.get(category_name)
        if data is None:
            split_eligible = False
            normal_training_eligible = False
            continue
        train_count = len(data["train_good"])
        train_split, validation_split = _split_counts(train_count, validation_fraction, seed, category_name)
        category_counts[category_name] = {
            "train_good": train_count,
            "train_split": train_split,
            "validation_split": validation_split,
            "test_good": len(data["test_good"]),
            "test_defect": len(data["test_defects"]),
            "masks": len(data["masks"]),
            "associated_masks": len(data["mask_associations"]),
            "defect_subtypes": len(data["defect_subtypes"]),
        }
        if train_count == 0:
            normal_training_eligible = False
        if train_split == 0 or validation_split == 0:
            split_eligible = False
            _new_issue(issues, "INSUFFICIENT_NORMAL_SAMPLES", "warning", "Existing deterministic split policy cannot produce both train and validation samples for this category.", category_name)
        category_specs.append(
            DatasetCategory(
                category_name,
                data["index"],
                data["train_good"],
                data["test_good"],
                data["test_defects"],
                data["defect_subtypes"],
                data["masks"],
                data["mask_associations"],
            )
        )

    has_both_test_classes = good_sample_count > 0 and defect_sample_count > 0
    all_defect_masks_associated = all_masks_associated and len([m for c in category_data.values() for m in c["mask_associations"]]) == defect_sample_count
    full_geometry_validated = validation_level == "full" and not any(
        issue.severity == "error" and issue.code in {"CORRUPT_IMAGE", "INVALID_MASK", "MASK_IMAGE_GEOMETRY_MISMATCH"}
        for issue in issues
    )
    no_errors = not any(issue.severity == "error" for issue in issues)
    evaluation_capabilities: list[str] = []
    if has_both_test_classes and validation_level == "full" and no_errors:
        evaluation_capabilities.append("binary_image_metrics")
    if has_both_test_classes and all_defect_masks_associated and full_geometry_validated and no_errors:
        evaluation_capabilities.append("pixel_localization_metrics")
    training_eligible = no_errors and normal_training_eligible and split_eligible
    evaluation_eligible = (
        profile == "labeled_evaluation"
        and no_errors
        and has_both_test_classes
        and all_defect_masks_associated
        and full_geometry_validated
    )
    current_classifier_eligible = len(ordered_categories) >= 3
    if ordered_categories and not current_classifier_eligible:
        _new_issue(
            issues,
            "CLASSIFIER_MODE_NOT_SUPPORTED",
            "warning",
            "The default frozen production classifier policy requires at least three categories. Binary candidate training is supported, but candidate deployment requires separate artifact, evaluation, and exact-version authorization checks.",
        )

    valid = not any(issue.severity == "error" for issue in issues)
    spec = None
    if valid and safe_identifier and fingerprint:
        spec = DatasetSpec(
            DATASET_SPEC_SCHEMA,
            safe_identifier,
            safe_display_name,
            profile,
            validation_level,
            fingerprint,
            tuple(category_specs),
            training_eligible,
            evaluation_eligible,
            current_classifier_eligible,
            tuple(evaluation_capabilities),
            tuple(sorted(SUPPORTED_IMAGE_EXTENSIONS)),
            tuple(issue for issue in issues if issue.severity == "error"),
            tuple(issue for issue in issues if issue.severity == "warning"),
            tuple(sorted(ignored)),
            root,
        )
    errors = tuple(issue for issue in issues if issue.severity == "error")
    warnings = tuple(issue for issue in issues if issue.severity == "warning")
    return DatasetValidationResult(
        "valid" if valid else "invalid",
        profile,
        validation_level,
        safe_identifier,
        safe_display_name,
        len(ordered_categories),
        {name: mapping[name] for name in ordered_categories},
        category_counts,
        normal_training_eligible,
        training_eligible,
        evaluation_eligible,
        current_classifier_eligible,
        tuple(evaluation_capabilities),
        fingerprint,
        "SHA-256 of sorted relative image/mask paths, byte sizes, and per-file SHA-256; excludes absolute location and ignored documentation files",
        errors,
        warnings,
        tuple(sorted(ignored)),
        spec,
    )


def _empty_result(
    profile: DatasetProfile,
    level: ValidationLevel,
    issues: list[ValidationIssue],
) -> DatasetValidationResult:
    return DatasetValidationResult(
        "invalid", profile, level, None, None, 0, {}, {}, False, False, False,
        False, (), None,
        "SHA-256 of sorted relative image/mask paths, byte sizes, and per-file SHA-256",
        tuple(issues), (), (), None,
    )
