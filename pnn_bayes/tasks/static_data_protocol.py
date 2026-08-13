"""Leakage-free static-image data protocol for NCS revision experiments.

The development API intentionally cannot load ``reserved_final``.  Final
evaluation will use a separate evaluator and unlock token; pilot and training
code therefore have no final-set capability to call accidentally.
"""
from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch.utils.data import Dataset


DEVELOPMENT_ROLES = frozenset(
    {"model_train", "checkpoint_val", "deployment_calibration", "pilot_eval"}
)
DEVELOPMENT_ROLE_ORDER = (
    "model_train",
    "checkpoint_val",
    "deployment_calibration",
    "pilot_eval",
)
SEALED_ROLE = "reserved_final"
SEALED_SCHEMA_ID = "ncs-stage1/sealed-final-capability"
ALL_ROLES = (
    "model_train",
    "checkpoint_val",
    "deployment_calibration",
    "pilot_eval",
    SEALED_ROLE,
)


@dataclass(frozen=True)
class StaticTensorSplit:
    x: torch.Tensor
    y: torch.Tensor
    original_indices: torch.Tensor

    def __len__(self) -> int:
        return int(self.y.numel())


class ProtocolDataset(Dataset):
    """Dataset view with manifest indices and an explicit label map."""

    def __init__(
        self,
        base: Dataset,
        original_indices: Sequence[int],
        class_map: Mapping[int, int],
    ) -> None:
        self.base = base
        self.original_indices = tuple(int(i) for i in original_indices)
        self.class_map = {int(k): int(v) for k, v in class_map.items()}

    def __len__(self) -> int:
        return len(self.original_indices)

    def __getitem__(self, position: int):
        original_index = self.original_indices[int(position)]
        x, original_label = self.base[original_index]
        label = int(original_label)
        if label not in self.class_map:
            raise RuntimeError(
                f"manifest index {original_index} has label {label}, "
                "which is absent from class_map"
            )
        return x, self.class_map[label]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _indices_sha256(indices: Sequence[int]) -> str:
    h = hashlib.sha256()
    for index in indices:
        h.update(struct.pack("<q", int(index)))
    return h.hexdigest()


def _derived_seed(base_seed: int, *parts: object) -> int:
    payload = json.dumps(
        [int(base_seed), *[str(p) for p in parts]],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _dataset_class(dataset_kind: str):
    kind = dataset_kind.lower()
    if kind == "mnist":
        from torchvision.datasets import MNIST

        return MNIST, "MNIST"
    if kind in {"fashion_mnist", "fashionmnist", "fashion-mnist", "fmnist"}:
        from torchvision.datasets import FashionMNIST

        return FashionMNIST, "FashionMNIST"
    raise ValueError(f"unsupported dataset_kind={dataset_kind!r}")


def resolve_dataset_root(dataset_root: str | Path, dataset_kind: str) -> tuple[Path, Path]:
    """Return ``(torchvision_root, raw_dir)`` for common root spellings."""
    root = Path(dataset_root).expanduser().resolve()
    _cls, directory_name = _dataset_class(dataset_kind)
    candidates = (
        (root, root / directory_name / "raw"),
        (root.parent, root / "raw"),
        (root.parent.parent, root),
    )
    required = {"train-images-idx3-ubyte", "train-labels-idx1-ubyte"}
    for torchvision_root, raw_dir in candidates:
        if raw_dir.is_dir() and required.issubset({p.name for p in raw_dir.iterdir()}):
            return torchvision_root, raw_dir
    raise FileNotFoundError(
        f"could not locate {directory_name}/raw training files beneath {root}"
    )


def build_stratified_indices(
    labels: torch.Tensor,
    *,
    class_map: Mapping[int, int],
    per_class_counts: Mapping[str, int],
    seed: int,
) -> dict[str, list[int]]:
    """Build deterministic, mutually disjoint original-index lists."""
    if set(per_class_counts) != set(ALL_ROLES):
        raise ValueError(
            f"per_class_counts keys must be exactly {ALL_ROLES}; "
            f"got {tuple(per_class_counts)}"
        )
    counts = {role: int(per_class_counts[role]) for role in ALL_ROLES}
    if any(value <= 0 for value in counts.values()):
        raise ValueError(f"every per-class count must be positive: {counts}")

    flat_labels = torch.as_tensor(labels, dtype=torch.int64).reshape(-1)
    result: dict[str, list[int]] = {role: [] for role in ALL_ROLES}
    for original_class in sorted(int(k) for k in class_map):
        available = torch.nonzero(flat_labels == original_class, as_tuple=False).reshape(-1)
        required = sum(counts.values())
        if int(available.numel()) < required:
            raise ValueError(
                f"class {original_class} has {available.numel()} samples; "
                f"requires {required}"
            )
        generator = torch.Generator().manual_seed(
            _derived_seed(seed, "class", original_class)
        )
        ordered = available[torch.randperm(available.numel(), generator=generator)]
        cursor = 0
        for role in ALL_ROLES:
            stop = cursor + counts[role]
            result[role].extend(int(i) for i in ordered[cursor:stop].tolist())
            cursor = stop

    for role in ALL_ROLES:
        generator = torch.Generator().manual_seed(_derived_seed(seed, "role", role))
        values = torch.tensor(result[role], dtype=torch.int64)
        values = values[torch.randperm(values.numel(), generator=generator)]
        result[role] = [int(i) for i in values.tolist()]
    return result


def generate_manifest(
    *,
    dataset_root: str | Path,
    dataset_kind: str,
    class_map: Mapping[int, int],
    per_class_counts: Mapping[str, int],
    seed: int,
) -> dict[str, Any]:
    """Generate a manifest from the official training partition only."""
    dataset_cls, directory_name = _dataset_class(dataset_kind)
    torchvision_root, raw_dir = resolve_dataset_root(dataset_root, dataset_kind)
    dataset = dataset_cls(root=str(torchvision_root), train=True, download=False)
    labels = torch.as_tensor(dataset.targets, dtype=torch.int64)
    normalized_map = {int(k): int(v) for k, v in class_map.items()}
    indices = build_stratified_indices(
        labels,
        class_map=normalized_map,
        per_class_counts=per_class_counts,
        seed=seed,
    )

    split_payload: dict[str, Any] = {}
    for role in ALL_ROLES:
        role_indices = indices[role]
        histogram: dict[str, int] = {}
        for original_class in sorted(normalized_map):
            n = sum(int(labels[i]) == original_class for i in role_indices)
            histogram[str(original_class)] = int(n)
        split_payload[role] = {
            "n": len(role_indices),
            "original_indices": role_indices,
            "index_encoding": "little-endian signed int64 in listed order",
            "index_sha256": _indices_sha256(role_indices),
            "original_class_histogram": histogram,
        }

    raw_files = {}
    for name in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte"):
        file_path = raw_dir / name
        raw_files[name] = {
            "size_bytes": file_path.stat().st_size,
            "sha256": _sha256_file(file_path),
        }

    return {
        "schema_id": "ncs-stage1/static-split-manifest",
        "schema_version": 1,
        "purpose": "exploratory_stage1_directional_pilot",
        "dataset_kind": dataset_kind,
        "torchvision_directory": directory_name,
        "source_partition": "official_train",
        "source_n": len(dataset),
        "class_map": {str(k): v for k, v in sorted(normalized_map.items())},
        "per_class_counts": {role: int(per_class_counts[role]) for role in ALL_ROLES},
        "generator": {
            "algorithm": "per-class torch.randperm then per-role torch.randperm",
            "torch_generator": "CPU MT19937",
            "base_seed": int(seed),
            "derived_seed": "SHA256(JSON([base_seed,scope,value])) first8 bytes big-endian",
        },
        "raw_files": raw_files,
        "splits": split_payload,
        "pairwise_intersections": {
            f"{left}__{right}": len(
                set(indices[left]).intersection(indices[right])
            )
            for left_index, left in enumerate(ALL_ROLES)
            for right in ALL_ROLES[left_index + 1 :]
        },
    }


def write_manifest(manifest: Mapping[str, Any], output_path: str | Path) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        manifest,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    path.write_bytes(payload + b"\n")
    return hashlib.sha256(payload + b"\n").hexdigest()


def split_capabilities(
    full_manifest: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Create physically separate training, pilot and sealed capabilities."""
    full = json.loads(json.dumps(full_manifest))
    sealed_entry = full["splits"][SEALED_ROLE]
    common = {
        key: value
        for key, value in full.items()
        if key not in {"splits", "pairwise_intersections", "purpose"}
    }
    commitments = {
        role: full["splits"][role]["index_sha256"] for role in ALL_ROLES
    }

    def _capability(name: str, roles: tuple[str, ...]) -> dict[str, Any]:
        return {
            **common,
            "purpose": f"exploratory_stage1_{name}_capability",
            "capability": name,
            "splits": {role: full["splits"][role] for role in roles},
            "hidden_split_commitments": {
                role: commitments[role] for role in ALL_ROLES if role not in roles
            },
            "pairwise_intersections": {
                key: value
                for key, value in full["pairwise_intersections"].items()
                if all(role in roles for role in key.split("__"))
            },
            "generation_assertion": "all five roles were pairwise disjoint before capability separation",
        }

    training = _capability("training_only", ("model_train", "checkpoint_val"))
    pilot = _capability(
        "pilot_only", ("deployment_calibration", "pilot_eval")
    )
    sealed = {
        "schema_id": "ncs-stage1/sealed-final-capability",
        "schema_version": 1,
        "dataset_kind": full["dataset_kind"],
        "source_partition": full["source_partition"],
        "class_map": full["class_map"],
        "raw_files": full["raw_files"],
        "role": SEALED_ROLE,
        "split": sealed_entry,
        "development_commitments": {
            role: full["splits"][role]["index_sha256"]
            for role in DEVELOPMENT_ROLE_ORDER
        },
        "pilot_bundle_policy": "this file must not be copied to Nandi with Stage-1 jobs",
    }
    return training, pilot, sealed


def verify_manifest(
    manifest_path: str | Path,
    *,
    dataset_root: str | Path,
    expected_manifest_sha256: str,
) -> dict[str, Any]:
    path = Path(manifest_path)
    actual_manifest_sha256 = _sha256_file(path)
    if actual_manifest_sha256 != expected_manifest_sha256:
        raise ValueError(
            f"manifest SHA-256 mismatch: expected={expected_manifest_sha256} "
            f"actual={actual_manifest_sha256} path={path}"
        )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_id") != "ncs-stage1/static-split-manifest":
        raise ValueError(f"unexpected manifest schema in {path}")
    dataset_kind = str(manifest["dataset_kind"])
    dataset_cls, _directory_name = _dataset_class(dataset_kind)
    torchvision_root, raw_dir = resolve_dataset_root(dataset_root, dataset_kind)
    for name, expected in manifest["raw_files"].items():
        file_path = raw_dir / name
        if file_path.stat().st_size != int(expected["size_bytes"]):
            raise ValueError(f"raw size mismatch: {file_path}")
        if _sha256_file(file_path) != expected["sha256"]:
            raise ValueError(f"raw SHA-256 mismatch: {file_path}")

    dataset = dataset_cls(root=str(torchvision_root), train=True, download=False)
    labels = torch.as_tensor(dataset.targets, dtype=torch.int64)
    class_map = {int(k): int(v) for k, v in manifest["class_map"].items()}
    seen: set[int] = set()
    expected_roles = {
        "training_only": {"model_train", "checkpoint_val"},
        "pilot_only": {"deployment_calibration", "pilot_eval"},
        "calibration_only": {"deployment_calibration"},
    }.get(manifest.get("capability"))
    if expected_roles is None:
        raise ValueError(f"manifest is not a Stage-1 capability: {path}")
    if set(manifest["splits"]) != expected_roles:
        raise ValueError(
            f"capability={manifest.get('capability')} exposes wrong roles"
        )
    if SEALED_ROLE in manifest["splits"]:
        raise ValueError("development manifest exposes reserved_final indices")
    hidden = manifest.get("hidden_split_commitments", {})
    if any(isinstance(value, dict) for value in hidden.values()):
        raise ValueError("hidden split commitment leaks structured data")

    for role in manifest["splits"]:
        entry = manifest["splits"][role]
        indices = [int(i) for i in entry["original_indices"]]
        if len(indices) != int(entry["n"]):
            raise ValueError(f"n mismatch for role={role}")
        if _indices_sha256(indices) != entry["index_sha256"]:
            raise ValueError(f"index SHA-256 mismatch for role={role}")
        overlap = seen.intersection(indices)
        if overlap:
            raise ValueError(f"split overlap at role={role}: {sorted(overlap)[:5]}")
        seen.update(indices)
        if any(i < 0 or i >= len(dataset) for i in indices):
            raise ValueError(f"out-of-range index in role={role}")
        if any(int(labels[i]) not in class_map for i in indices):
            raise ValueError(f"class-map violation in role={role}")
    if any(int(v) != 0 for v in manifest["pairwise_intersections"].values()):
        raise ValueError("manifest records a nonzero pairwise intersection")
    return manifest


def _validate_sha256(value: object, *, field: str) -> str:
    normalized = str(value).lower()
    if len(normalized) != 64 or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        raise ValueError(f"{field} must be a 64-character SHA-256 hex digest")
    return normalized


def verify_sealed_manifest(
    manifest_path: str | Path,
    *,
    dataset_root: str | Path,
    expected_manifest_sha256: str,
    expected_reserved_final_index_sha256: str,
) -> dict[str, Any]:
    """Verify the physically separate ``reserved_final`` capability.

    This is intentionally not an option on :func:`verify_manifest`: sealed
    evaluation code receives a different schema and the development loader
    remains incapable of exposing final-set indices.
    """
    path = Path(manifest_path)
    expected_manifest = _validate_sha256(
        expected_manifest_sha256, field="expected_manifest_sha256"
    )
    actual_manifest = _sha256_file(path)
    if actual_manifest != expected_manifest:
        raise ValueError(
            f"sealed manifest SHA-256 mismatch: expected={expected_manifest} "
            f"actual={actual_manifest} path={path}"
        )

    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_id") != SEALED_SCHEMA_ID:
        raise ValueError(f"unexpected sealed manifest schema in {path}")
    if manifest.get("schema_version") != 1:
        raise ValueError(f"unsupported sealed manifest schema version in {path}")
    if manifest.get("role") != SEALED_ROLE:
        raise ValueError(f"sealed capability does not expose {SEALED_ROLE!r}")
    if manifest.get("source_partition") != "official_train":
        raise ValueError("sealed capability must use source_partition=official_train")
    if "splits" in manifest or "capability" in manifest:
        raise ValueError("sealed capability contains development-manifest fields")

    expected_commitment = _validate_sha256(
        expected_reserved_final_index_sha256,
        field="expected_reserved_final_index_sha256",
    )
    split = manifest.get("split")
    if not isinstance(split, dict):
        raise ValueError("sealed capability is missing its split payload")
    recorded_commitment = _validate_sha256(
        split.get("index_sha256"), field="split.index_sha256"
    )
    if recorded_commitment != expected_commitment:
        raise ValueError(
            "reserved_final commitment mismatch: "
            f"expected={expected_commitment} recorded={recorded_commitment}"
        )
    indices = [int(index) for index in split.get("original_indices", [])]
    if len(indices) != int(split.get("n", -1)):
        raise ValueError("reserved_final n does not match its index list")
    if len(indices) != len(set(indices)):
        raise ValueError("reserved_final contains duplicate indices")
    if _indices_sha256(indices) != recorded_commitment:
        raise ValueError("reserved_final indices do not match their commitment")

    development_commitments = manifest.get("development_commitments")
    if not isinstance(development_commitments, dict) or set(
        development_commitments
    ) != set(DEVELOPMENT_ROLE_ORDER):
        raise ValueError("sealed capability has incomplete development commitments")
    for role, commitment in development_commitments.items():
        _validate_sha256(commitment, field=f"development_commitments.{role}")

    dataset_kind = str(manifest["dataset_kind"])
    dataset_cls, _directory_name = _dataset_class(dataset_kind)
    torchvision_root, raw_dir = resolve_dataset_root(dataset_root, dataset_kind)
    raw_files = manifest.get("raw_files")
    required_raw = {"train-images-idx3-ubyte", "train-labels-idx1-ubyte"}
    if not isinstance(raw_files, dict) or set(raw_files) != required_raw:
        raise ValueError("sealed capability has an unexpected raw-file inventory")
    for name, expected in raw_files.items():
        file_path = raw_dir / name
        if file_path.stat().st_size != int(expected["size_bytes"]):
            raise ValueError(f"raw size mismatch: {file_path}")
        expected_raw_sha = _validate_sha256(
            expected["sha256"], field=f"raw_files.{name}.sha256"
        )
        if _sha256_file(file_path) != expected_raw_sha:
            raise ValueError(f"raw SHA-256 mismatch: {file_path}")

    dataset = dataset_cls(root=str(torchvision_root), train=True, download=False)
    labels = torch.as_tensor(dataset.targets, dtype=torch.int64)
    class_map = {int(key): int(value) for key, value in manifest["class_map"].items()}
    if len(class_map) != len(set(class_map.values())):
        raise ValueError("sealed class_map output labels are not one-to-one")
    if sorted(class_map.values()) != list(range(len(class_map))):
        raise ValueError("sealed class_map output labels must be contiguous from zero")
    if any(index < 0 or index >= len(dataset) for index in indices):
        raise ValueError("reserved_final contains an out-of-range index")
    if any(int(labels[index]) not in class_map for index in indices):
        raise ValueError("reserved_final contains a class-map violation")

    observed_histogram = {
        str(original_class): sum(
            int(labels[index]) == original_class for index in indices
        )
        for original_class in sorted(class_map)
    }
    if split.get("original_class_histogram") != observed_histogram:
        raise ValueError("reserved_final class histogram mismatch")
    return manifest


def load_sealed_dataset(
    manifest_path: str | Path,
    *,
    dataset_root: str | Path,
    expected_manifest_sha256: str,
    expected_reserved_final_index_sha256: str,
    transform=None,
) -> ProtocolDataset:
    """Load only ``reserved_final`` from the dedicated sealed capability."""
    manifest = verify_sealed_manifest(
        manifest_path,
        dataset_root=dataset_root,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_reserved_final_index_sha256=expected_reserved_final_index_sha256,
    )
    dataset_kind = str(manifest["dataset_kind"])
    dataset_cls, _directory_name = _dataset_class(dataset_kind)
    torchvision_root, _raw_dir = resolve_dataset_root(dataset_root, dataset_kind)
    base = dataset_cls(
        root=str(torchvision_root),
        train=True,
        download=False,
        transform=transform,
    )
    class_map = {int(key): int(value) for key, value in manifest["class_map"].items()}
    return ProtocolDataset(
        base,
        manifest["split"]["original_indices"],
        class_map,
    )


def materialize_sealed_split(
    manifest_path: str | Path,
    *,
    dataset_root: str | Path,
    expected_manifest_sha256: str,
    expected_reserved_final_index_sha256: str,
    transform=None,
) -> StaticTensorSplit:
    dataset = load_sealed_dataset(
        manifest_path,
        dataset_root=dataset_root,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_reserved_final_index_sha256=expected_reserved_final_index_sha256,
        transform=transform,
    )
    # py3.9-compatible strict transpose: every item must be an (x, y) pair
    # (strictly stronger than zip(..., strict=True), which only rejects
    # ragged unpacking).
    pairs = [dataset[index] for index in range(len(dataset))]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("sealed dataset items must be (x, y) pairs")
    xs, ys = zip(*pairs)
    return StaticTensorSplit(
        x=torch.stack(list(xs), dim=0),
        y=torch.tensor(ys, dtype=torch.int64),
        original_indices=torch.tensor(dataset.original_indices, dtype=torch.int64),
    )


def load_development_dataset(
    manifest_path: str | Path,
    *,
    dataset_root: str | Path,
    expected_manifest_sha256: str,
    role: str,
    transform=None,
) -> ProtocolDataset:
    """Load a development role.  ``reserved_final`` is not an accepted role."""
    if role not in DEVELOPMENT_ROLES:
        raise PermissionError(
            f"role={role!r} is unavailable to development code; "
            f"allowed={sorted(DEVELOPMENT_ROLES)}"
        )
    manifest = verify_manifest(
        manifest_path,
        dataset_root=dataset_root,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    if role not in manifest["splits"]:
        raise PermissionError(
            f"role={role!r} is not present in capability={manifest['capability']}"
        )
    dataset_cls, _directory_name = _dataset_class(str(manifest["dataset_kind"]))
    torchvision_root, _raw_dir = resolve_dataset_root(
        dataset_root, str(manifest["dataset_kind"])
    )
    base = dataset_cls(
        root=str(torchvision_root),
        train=True,
        download=False,
        transform=transform,
    )
    class_map = {int(k): int(v) for k, v in manifest["class_map"].items()}
    return ProtocolDataset(
        base,
        manifest["splits"][role]["original_indices"],
        class_map,
    )


def materialize_development_split(
    manifest_path: str | Path,
    *,
    dataset_root: str | Path,
    expected_manifest_sha256: str,
    role: str,
    transform=None,
) -> StaticTensorSplit:
    dataset = load_development_dataset(
        manifest_path,
        dataset_root=dataset_root,
        expected_manifest_sha256=expected_manifest_sha256,
        role=role,
        transform=transform,
    )
    # py3.9-compatible strict transpose (see materialize note above).
    pairs = [dataset[i] for i in range(len(dataset))]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("sealed dataset items must be (x, y) pairs")
    xs, ys = zip(*pairs)
    return StaticTensorSplit(
        x=torch.stack(list(xs), dim=0),
        y=torch.tensor(ys, dtype=torch.int64),
        original_indices=torch.tensor(dataset.original_indices, dtype=torch.int64),
    )


__all__ = [
    "ALL_ROLES",
    "DEVELOPMENT_ROLES",
    "DEVELOPMENT_ROLE_ORDER",
    "SEALED_ROLE",
    "SEALED_SCHEMA_ID",
    "ProtocolDataset",
    "StaticTensorSplit",
    "build_stratified_indices",
    "generate_manifest",
    "load_development_dataset",
    "load_sealed_dataset",
    "materialize_development_split",
    "materialize_sealed_split",
    "resolve_dataset_root",
    "split_capabilities",
    "verify_manifest",
    "verify_sealed_manifest",
    "write_manifest",
]
