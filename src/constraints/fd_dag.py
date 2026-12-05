"""FD-DAG specification loader, validation, and feature-group indexing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml


@dataclass(frozen=True)
class FDDAGSpec:
    """Validated extractor-matched Feature Dependency DAG specification."""

    extractor: dict[str, Any]
    feature_names: tuple[str, ...]
    immutable: tuple[str, ...]
    env: tuple[str, ...]
    action_primitive: tuple[str, ...]
    monotonic_nonneg_primitives: tuple[str, ...]
    bounded_shape_vars: tuple[str, ...]
    deterministic_dep: tuple[str, ...]
    integer_features: tuple[str, ...]
    default_budget: dict[str, float]
    tolerances: dict[str, float]
    name_to_idx: dict[str, int]

    def index(self, name: str) -> int:
        return self.name_to_idx[name]

    def indices(self, names: Sequence[str]) -> list[int]:
        return [self.name_to_idx[name] for name in names]

    def frozen_indices(self) -> list[int]:
        """Indices of nodes with zero offline delta (F_imm + F_env)."""
        return self.indices(self.immutable) + self.indices(self.env)

    def mutable_indices(self) -> list[int]:
        """Indices of offline mutable/dependent nodes (F_act+ + F_dep^det)."""
        return self.indices(self.action_primitive) + self.indices(self.deterministic_dep)

    def feature_masking_keep_indices(self) -> list[int]:
        """Indices retained by the Feature-Masking baseline (only F_imm + F_env)."""
        return sorted(self.frozen_indices())

    def coverage_summary(self) -> dict[str, Any]:
        total = len(self.feature_names)
        return {
            "extractor_name": self.extractor.get("name"),
            "extractor_commit": self.extractor.get("commit"),
            "variance_denominator": self.extractor.get("variance_denominator"),
            "total_features": total,
            "n_immutable": len(self.immutable),
            "n_env": len(self.env),
            "n_action_primitive": len(self.action_primitive),
            "n_monotonic_nonneg_primitives": len(self.monotonic_nonneg_primitives),
            "n_bounded_shape_vars": len(self.bounded_shape_vars),
            "n_deterministic_dep": len(self.deterministic_dep),
            "n_integer_features": len(self.integer_features),
            "frozen_fraction": float(len(self.frozen_indices())) / float(total),
            "mutable_fraction": float(len(self.mutable_indices())) / float(total),
        }


def load_fd_dag(yaml_path: str | Path) -> FDDAGSpec:
    """Load and validate an FD-DAG YAML file."""
    path = Path(yaml_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    feature_names = tuple(raw["feature_names"])
    if len(feature_names) != len(set(feature_names)):
        raise ValueError("Duplicate entries detected in feature_names")

    groups = raw["node_groups"]
    immutable = tuple(groups["immutable"])
    env = tuple(groups["env"])
    action_primitive = tuple(groups["action_primitive"])
    monotonic_nonneg_primitives = tuple(groups["monotonic_nonneg_primitives"])
    bounded_shape_vars = tuple(groups["bounded_shape_vars"])
    deterministic_dep = tuple(groups["deterministic_dep"])
    integer_features = tuple(raw.get("integer_features", ()))

    for group_name, items in (
        ("immutable", immutable),
        ("env", env),
        ("action_primitive", action_primitive),
        ("monotonic_nonneg_primitives", monotonic_nonneg_primitives),
        ("bounded_shape_vars", bounded_shape_vars),
        ("deterministic_dep", deterministic_dep),
        ("integer_features", integer_features),
    ):
        if len(items) != len(set(items)):
            raise ValueError(f"Duplicate entries detected in group {group_name!r}")

    if set(monotonic_nonneg_primitives) & set(bounded_shape_vars):
        raise ValueError("monotonic_nonneg_primitives and bounded_shape_vars must be disjoint")
    if set(monotonic_nonneg_primitives) | set(bounded_shape_vars) != set(action_primitive):
        raise ValueError("monotonic_nonneg_primitives + bounded_shape_vars must partition action_primitive")

    partition_sets = [set(immutable), set(env), set(action_primitive), set(deterministic_dep)]
    for i in range(len(partition_sets)):
        for j in range(i + 1, len(partition_sets)):
            overlap = partition_sets[i] & partition_sets[j]
            if overlap:
                raise ValueError(f"Overlapping node groups detected: {sorted(overlap)}")

    union_all = set().union(*partition_sets)
    feature_set = set(feature_names)
    if union_all != feature_set:
        missing = sorted(feature_set - union_all)
        extra = sorted(union_all - feature_set)
        raise ValueError(f"Node groups do not match feature_names (missing={missing}, extra={extra})")

    if not set(integer_features).issubset(feature_set):
        unknown_int = sorted(set(integer_features) - feature_set)
        raise ValueError(f"Unknown integer_features: {unknown_int}")

    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    default_budget = {k: float(v) for k, v in raw.get("default_budget", {}).items()}
    tolerances = {k: float(v) for k, v in raw.get("tolerances", {"rtol": 1e-3, "atol": 1e-2}).items()}

    return FDDAGSpec(
        extractor=dict(raw["extractor"]),
        feature_names=feature_names,
        immutable=immutable,
        env=env,
        action_primitive=action_primitive,
        monotonic_nonneg_primitives=monotonic_nonneg_primitives,
        bounded_shape_vars=bounded_shape_vars,
        deterministic_dep=deterministic_dep,
        integer_features=integer_features,
        default_budget=default_budget,
        tolerances=tolerances,
        name_to_idx=name_to_idx,
    )
