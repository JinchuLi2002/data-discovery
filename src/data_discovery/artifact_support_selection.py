from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from jsonschema import Draft202012Validator


_SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"
_ARTIFACT_SUPPORT_REPORT_SCHEMA_PATH = _SCHEMA_DIR / "artifact_support_report.schema.json"
_ARTIFACT_SELECTION_RESULT_SCHEMA_PATH = _SCHEMA_DIR / "artifact_selection_result.schema.json"

_SYNTHETIC_NODE_TYPES: Set[str] = {
    "analysis_objective",
    "validation_definition",
    "adjustment_set_definition",
}
_STOPWORDS: Set[str] = {
    "a",
    "an",
    "analysis",
    "and",
    "are",
    "as",
    "be",
    "by",
    "definition",
    "explicit",
    "final",
    "for",
    "from",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "required",
    "rule",
    "set",
    "source",
    "spec",
    "that",
    "the",
    "this",
    "to",
    "used",
    "using",
    "value",
    "version",
    "with",
}
_HIGH_SIGNAL_TOKENS: Set[str] = {
    "annotation",
    "assay",
    "biomarker",
    "bladder",
    "cancer",
    "clinical",
    "cohort",
    "comparator",
    "encounter",
    "episode",
    "exposure",
    "expression",
    "feature",
    "file",
    "gene",
    "histology",
    "ici",
    "identifier",
    "image",
    "label",
    "measurement",
    "metastatic",
    "molecular",
    "outcome",
    "patient",
    "pathology",
    "predictor",
    "pretreatment",
    "response",
    "sample",
    "sensor",
    "slide",
    "specimen",
    "stage",
    "survival",
    "treatment",
    "tumor",
    "variable",
    "wsi",
}
_NON_ARTIFACT_EXPLICIT_CONSTRAINT_FIELDS: Set[str] = {
    "adjustment_set",
    "estimand",
    "time_anchor",
    "validation_requirement",
}
_GENERIC_POPULATION_TOKENS: Set[str] = {
    "case",
    "cases",
    "cancer",
    "cohort",
    "cohorts",
    "participant",
    "participants",
    "patient",
    "patients",
    "sample",
    "samples",
    "subject",
    "subjects",
    "tumor",
    "tumors",
}
_ICI_ALIAS_TOKENS: Set[str] = {
    "atezolizumab",
    "avelumab",
    "checkpoint",
    "durvalumab",
    "ici",
    "immunotherapy",
    "nivolumab",
    "pembrolizumab",
}
_SURVIVAL_ALIAS_TOKENS: Set[str] = {
    "death",
    "deceased",
    "expired",
    "followup",
    "last_known_survival_status",
    "os",
    "os_event",
    "os_in_days",
    "os_months",
    "survival",
}
_RESPONSE_ALIAS_TOKENS: Set[str] = {
    "best_response",
    "clinical_response",
    "recist",
    "response",
}
_METASTATIC_ALIAS_TOKENS: Set[str] = {
    "m1",
    "metastases",
    "metastasis",
    "metastatic",
}
_BLADDER_ALIAS_TOKENS: Set[str] = {
    "bladder",
    "urothelial",
}
_ASSAY_ALIAS_TOKENS: Set[str] = {
    "assay",
    "biomarker",
    "expression",
    "ihc",
    "if",
    "immunofluorescence",
    "measurement",
    "stain",
    "staining",
    "tumor",
}
_REQUIREMENT_ROLES: Tuple[str, ...] = ("input", "output", "constraint", "context", "join")
_DEFAULT_ARTIFACT_SUPPORT_POLICY: Dict[str, Any] = {
    "schema_version": "artifact_support_policy_v2",
    "policy_name": "default_artifact_support_policy",
    "policy_version": "artifact_support_policy_v2",
    "evidence_signal_weights": {
        "exact_field_name": 6,
        "key_field_name": 4,
        "linkage_field_name": 4,
        "time_field_name": 4,
        "alias_group_match": 4,
        "join_kind_match": 3,
        "token_overlap": 1,
        "high_signal_token_bonus": 1,
        "artifact_field_evidence_bonus": 1,
        "preview_evidence_bonus": 1,
        "semantic_tag_evidence_bonus": 1,
        "observed_entity_evidence_bonus": 1,
        "path_token_evidence_bonus": 0,
        "generic_other_evidence_bonus": 0,
    },
    "generic_evidence_penalties": {
        "path_token_only": 2,
        "semantic_tag_only": 1,
        "generic_other_only": 1,
        "no_field_evidence": 1,
    },
    "requirement_score_thresholds": {
        "constraint": 4,
        "port": 4,
        "context": 3,
        "join": 4,
    },
    "requirement_role_weights": {
        "input": 100,
        "output": 100,
        "constraint": 100,
        "context": 100,
        "join": 100,
    },
    "target_type_multipliers": {
        "node_default": 100,
        "edge_default": 100,
        "cohort_definition": 90,
        "exposure_definition": 100,
        "treated_exposure_definition": 100,
        "comparator_exposure_definition": 100,
        "predictor_measurement": 125,
        "molecular_predictor_measurement": 140,
        "image_predictor_measurement": 140,
        "raw_predictor_measurement": 125,
        "pretreatment_predictor_alignment": 115,
        "outcome_measurement": 125,
        "clinical_outcome_measurement": 140,
        "survival_outcome_measurement": 140,
        "treated_outcome_measurement": 125,
        "comparator_outcome_measurement": 125,
        "response_label": 120,
        "treated_response_label": 120,
        "comparator_response_label": 120,
        "validation_definition": 90,
        "entity_set": 90,
        "identifier_mapping": 120,
        "measurement_source": 125,
        "feature_source": 130,
        "label_source": 130,
        "modality_source": 110,
        "time_index_source": 110,
        "provenance_source": 80,
    },
    "target_requirement_role_weights": {
        "node_default": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "edge_default": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "cohort_definition": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "predictor_measurement": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "molecular_predictor_measurement": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "image_predictor_measurement": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "raw_predictor_measurement": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "pretreatment_predictor_alignment": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "outcome_measurement": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "clinical_outcome_measurement": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "survival_outcome_measurement": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "treated_outcome_measurement": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "comparator_outcome_measurement": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "response_label": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "treated_response_label": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "comparator_response_label": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
        "validation_definition": {
            "input": 100,
            "output": 100,
            "constraint": 100,
            "context": 100,
            "join": 100,
        },
    },
    "support_level_thresholds": {
        "node_default": {"full_coverage_percent": 100, "partial_coverage_percent": 34},
        "edge_default": {"full_coverage_percent": 100, "partial_coverage_percent": 34},
        "cohort_definition": {"full_coverage_percent": 75, "partial_coverage_percent": 34},
        "predictor_measurement": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "molecular_predictor_measurement": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "image_predictor_measurement": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "raw_predictor_measurement": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "pretreatment_predictor_alignment": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "outcome_measurement": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "clinical_outcome_measurement": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "survival_outcome_measurement": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "treated_outcome_measurement": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "comparator_outcome_measurement": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "response_label": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "treated_response_label": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "comparator_response_label": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "validation_definition": {"full_coverage_percent": 75, "partial_coverage_percent": 34},
        "entity_set": {"full_coverage_percent": 75, "partial_coverage_percent": 34},
        "identifier_mapping": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "measurement_source": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "feature_source": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "label_source": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "modality_source": {"full_coverage_percent": 75, "partial_coverage_percent": 34},
        "time_index_source": {"full_coverage_percent": 100, "partial_coverage_percent": 50},
        "provenance_source": {"full_coverage_percent": 75, "partial_coverage_percent": 34},
    },
    "evidence_limits": {
        "constraint_max_items": 6,
        "port_max_items": 4,
        "context_max_items": 4,
        "target_max_items": 8,
    },
    "support_shape_controls": {
        "strong_margin_threshold": 2,
        "concentrated_requirement_bonus": 0,
        "diffuse_requirement_penalty": 0,
        "single_artifact_full_target_bonus": 0,
        "single_artifact_near_full_bonus": 0,
    },
    "join_tokens": {
        "time_anchor": ["date", "time", "timestamp", "start"],
    },
}
_DEFAULT_ARTIFACT_SELECTION_POLICY: Dict[str, Any] = {
    "schema_version": "artifact_selection_policy_v1",
    "policy_name": "default_artifact_selection_policy",
    "policy_version": "artifact_selection_policy_v1",
    "selection_strategy": "greedy_coverage_v1",
    "selection_gain_weights": {
        "new_requirement_weight": 100,
        "node_requirement_weight": 100,
        "edge_requirement_weight": 20,
        "full_target_bonus": 0,
        "partial_target_bonus": 0,
        "single_artifact_sufficiency_bonus": 0,
        "cross_artifact_stitching_penalty": 0,
        "whole_slide_image_directory_bonus": 50,
    },
    "tie_break_preferences": {
        "prefer_smaller_size_bytes_on_equal_gain": True,
        "prefer_lexicographically_smaller_relative_path_on_equal_gain_and_size": True,
    },
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_hex(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _load_schema(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _deep_merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {str(key): value for key, value in base.items()}
    for key, value in override.items():
        key_str = str(key)
        if isinstance(value, Mapping) and isinstance(merged.get(key_str), Mapping):
            merged[key_str] = _deep_merge_dicts(
                dict(merged.get(key_str) or {}),
                value,
            )
        else:
            merged[key_str] = value
    return merged


def build_default_artifact_support_policy() -> Dict[str, Any]:
    return json.loads(_canonical_json(_DEFAULT_ARTIFACT_SUPPORT_POLICY))


def build_default_artifact_selection_policy() -> Dict[str, Any]:
    return json.loads(_canonical_json(_DEFAULT_ARTIFACT_SELECTION_POLICY))


def resolve_artifact_support_policy(policy: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    return _normalize_artifact_support_policy(policy)


def resolve_artifact_selection_policy(policy: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    return _normalize_artifact_selection_policy(policy)


def _normalize_artifact_support_policy(policy: Mapping[str, Any] | None) -> Dict[str, Any]:
    if policy is None:
        merged = build_default_artifact_support_policy()
    elif isinstance(policy, Mapping):
        merged = _deep_merge_dicts(build_default_artifact_support_policy(), policy)
    else:
        raise TypeError("support_policy must be a mapping when provided")
    merged["schema_version"] = "artifact_support_policy_v2"
    merged["policy_name"] = str(merged.get("policy_name") or "default_artifact_support_policy")
    merged["policy_version"] = str(merged.get("policy_version") or "artifact_support_policy_v2")

    evidence_signal_weights = dict(merged.get("evidence_signal_weights") or {})
    generic_evidence_penalties = dict(merged.get("generic_evidence_penalties") or {})
    requirement_score_thresholds = dict(merged.get("requirement_score_thresholds") or {})
    requirement_role_weights = dict(merged.get("requirement_role_weights") or {})
    target_type_multipliers = dict(merged.get("target_type_multipliers") or {})
    target_requirement_role_weights = dict(merged.get("target_requirement_role_weights") or {})
    support_level_thresholds = dict(merged.get("support_level_thresholds") or {})
    evidence_limits = dict(merged.get("evidence_limits") or {})
    support_shape_controls = dict(merged.get("support_shape_controls") or {})
    join_tokens = dict(merged.get("join_tokens") or {})

    merged["evidence_signal_weights"] = {
        "exact_field_name": max(0, int(evidence_signal_weights.get("exact_field_name", 6) or 0)),
        "key_field_name": max(0, int(evidence_signal_weights.get("key_field_name", 4) or 0)),
        "linkage_field_name": max(0, int(evidence_signal_weights.get("linkage_field_name", 4) or 0)),
        "time_field_name": max(0, int(evidence_signal_weights.get("time_field_name", 4) or 0)),
        "alias_group_match": max(0, int(evidence_signal_weights.get("alias_group_match", 4) or 0)),
        "join_kind_match": max(0, int(evidence_signal_weights.get("join_kind_match", 3) or 0)),
        "token_overlap": max(0, int(evidence_signal_weights.get("token_overlap", 1) or 0)),
        "high_signal_token_bonus": max(0, int(evidence_signal_weights.get("high_signal_token_bonus", 1) or 0)),
        "artifact_field_evidence_bonus": max(0, int(evidence_signal_weights.get("artifact_field_evidence_bonus", 1) or 0)),
        "preview_evidence_bonus": max(0, int(evidence_signal_weights.get("preview_evidence_bonus", 1) or 0)),
        "semantic_tag_evidence_bonus": max(0, int(evidence_signal_weights.get("semantic_tag_evidence_bonus", 1) or 0)),
        "observed_entity_evidence_bonus": max(0, int(evidence_signal_weights.get("observed_entity_evidence_bonus", 1) or 0)),
        "path_token_evidence_bonus": max(0, int(evidence_signal_weights.get("path_token_evidence_bonus", 0) or 0)),
        "generic_other_evidence_bonus": max(0, int(evidence_signal_weights.get("generic_other_evidence_bonus", 0) or 0)),
    }
    merged["generic_evidence_penalties"] = {
        "path_token_only": max(0, int(generic_evidence_penalties.get("path_token_only", 2) or 0)),
        "semantic_tag_only": max(0, int(generic_evidence_penalties.get("semantic_tag_only", 1) or 0)),
        "generic_other_only": max(0, int(generic_evidence_penalties.get("generic_other_only", 1) or 0)),
        "no_field_evidence": max(0, int(generic_evidence_penalties.get("no_field_evidence", 1) or 0)),
    }
    merged["requirement_score_thresholds"] = {
        "constraint": max(1, int(requirement_score_thresholds.get("constraint", 4) or 1)),
        "port": max(1, int(requirement_score_thresholds.get("port", 4) or 1)),
        "context": max(1, int(requirement_score_thresholds.get("context", 3) or 1)),
        "join": max(1, int(requirement_score_thresholds.get("join", 4) or 1)),
    }
    merged["requirement_role_weights"] = {
        role: max(0, int(requirement_role_weights.get(role, 100) or 0))
        for role in _REQUIREMENT_ROLES
    }
    normalized_target_type_multipliers = {
        "node_default": max(1, int(target_type_multipliers.get("node_default", 100) or 1)),
        "edge_default": max(1, int(target_type_multipliers.get("edge_default", 100) or 1)),
        "cohort_definition": max(1, int(target_type_multipliers.get("cohort_definition", 90) or 1)),
        "exposure_definition": max(1, int(target_type_multipliers.get("exposure_definition", 100) or 1)),
        "treated_exposure_definition": max(1, int(target_type_multipliers.get("treated_exposure_definition", 100) or 1)),
        "comparator_exposure_definition": max(1, int(target_type_multipliers.get("comparator_exposure_definition", 100) or 1)),
        "predictor_measurement": max(1, int(target_type_multipliers.get("predictor_measurement", 125) or 1)),
        "molecular_predictor_measurement": max(
            1, int(target_type_multipliers.get("molecular_predictor_measurement", 140) or 1)
        ),
        "image_predictor_measurement": max(
            1, int(target_type_multipliers.get("image_predictor_measurement", 140) or 1)
        ),
        "raw_predictor_measurement": max(1, int(target_type_multipliers.get("raw_predictor_measurement", 125) or 1)),
        "pretreatment_predictor_alignment": max(1, int(target_type_multipliers.get("pretreatment_predictor_alignment", 115) or 1)),
        "outcome_measurement": max(1, int(target_type_multipliers.get("outcome_measurement", 125) or 1)),
        "clinical_outcome_measurement": max(
            1, int(target_type_multipliers.get("clinical_outcome_measurement", 140) or 1)
        ),
        "survival_outcome_measurement": max(
            1, int(target_type_multipliers.get("survival_outcome_measurement", 140) or 1)
        ),
        "treated_outcome_measurement": max(1, int(target_type_multipliers.get("treated_outcome_measurement", 125) or 1)),
        "comparator_outcome_measurement": max(1, int(target_type_multipliers.get("comparator_outcome_measurement", 125) or 1)),
        "response_label": max(1, int(target_type_multipliers.get("response_label", 120) or 1)),
        "treated_response_label": max(1, int(target_type_multipliers.get("treated_response_label", 120) or 1)),
        "comparator_response_label": max(1, int(target_type_multipliers.get("comparator_response_label", 120) or 1)),
        "validation_definition": max(1, int(target_type_multipliers.get("validation_definition", 90) or 1)),
        "entity_set": max(1, int(target_type_multipliers.get("entity_set", 90) or 1)),
        "identifier_mapping": max(1, int(target_type_multipliers.get("identifier_mapping", 120) or 1)),
        "measurement_source": max(1, int(target_type_multipliers.get("measurement_source", 125) or 1)),
        "feature_source": max(1, int(target_type_multipliers.get("feature_source", 130) or 1)),
        "label_source": max(1, int(target_type_multipliers.get("label_source", 130) or 1)),
        "modality_source": max(1, int(target_type_multipliers.get("modality_source", 110) or 1)),
        "time_index_source": max(1, int(target_type_multipliers.get("time_index_source", 110) or 1)),
        "provenance_source": max(1, int(target_type_multipliers.get("provenance_source", 80) or 1)),
    }
    for raw_key, raw_value in target_type_multipliers.items():
        normalized_key = _normalize_name(raw_key)
        if normalized_key and normalized_key not in normalized_target_type_multipliers:
            normalized_target_type_multipliers[normalized_key] = max(1, int(raw_value or 1))
    merged["target_type_multipliers"] = normalized_target_type_multipliers
    normalized_target_requirement_role_weights: Dict[str, Dict[str, int]] = {}
    for target_key in merged["target_type_multipliers"]:
        raw_target_weights = dict(target_requirement_role_weights.get(target_key) or {})
        normalized_target_requirement_role_weights[target_key] = {
            role: max(0, int(raw_target_weights.get(role, 100) or 0))
            for role in _REQUIREMENT_ROLES
        }
    merged["target_requirement_role_weights"] = normalized_target_requirement_role_weights

    def _normalize_support_levels(
        key: str,
        default_full: int,
        default_partial: int,
    ) -> Dict[str, int]:
        raw = dict(support_level_thresholds.get(key) or {})
        full_coverage_percent = max(1, min(100, int(raw.get("full_coverage_percent", default_full) or default_full)))
        partial_coverage_percent = max(
            1,
            min(full_coverage_percent, int(raw.get("partial_coverage_percent", default_partial) or default_partial)),
        )
        return {
            "full_coverage_percent": full_coverage_percent,
            "partial_coverage_percent": partial_coverage_percent,
        }

    normalized_support_level_thresholds = {
        "node_default": _normalize_support_levels("node_default", 100, 34),
        "edge_default": _normalize_support_levels("edge_default", 100, 34),
        "cohort_definition": _normalize_support_levels("cohort_definition", 75, 34),
        "predictor_measurement": _normalize_support_levels("predictor_measurement", 100, 50),
        "molecular_predictor_measurement": _normalize_support_levels(
            "molecular_predictor_measurement", 100, 50
        ),
        "image_predictor_measurement": _normalize_support_levels("image_predictor_measurement", 100, 50),
        "raw_predictor_measurement": _normalize_support_levels("raw_predictor_measurement", 100, 50),
        "pretreatment_predictor_alignment": _normalize_support_levels("pretreatment_predictor_alignment", 100, 50),
        "outcome_measurement": _normalize_support_levels("outcome_measurement", 100, 50),
        "clinical_outcome_measurement": _normalize_support_levels("clinical_outcome_measurement", 100, 50),
        "survival_outcome_measurement": _normalize_support_levels("survival_outcome_measurement", 100, 50),
        "treated_outcome_measurement": _normalize_support_levels("treated_outcome_measurement", 100, 50),
        "comparator_outcome_measurement": _normalize_support_levels("comparator_outcome_measurement", 100, 50),
        "response_label": _normalize_support_levels("response_label", 100, 50),
        "treated_response_label": _normalize_support_levels("treated_response_label", 100, 50),
        "comparator_response_label": _normalize_support_levels("comparator_response_label", 100, 50),
        "validation_definition": _normalize_support_levels("validation_definition", 75, 34),
        "entity_set": _normalize_support_levels("entity_set", 75, 34),
        "identifier_mapping": _normalize_support_levels("identifier_mapping", 100, 50),
        "measurement_source": _normalize_support_levels("measurement_source", 100, 50),
        "feature_source": _normalize_support_levels("feature_source", 100, 50),
        "label_source": _normalize_support_levels("label_source", 100, 50),
        "modality_source": _normalize_support_levels("modality_source", 75, 34),
        "time_index_source": _normalize_support_levels("time_index_source", 100, 50),
        "provenance_source": _normalize_support_levels("provenance_source", 75, 34),
    }
    for raw_key in support_level_thresholds:
        normalized_key = _normalize_name(raw_key)
        if normalized_key and normalized_key not in normalized_support_level_thresholds:
            normalized_support_level_thresholds[normalized_key] = _normalize_support_levels(raw_key, 100, 34)
    merged["support_level_thresholds"] = normalized_support_level_thresholds
    merged["evidence_limits"] = {
        "constraint_max_items": max(1, int(evidence_limits.get("constraint_max_items", 6) or 1)),
        "port_max_items": max(1, int(evidence_limits.get("port_max_items", 4) or 1)),
        "context_max_items": max(1, int(evidence_limits.get("context_max_items", 4) or 1)),
        "target_max_items": max(1, int(evidence_limits.get("target_max_items", 8) or 1)),
    }
    merged["support_shape_controls"] = {
        "strong_margin_threshold": max(0, int(support_shape_controls.get("strong_margin_threshold", 2) or 0)),
        "concentrated_requirement_bonus": max(
            0, int(support_shape_controls.get("concentrated_requirement_bonus", 0) or 0)
        ),
        "diffuse_requirement_penalty": max(0, int(support_shape_controls.get("diffuse_requirement_penalty", 0) or 0)),
        "single_artifact_full_target_bonus": max(
            0, int(support_shape_controls.get("single_artifact_full_target_bonus", 0) or 0)
        ),
        "single_artifact_near_full_bonus": max(
            0, int(support_shape_controls.get("single_artifact_near_full_bonus", 0) or 0)
        ),
    }
    merged["join_tokens"] = {
        "time_anchor": sorted(
            {
                _normalize_name(item)
                for item in (join_tokens.get("time_anchor") or ["date", "time", "timestamp", "start"])
                if _normalize_name(item)
            }
        ),
    }
    return merged


def _normalize_artifact_selection_policy(policy: Mapping[str, Any] | None) -> Dict[str, Any]:
    if policy is None:
        merged = build_default_artifact_selection_policy()
    elif isinstance(policy, Mapping):
        merged = _deep_merge_dicts(build_default_artifact_selection_policy(), policy)
    else:
        raise TypeError("selection_policy must be a mapping when provided")
    merged["schema_version"] = "artifact_selection_policy_v1"
    merged["policy_name"] = str(merged.get("policy_name") or "default_artifact_selection_policy")
    merged["policy_version"] = str(merged.get("policy_version") or "artifact_selection_policy_v1")
    merged["selection_strategy"] = "greedy_coverage_v1"
    gain_weights = dict(merged.get("selection_gain_weights") or {})
    merged["selection_gain_weights"] = {
        "new_requirement_weight": max(1, int(gain_weights.get("new_requirement_weight", 100) or 1)),
        "node_requirement_weight": max(1, int(gain_weights.get("node_requirement_weight", 100) or 1)),
        "edge_requirement_weight": max(0, int(gain_weights.get("edge_requirement_weight", 20) or 0)),
        "full_target_bonus": max(0, int(gain_weights.get("full_target_bonus", 0) or 0)),
        "partial_target_bonus": max(0, int(gain_weights.get("partial_target_bonus", 0) or 0)),
        "single_artifact_sufficiency_bonus": max(
            0, int(gain_weights.get("single_artifact_sufficiency_bonus", 0) or 0)
        ),
        "cross_artifact_stitching_penalty": max(
            0, int(gain_weights.get("cross_artifact_stitching_penalty", 0) or 0)
        ),
        "whole_slide_image_directory_bonus": max(
            0, int(gain_weights.get("whole_slide_image_directory_bonus", 50) or 0)
        ),
    }
    tie_break = dict(merged.get("tie_break_preferences") or {})
    merged["tie_break_preferences"] = {
        "prefer_smaller_size_bytes_on_equal_gain": bool(
            tie_break.get("prefer_smaller_size_bytes_on_equal_gain", True)
        ),
        "prefer_lexicographically_smaller_relative_path_on_equal_gain_and_size": bool(
            tie_break.get("prefer_lexicographically_smaller_relative_path_on_equal_gain_and_size", True)
        ),
    }
    return merged


def _validate_payload(*, payload: Mapping[str, Any], schema_path: Path, label: str) -> None:
    schema = _load_schema(schema_path)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(payload), key=lambda item: list(item.path))
    if not errors:
        return
    first_error = errors[0]
    error_path = "$" + "".join(
        f"[{part}]" if isinstance(part, int) else f".{part}" for part in first_error.path
    )
    raise ValueError(f"{label} schema validation failed at {error_path}: {first_error.message}")


def validate_artifact_support_report(payload: Mapping[str, Any]) -> None:
    _validate_payload(
        payload=payload,
        schema_path=_ARTIFACT_SUPPORT_REPORT_SCHEMA_PATH,
        label="artifact_support_report_v1",
    )


def validate_artifact_selection_result(payload: Mapping[str, Any]) -> None:
    _validate_payload(
        payload=payload,
        schema_path=_ARTIFACT_SELECTION_RESULT_SCHEMA_PATH,
        label="artifact_selection_result_v1",
    )


def load_jsonl_records(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(path).expanduser().resolve().open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, Mapping):
                records.append(dict(payload))
    return records


def _normalize_support_evidence_kind(kind: Any) -> str:
    raw = str(kind or "").strip()
    if raw in {
        "artifact_field",
        "semantic_tag",
        "path_token",
        "preview_snippet",
        "observed_entity",
        "image_metadata",
        "generic_other",
    }:
        return raw
    if raw in {"header_row", "json_key", "sheet_name", "table_column", "text_snippet", "xml_tag"}:
        return "preview_snippet"
    if raw in {"bounded_view", "other"}:
        return "generic_other"
    return "generic_other"


def _normalize_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def _expand_alphanumeric_token(token: str) -> List[str]:
    raw_token = str(token or "").strip().lower()
    if not raw_token:
        return []
    expanded: List[str] = []
    seen: Set[str] = set()

    def add(value: str) -> None:
        normalized = str(value or "").strip().lower()
        if not normalized or normalized in seen:
            return
        seen.add(normalized)
        expanded.append(normalized)

    add(raw_token)
    parts = [part for part in re.findall(r"[a-z]+|\d+", raw_token) if part]
    if len(parts) >= 2:
        for part in parts:
            if re.fullmatch(r"\d+", part):
                continue
            add(part)
    return expanded


def _tokenize(value: Any) -> List[str]:
    raw_tokens = re.findall(r"[a-z0-9]+", str(value or "").lower())
    tokens: List[str] = []
    seen: Set[str] = set()
    for raw_token in raw_tokens:
        for token in _expand_alphanumeric_token(raw_token):
            if not token or token in _STOPWORDS or token in seen:
                continue
            seen.add(token)
            tokens.append(token)
    return tokens


def _expanded_match_terms(value: Any) -> Set[str]:
    terms: Set[str] = set()
    normalized = _normalize_name(value)
    if normalized:
        terms.add(normalized)
        for part in normalized.split("_"):
            if part:
                terms.update(_expand_alphanumeric_token(part))
    for token in _tokenize(value):
        if token:
            terms.add(token)
    return terms


def _artifact_relevant_node_ids(arg_payload: Mapping[str, Any]) -> List[str]:
    node_ids: List[str] = []
    for node in arg_payload.get("nodes", []):
        if not isinstance(node, Mapping):
            continue
        if not bool(node.get("required", False)):
            continue
        node_type = str(node.get("node_type") or "")
        if node_type in _SYNTHETIC_NODE_TYPES:
            continue
        node_id = str(node.get("node_id") or "")
        if node_id:
            node_ids.append(node_id)
    return sorted(node_ids)


def _artifact_relevant_edge_ids(arg_payload: Mapping[str, Any], relevant_node_id_set: Set[str]) -> List[str]:
    edge_ids: List[str] = []
    for edge in arg_payload.get("edges", []):
        if not isinstance(edge, Mapping):
            continue
        if not bool(edge.get("required", False)):
            continue
        source_node_id = str(edge.get("source_node_id") or "")
        target_node_id = str(edge.get("target_node_id") or "")
        if source_node_id not in relevant_node_id_set or target_node_id not in relevant_node_id_set:
            continue
        edge_id = str(edge.get("edge_id") or "")
        if edge_id:
            edge_ids.append(edge_id)
    return sorted(edge_ids)


def _build_manifest_surface(manifest_record: Mapping[str, Any]) -> Dict[str, Any]:
    exact_terms: Set[str] = set()
    tokens: Set[str] = set()
    field_names: Dict[str, str] = {}
    key_field_names: Set[str] = set()
    time_field_names: Set[str] = set()
    time_kinds: Set[str] = set()
    linkage_field_names: Set[str] = set()
    linkage_entity_types: Set[str] = set()
    linkage_link_types: Set[str] = set()
    semantic_tags: Set[str] = set()
    observed_entities: Set[str] = set()
    path_terms: Set[str] = set()
    structure_hints: Set[str] = set()
    evidence_terms: Dict[str, List[Dict[str, str]]] = {}

    def add_term(value: Any, *, evidence_kind: str | None = None, evidence_value: str | None = None) -> None:
        raw = str(value or "").strip()
        if not raw:
            return
        normalized = _normalize_name(raw)
        if normalized:
            exact_terms.add(normalized)
            tokens.update(token for token in normalized.split("_") if token and token not in _STOPWORDS)
            if evidence_kind and evidence_value:
                evidence_terms.setdefault(normalized, []).append({"kind": evidence_kind, "value": evidence_value})
        raw_tokens = _tokenize(raw)
        tokens.update(raw_tokens)
        if evidence_kind and evidence_value:
            for token in raw_tokens:
                evidence_terms.setdefault(token, []).append({"kind": evidence_kind, "value": evidence_value})

    add_term(
        manifest_record.get("artifact_kind"),
        evidence_kind="generic_other",
        evidence_value=str(manifest_record.get("artifact_kind") or ""),
    )
    add_term(
        manifest_record.get("media_category"),
        evidence_kind="generic_other",
        evidence_value=str(manifest_record.get("media_category") or ""),
    )
    add_term(manifest_record.get("relative_path"), evidence_kind="path_token", evidence_value=str(manifest_record.get("relative_path") or ""))

    relative_path = str(manifest_record.get("relative_path") or "")
    for part in Path(relative_path).parts:
        normalized_part = _normalize_name(part)
        if normalized_part:
            path_terms.add(normalized_part)
            path_terms.update(token for token in normalized_part.split("_") if token and token not in _STOPWORDS)
            add_term(normalized_part, evidence_kind="path_token", evidence_value=part)

    for tag in manifest_record.get("semantic_tags", []):
        tag_norm = _normalize_name(tag)
        if tag_norm:
            semantic_tags.add(tag_norm)
            add_term(tag_norm, evidence_kind="semantic_tag", evidence_value=str(tag))

    for lexical_entity in manifest_record.get("lexical_entities", []):
        add_term(
            lexical_entity,
            evidence_kind="preview_snippet",
            evidence_value=str(lexical_entity),
        )

    for structure_hint in manifest_record.get("structure_hints", []):
        structure_hint_norm = _normalize_name(structure_hint)
        if structure_hint_norm:
            structure_hints.add(structure_hint_norm)
        add_term(
            structure_hint,
            evidence_kind="generic_other",
            evidence_value=str(structure_hint),
        )

    for entity in manifest_record.get("observed_entities", []):
        entity_norm = _normalize_name(entity)
        if entity_norm:
            observed_entities.add(entity_norm)
            add_term(entity_norm, evidence_kind="observed_entity", evidence_value=str(entity))

    for item in manifest_record.get("modality_profile", []):
        if not isinstance(item, Mapping):
            continue
        for key in ("modality", "artifact_role", "artifact_kind"):
            add_term(item.get(key), evidence_kind="generic_other", evidence_value=str(item.get(key) or ""))
        for identifier_type in list(item.get("identifier_types") or []):
            add_term(identifier_type, evidence_kind="generic_other", evidence_value=str(identifier_type))
        for identifier_value in list(item.get("identifier_values_sample") or []):
            add_term(identifier_value, evidence_kind="image_metadata", evidence_value=str(identifier_value))

    for item in manifest_record.get("slide_identifier_candidates", []):
        if not isinstance(item, Mapping):
            continue
        add_term(item.get("identifier_type"), evidence_kind="image_metadata", evidence_value=str(item.get("identifier_type") or ""))
        add_term(item.get("value"), evidence_kind="image_metadata", evidence_value=str(item.get("value") or ""))

    for item in manifest_record.get("nearby_metadata_candidates", []):
        if not isinstance(item, Mapping):
            continue
        add_term(item.get("linkage_role"), evidence_kind="generic_other", evidence_value=str(item.get("linkage_role") or ""))
        add_term(item.get("artifact_kind"), evidence_kind="generic_other", evidence_value=str(item.get("artifact_kind") or ""))
        add_term(item.get("candidate_source"), evidence_kind="generic_other", evidence_value=str(item.get("candidate_source") or ""))

    wsi_patient_linkage = manifest_record.get("wsi_patient_linkage")
    if isinstance(wsi_patient_linkage, Mapping):
        linkage_entity_types.update({"patient", "slide"})
        linkage_link_types.update({"patient_id", "slide_id"})
        linkage_field_names.update({"patient_id", "slide_id"})
        add_term("wsi_patient_linkage", evidence_kind="generic_other", evidence_value="derived_wsi_patient_linkage")
        add_term("mapped_wsi_patient", evidence_kind="generic_other", evidence_value="derived_wsi_patient_linkage")
        add_term("patient_id", evidence_kind="generic_other", evidence_value="derived_wsi_patient_linkage")
        add_term("slide_id", evidence_kind="generic_other", evidence_value="derived_wsi_patient_linkage")
        for metadata_path in list(wsi_patient_linkage.get("metadata_relative_path_sample") or []):
            add_term(metadata_path, evidence_kind="generic_other", evidence_value=str(metadata_path))

    directory_profile = manifest_record.get("directory_profile")
    if isinstance(directory_profile, Mapping):
        add_term(
            directory_profile.get("profile_kind"),
            evidence_kind="generic_other",
            evidence_value=str(directory_profile.get("profile_kind") or ""),
        )
        add_term(
            directory_profile.get("child_artifact_kind"),
            evidence_kind="generic_other",
            evidence_value=str(directory_profile.get("child_artifact_kind") or ""),
        )

    for evidence_item in manifest_record.get("evidence", []):
        if not isinstance(evidence_item, Mapping):
            continue
        evidence_kind = str(evidence_item.get("kind") or "other")
        evidence_value = str(evidence_item.get("value") or "").strip()
        if evidence_value:
            add_term(evidence_value, evidence_kind=evidence_kind, evidence_value=evidence_value)

    for field in manifest_record.get("field_inventory", []):
        if not isinstance(field, Mapping):
            continue
        normalized_name = _normalize_name(field.get("normalized_name") or field.get("field_name") or "")
        field_name = str(field.get("field_name") or normalized_name)
        if not normalized_name:
            continue
        field_names[normalized_name] = field_name
        add_term(normalized_name, evidence_kind="artifact_field", evidence_value=field_name)

    for item in manifest_record.get("key_candidates", []):
        if not isinstance(item, Mapping):
            continue
        normalized_name = _normalize_name(item.get("field_name"))
        if normalized_name:
            key_field_names.add(normalized_name)
            add_term(normalized_name, evidence_kind="artifact_field", evidence_value=str(item.get("field_name") or ""))

    for item in manifest_record.get("time_fields", []):
        if not isinstance(item, Mapping):
            continue
        normalized_name = _normalize_name(item.get("field_name"))
        if normalized_name:
            time_field_names.add(normalized_name)
            add_term(normalized_name, evidence_kind="artifact_field", evidence_value=str(item.get("field_name") or ""))
        time_kind = _normalize_name(item.get("time_kind"))
        if time_kind:
            time_kinds.add(time_kind)
            add_term(time_kind, evidence_kind="generic_other", evidence_value=str(item.get("time_kind") or ""))

    for item in manifest_record.get("linkage_candidates", []):
        if not isinstance(item, Mapping):
            continue
        normalized_name = _normalize_name(item.get("field_name"))
        if normalized_name:
            linkage_field_names.add(normalized_name)
            add_term(normalized_name, evidence_kind="artifact_field", evidence_value=str(item.get("field_name") or ""))
        entity_type = _normalize_name(item.get("entity_type"))
        if entity_type:
            linkage_entity_types.add(entity_type)
            add_term(entity_type, evidence_kind="generic_other", evidence_value=str(item.get("entity_type") or ""))
        link_type = _normalize_name(item.get("link_type"))
        if link_type:
            linkage_link_types.add(link_type)
            add_term(link_type, evidence_kind="generic_other", evidence_value=str(item.get("link_type") or ""))

    for item in manifest_record.get("evidence", []):
        if not isinstance(item, Mapping):
            continue
        add_term(
            item.get("value"),
            evidence_kind="preview_snippet" if str(item.get("kind") or "") != "path_token" else "path_token",
            evidence_value=str(item.get("value") or ""),
        )

    return {
        "artifact_kind": _normalize_name(manifest_record.get("artifact_kind")),
        "media_category": _normalize_name(manifest_record.get("media_category")),
        "has_wsi_patient_linkage": isinstance(manifest_record.get("wsi_patient_linkage"), Mapping),
        "exact_terms": exact_terms,
        "tokens": tokens,
        "field_names": field_names,
        "key_field_names": key_field_names,
        "time_field_names": time_field_names,
        "time_kinds": time_kinds,
        "linkage_field_names": linkage_field_names,
        "linkage_entity_types": linkage_entity_types,
        "linkage_link_types": linkage_link_types,
        "semantic_tags": semantic_tags,
        "observed_entities": observed_entities,
        "path_terms": path_terms,
        "structure_hints": structure_hints,
        "evidence_terms": evidence_terms,
    }


def _constraint_anchor_groups(field_name: str, raw_value: Any) -> List[Set[str]]:
    value_text = str(raw_value or "").strip()
    normalized_value = _normalize_name(value_text)
    value_tokens = set(_tokenize(value_text))
    if normalized_value:
        value_tokens.update(token for token in normalized_value.split("_") if token)
    groups: List[Set[str]] = []

    if field_name == "population":
        discriminative_tokens = sorted(value_tokens - _GENERIC_POPULATION_TOKENS)
        if discriminative_tokens:
            return [{token} for token in discriminative_tokens]
    if field_name == "cohort":
        if "metastatic" in value_tokens:
            groups.append(set(_METASTATIC_ALIAS_TOKENS))
        if "bladder" in value_tokens or "urothelial" in value_tokens:
            groups.append(set(_BLADDER_ALIAS_TOKENS))
    elif field_name == "exposure":
        if {"immune", "checkpoint", "inhibitor"} <= value_tokens or "ici" in value_tokens:
            groups.append(set(_ICI_ALIAS_TOKENS))
    elif field_name == "predictor_measurement":
        if {"assay", "measurement", "expression", "tumor"} & value_tokens:
            groups.append(set(_ASSAY_ALIAS_TOKENS))
    elif field_name == "outcome":
        if "survival" in value_tokens or normalized_value in _SURVIVAL_ALIAS_TOKENS:
            groups.append(set(_SURVIVAL_ALIAS_TOKENS))
        elif "response" in value_tokens:
            groups.append(set(_RESPONSE_ALIAS_TOKENS))
    elif field_name == "outcome_measurement":
        if {"death", "follow", "followup", "survival"} & value_tokens or "last" in value_tokens:
            groups.append(set(_SURVIVAL_ALIAS_TOKENS))
        elif "response" in value_tokens:
            groups.append(set(_RESPONSE_ALIAS_TOKENS))

    if groups:
        return groups

    high_signal_tokens = {token for token in value_tokens if token in _HIGH_SIGNAL_TOKENS}
    if high_signal_tokens:
        return [high_signal_tokens]
    return []


def _token_overlap(requirement_tokens: Iterable[str], manifest_surface: Mapping[str, Any]) -> Tuple[List[str], List[Dict[str, str]]]:
    overlap = sorted(set(requirement_tokens) & set(manifest_surface.get("tokens", set())))
    evidence: List[Dict[str, str]] = []
    evidence_terms = manifest_surface.get("evidence_terms", {})
    if isinstance(evidence_terms, Mapping):
        for token in overlap:
            for item in evidence_terms.get(token, []):
                if isinstance(item, Mapping):
                    evidence.append(
                        {
                            "kind": _normalize_support_evidence_kind(item.get("kind")),
                            "value": str(item.get("value") or token),
                        }
                    )
    return overlap, evidence


def _target_policy_key(target_kind: str, target_type: str) -> str:
    normalized_target_type = _normalize_name(target_type)
    if normalized_target_type:
        return normalized_target_type
    return f"{str(target_kind or '').strip().lower()}_default"


def _requirement_role(requirement: Mapping[str, Any]) -> str:
    requirement_kind = str(requirement.get("kind") or "").strip().lower()
    requirement_id = str(requirement.get("requirement_id") or "")
    if requirement_kind == "port":
        if requirement_id.startswith("input:"):
            return "input"
        if requirement_id.startswith("output:"):
            return "output"
        return "input"
    if requirement_kind == "constraint":
        return "constraint"
    if requirement_kind == "join":
        return "join"
    return "context"


def _effective_requirement_threshold(
    *,
    requirement_kind: str,
    target_kind: str,
    target_type: str,
    support_policy: Mapping[str, Any],
) -> int:
    base_thresholds = dict(support_policy.get("requirement_score_thresholds") or {})
    base_value = max(1, int(base_thresholds.get(requirement_kind, 4) or 1))
    multipliers = dict(support_policy.get("target_type_multipliers") or {})
    target_key = _target_policy_key(target_kind, target_type)
    default_key = "node_default" if str(target_kind) == "node" else "edge_default"
    multiplier = max(1, int(multipliers.get(target_key, multipliers.get(default_key, 100)) or 1))
    return max(1, int(round((base_value * multiplier) / 100.0)))


def _effective_requirement_role_multiplier(
    *,
    requirement_role: str,
    target_kind: str,
    target_type: str,
    support_policy: Mapping[str, Any],
) -> int:
    role_key = str(requirement_role or "context").strip().lower()
    global_weights = dict(support_policy.get("requirement_role_weights") or {})
    target_role_weights = dict(support_policy.get("target_requirement_role_weights") or {})
    target_key = _target_policy_key(target_kind, target_type)
    default_key = "node_default" if str(target_kind) == "node" else "edge_default"
    target_weights = dict(target_role_weights.get(target_key) or target_role_weights.get(default_key) or {})
    global_multiplier = max(0, int(global_weights.get(role_key, 100) or 0))
    target_multiplier = max(0, int(target_weights.get(role_key, 100) or 0))
    return max(0, int(round((global_multiplier * target_multiplier) / 100.0)))


def _support_level_threshold_for_target(
    *,
    target_kind: str,
    target_type: str,
    support_policy: Mapping[str, Any],
) -> Dict[str, int]:
    threshold_map = dict(support_policy.get("support_level_thresholds") or {})
    target_key = _target_policy_key(target_kind, target_type)
    default_key = "node_default" if str(target_kind) == "node" else "edge_default"
    raw = dict(threshold_map.get(target_key) or threshold_map.get(default_key) or {})
    full_coverage_percent = max(1, min(100, int(raw.get("full_coverage_percent", 100) or 100)))
    partial_coverage_percent = max(
        1,
        min(full_coverage_percent, int(raw.get("partial_coverage_percent", 34) or 34)),
    )
    return {
        "full_coverage_percent": full_coverage_percent,
        "partial_coverage_percent": partial_coverage_percent,
    }


def _score_requirement_evidence(
    *,
    evidence: Sequence[Mapping[str, Any]],
    overlap_tokens: Iterable[str],
    requirement_exact_terms: Iterable[str],
    target_kind: str,
    target_type: str,
    support_policy: Mapping[str, Any],
    manifest_surface: Mapping[str, Any],
    requirement_role: str,
    alias_group_matched: bool = False,
    join_kind_matched: bool = False,
) -> int:
    weights = dict(support_policy.get("evidence_signal_weights") or {})
    penalties = dict(support_policy.get("generic_evidence_penalties") or {})
    deduped_evidence = _dedupe_evidence(evidence)
    overlap_set = {str(token) for token in overlap_tokens if str(token)}
    requirement_exact_term_set = {
        _normalize_name(item) for item in requirement_exact_terms if _normalize_name(item)
    }
    evidence_kinds = {
        _normalize_support_evidence_kind(item.get("kind"))
        for item in deduped_evidence
        if _normalize_support_evidence_kind(item.get("kind"))
    }
    evidence_value_terms: Set[str] = set()
    for item in deduped_evidence:
        evidence_value_terms.update(_expanded_match_terms(item.get("value")))

    score = 0
    score += len(overlap_set) * int(weights.get("token_overlap", 0) or 0)
    score += sum(1 for token in overlap_set if token in _HIGH_SIGNAL_TOKENS) * int(
        weights.get("high_signal_token_bonus", 0) or 0
    )
    if alias_group_matched:
        score += int(weights.get("alias_group_match", 0) or 0)
    if join_kind_matched:
        score += int(weights.get("join_kind_match", 0) or 0)
    if requirement_exact_term_set & evidence_value_terms:
        score += int(weights.get("exact_field_name", 0) or 0)
    if evidence_value_terms & set(manifest_surface.get("key_field_names", set())):
        score += int(weights.get("key_field_name", 0) or 0)
    if evidence_value_terms & set(manifest_surface.get("linkage_field_names", set())):
        score += int(weights.get("linkage_field_name", 0) or 0)
    if evidence_value_terms & (
        set(manifest_surface.get("time_field_names", set())) | set(manifest_surface.get("time_kinds", set()))
    ):
        score += int(weights.get("time_field_name", 0) or 0)
    if "artifact_field" in evidence_kinds:
        score += int(weights.get("artifact_field_evidence_bonus", 0) or 0)
    if "preview_snippet" in evidence_kinds:
        score += int(weights.get("preview_evidence_bonus", 0) or 0)
    if "semantic_tag" in evidence_kinds:
        score += int(weights.get("semantic_tag_evidence_bonus", 0) or 0)
    if "observed_entity" in evidence_kinds:
        score += int(weights.get("observed_entity_evidence_bonus", 0) or 0)
    if "path_token" in evidence_kinds:
        score += int(weights.get("path_token_evidence_bonus", 0) or 0)
    if "generic_other" in evidence_kinds:
        score += int(weights.get("generic_other_evidence_bonus", 0) or 0)

    if "artifact_field" not in evidence_kinds:
        score -= int(penalties.get("no_field_evidence", 0) or 0)
    if evidence_kinds == {"path_token"}:
        score -= int(penalties.get("path_token_only", 0) or 0)
    if evidence_kinds == {"semantic_tag"}:
        score -= int(penalties.get("semantic_tag_only", 0) or 0)
    if evidence_kinds == {"generic_other"}:
        score -= int(penalties.get("generic_other_only", 0) or 0)
    role_multiplier = _effective_requirement_role_multiplier(
        requirement_role=requirement_role,
        target_kind=target_kind,
        target_type=target_type,
        support_policy=support_policy,
    )
    return max(0, int(round((score * role_multiplier) / 100.0)))


def _evaluate_requirement_support(
    *,
    requirement_kind: str,
    target_kind: str,
    target_type: str,
    evidence: Sequence[Mapping[str, Any]],
    overlap_tokens: Iterable[str],
    requirement_exact_terms: Iterable[str],
    support_policy: Mapping[str, Any],
    manifest_surface: Mapping[str, Any],
    requirement_role: str,
    max_items: int,
    alias_group_matched: bool = False,
    join_kind_matched: bool = False,
) -> Dict[str, Any]:
    deduped_evidence = _dedupe_evidence(evidence)[:max_items]
    score = _score_requirement_evidence(
        evidence=deduped_evidence,
        overlap_tokens=overlap_tokens,
        requirement_exact_terms=requirement_exact_terms,
        target_kind=target_kind,
        target_type=target_type,
        support_policy=support_policy,
        manifest_surface=manifest_surface,
        requirement_role=requirement_role,
        alias_group_matched=alias_group_matched,
        join_kind_matched=join_kind_matched,
    )
    threshold = _effective_requirement_threshold(
        requirement_kind=requirement_kind,
        target_kind=target_kind,
        target_type=target_type,
        support_policy=support_policy,
    )
    covered = score >= threshold
    return {
        "covered": bool(covered),
        "evidence": deduped_evidence if covered else [],
        "score": int(score),
        "threshold": int(threshold),
        "score_margin": int(score - threshold),
        "requirement_role": str(requirement_role or "context"),
    }


def _support_level_from_coverage(
    *,
    target_kind: str,
    target_type: str,
    covered_count: int,
    total_count: int,
    support_policy: Mapping[str, Any],
) -> str:
    if total_count <= 0 or covered_count <= 0:
        return "none"
    coverage_percent = int((100 * int(covered_count)) / int(total_count))
    thresholds = _support_level_threshold_for_target(
        target_kind=target_kind,
        target_type=target_type,
        support_policy=support_policy,
    )
    if coverage_percent >= int(thresholds.get("full_coverage_percent", 100) or 100):
        return "full"
    if coverage_percent >= int(thresholds.get("partial_coverage_percent", 34) or 34):
        return "partial"
    return "none"


def _manifest_surface_terms(manifest_surface: Mapping[str, Any]) -> Set[str]:
    field_names = manifest_surface.get("field_names", {})
    field_name_terms = set(field_names.keys()) if isinstance(field_names, Mapping) else set()
    return (
        set(manifest_surface.get("tokens", set()))
        | set(manifest_surface.get("exact_terms", set()))
        | set(manifest_surface.get("semantic_tags", set()))
        | set(manifest_surface.get("observed_entities", set()))
        | field_name_terms
    )


def _manifest_supports_measurement_modality(modality: Any, manifest_surface: Mapping[str, Any]) -> bool:
    modality_name = _normalize_name(modality)
    if not modality_name:
        return False

    terms = _manifest_surface_terms(manifest_surface)
    field_names = manifest_surface.get("field_names", {})
    field_name_terms = set(field_names.keys()) if isinstance(field_names, Mapping) else set()
    path_terms = set(manifest_surface.get("path_terms", set()))
    semantic_tags = set(manifest_surface.get("semantic_tags", set()))
    structure_hints = set(manifest_surface.get("structure_hints", set()))
    time_terms = set(manifest_surface.get("time_field_names", set())) | set(manifest_surface.get("time_kinds", set()))
    artifact_kind = _normalize_name(manifest_surface.get("artifact_kind"))
    media_category = _normalize_name(manifest_surface.get("media_category"))
    has_wsi_patient_linkage = bool(manifest_surface.get("has_wsi_patient_linkage", False))

    if modality_name == "whole_slide_image":
        return (
            artifact_kind in {"whole_slide_image", "whole_slide_image_directory"}
            or media_category == "whole_slide_image"
            or "whole_slide_image" in terms
            or "whole_slide_image_directory" in terms
            or "image_asset" in terms
        )

    if modality_name == "molecular_expression":
        positive_terms = {
            "expression",
            "rna",
            "mrna",
            "transcript",
            "transcriptomic",
            "rsem",
            "tpm",
            "fpkm",
            "counts",
            "count",
        }
        non_expression_terms = {
            "cna",
            "copy_number",
            "mutation",
            "methylation",
            "maf",
        }
        modality_terms = path_terms | field_name_terms | semantic_tags | structure_hints | {artifact_kind, media_category}
        return bool(positive_terms & modality_terms) and not bool(non_expression_terms & modality_terms)

    if modality_name == "clinical":
        clinical_terms = {
            "clinical",
            "outcome",
            "status",
            "stage",
            "node",
            "nodal",
            "lymph",
            "positivity",
            "positive",
        }
        modality_terms = path_terms | field_name_terms | semantic_tags | {artifact_kind, media_category}
        return bool(clinical_terms & modality_terms)

    if modality_name == "survival":
        survival_terms = _SURVIVAL_ALIAS_TOKENS | {
            "time",
            "event",
            "vital_status",
            "death",
            "deceased",
            "followup",
            "follow",
            "os",
        }
        modality_terms = path_terms | field_name_terms | semantic_tags | time_terms | {artifact_kind, media_category}
        return bool(survival_terms & modality_terms)

    if modality_name in terms:
        return True
    return bool(set(_tokenize(modality_name)) & terms) or has_wsi_patient_linkage and modality_name == "slide_patient_linkage"


def _measurement_modality_evidence(modality: Any, manifest_surface: Mapping[str, Any]) -> List[Dict[str, str]]:
    modality_name = _normalize_name(modality)
    artifact_kind = _normalize_name(manifest_surface.get("artifact_kind"))
    if modality_name == "whole_slide_image":
        value = artifact_kind if artifact_kind in {"whole_slide_image", "whole_slide_image_directory"} else modality_name
        return [{"kind": "image_metadata", "value": value}]
    if modality_name == "molecular_expression":
        return [{"kind": "generic_other", "value": "molecular_expression"}]
    if modality_name == "clinical":
        return [{"kind": "generic_other", "value": "clinical_endpoint"}]
    if modality_name == "survival":
        return [{"kind": "generic_other", "value": "survival_endpoint"}]
    return [{"kind": "generic_other", "value": modality_name}]


def _required_measurement_modality(requirements: Sequence[Mapping[str, Any]]) -> str:
    for requirement in requirements:
        if str(requirement.get("kind") or "") != "constraint":
            continue
        if _normalize_name(requirement.get("field")) != "measurement_modality":
            continue
        modality_name = _normalize_name(requirement.get("value"))
        if modality_name:
            return modality_name
    return ""


def _empty_target_support(
    *,
    target_kind: str,
    target_id: str,
    requirement_ids: Sequence[str],
    notes: str = "",
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "target_kind": target_kind,
        "target_id": target_id,
        "coverage_status": "none",
        "covered_requirements": [],
        "missing_requirements": list(requirement_ids),
        "evidence": [],
        "requirement_details": [],
        "support_score": 0,
        "selection_bonus_score": 0,
        "strong_requirement_count": 0,
        "weak_requirement_count": 0,
    }
    if notes:
        result["notes"] = notes
    return result


def _special_requirement_aliases(requirement_name: str, manifest_surface: Mapping[str, Any]) -> List[Dict[str, str]]:
    evidence: List[Dict[str, str]] = []
    tokens = set(manifest_surface.get("tokens", set()))
    link_types = set(manifest_surface.get("linkage_link_types", set()))
    semantic_tags = set(manifest_surface.get("semantic_tags", set()))
    observed_entities = set(manifest_surface.get("observed_entities", set()))
    artifact_fields = set(manifest_surface.get("field_names", {}).keys())
    exact_terms = set(manifest_surface.get("exact_terms", set()))
    structure_hints = set(manifest_surface.get("structure_hints", set()))

    def add(kind: str, value: str) -> None:
        evidence.append({"kind": kind, "value": value})

    if requirement_name == "cohort_id":
        if "patient_id" in link_types:
            add("other", "patient_id")
        if "sample_identifier_like_columns" in structure_hints:
            add("artifact_field", "sample_identifier_like_columns")
        if "cohort" in tokens:
            add("path_token", "cohort")
    elif requirement_name.endswith("episode_id"):
        if "episode_id" in link_types:
            add("other", "episode_id")
        for token in ("episode", "treatment", "therapy", "regimen", "exposure"):
            if token in tokens:
                add("path_token", token)
    elif requirement_name in {"predictor_measurement_record", "predictor_value"}:
        for token in ("predictor", "assay", "measurement", "tumor", "biomarker"):
            if token in tokens:
                add("path_token", token)
        if "focus_measurement" in observed_entities:
            add("other", "focus_measurement")
    elif requirement_name in {"treated_outcome_observation", "comparator_outcome_observation"}:
        for token in ("outcome", "response", "assessment", "clinical"):
            if token in tokens or token in semantic_tags:
                add("path_token" if token in tokens else "semantic_tag", token)
    elif requirement_name in {"treated_response_value", "comparator_response_value"}:
        for token in ("response", "clinical", "outcome"):
            if token in tokens:
                add("path_token", token)
    elif requirement_name == "validation_plan":
        for token in ("validation", "held", "partition"):
            if token in tokens or token in artifact_fields:
                add("path_token", token)
    elif requirement_name == "slide_id":
        if "slide_id" in link_types:
            add("image_metadata", "slide_id")
        if "slide" in tokens:
            add("path_token", "slide")
    elif requirement_name in {"patient_id", "sample_id", "specimen_id"}:
        if requirement_name in link_types:
            add("artifact_field", requirement_name)
        if requirement_name in {"patient_id", "sample_id"} and "sample_identifier_like_columns" in structure_hints:
            add("artifact_field", "sample_identifier_like_columns")
        entity_token = requirement_name.removesuffix("_id")
        if entity_token in tokens:
            add("path_token", entity_token)
    elif requirement_name in {"whole_slide_image", "slide_image"}:
        for token in ("whole_slide_image", "whole_slide_image_directory", "wsi", "slide_directory"):
            if token in exact_terms or token in tokens or token in semantic_tags:
                add("image_metadata", token)
        if "image_asset" in observed_entities:
            add("observed_entity", "image_asset")
    elif requirement_name == "molecular_expression_value":
        for token in ("expression", "rna", "mrna", "transcript", "transcriptomic", "rsem", "tpm", "fpkm", "counts"):
            if token in tokens or token in artifact_fields:
                add("path_token" if token in tokens else "artifact_field", token)
    elif requirement_name == "image_derived_feature":
        if _manifest_supports_measurement_modality("whole_slide_image", manifest_surface):
            add("image_metadata", "derivable_from_whole_slide_image")
        for token in ("feature", "features", "annotation", "segmentation", "spatial", "tile", "patch", "focus_measurement"):
            if token in tokens or token in semantic_tags or token in observed_entities:
                add("path_token" if token in tokens else "generic_other", token)
    elif requirement_name == "clinical_outcome_value":
        for token in ("clinical", "outcome", "status", "stage", "node", "nodal", "lymph"):
            if token in tokens or token in semantic_tags or token in artifact_fields:
                add("path_token" if token in tokens else "artifact_field", token)
    elif requirement_name == "lymph_node_status":
        for token in (
            "lymph",
            "node",
            "nodes",
            "nodal",
            "ln",
            "lymph_node",
            "lymph_nodes",
            "n_stage",
            "pathologic_n",
            "pathological_n",
        ):
            token_norm = _normalize_name(token)
            if token_norm in tokens or token_norm in semantic_tags or token_norm in artifact_fields:
                add("path_token" if token_norm in tokens else "artifact_field", token_norm)
    elif requirement_name in {"survival_time", "survival_event"}:
        for token in _SURVIVAL_ALIAS_TOKENS | {"time", "event", "vital_status", "death"}:
            token_norm = _normalize_name(token)
            if token_norm in tokens or token_norm in artifact_fields:
                add("path_token" if token_norm in tokens else "artifact_field", token_norm)
    return evidence


def _match_constraint_requirement(
    requirement: Mapping[str, Any],
    manifest_surface: Mapping[str, Any],
    support_policy: Mapping[str, Any],
    *,
    target_kind: str,
    target_type: str,
) -> Tuple[bool, List[Dict[str, str]], Dict[str, Any]]:
    field_name = _normalize_name(requirement.get("field"))
    raw_value = requirement.get("value")
    if not field_name or raw_value in (None, ""):
        return False, [], {
            "covered": False,
            "evidence": [],
            "score": 0,
            "threshold": _effective_requirement_threshold(
                requirement_kind="constraint",
                target_kind=target_kind,
                target_type=target_type,
                support_policy=support_policy,
            ),
            "score_margin": 0,
            "requirement_role": "constraint",
        }

    anchor_groups = _constraint_anchor_groups(field_name, raw_value)
    evidence_limits = dict(support_policy.get("evidence_limits") or {})
    max_items = int(evidence_limits.get("constraint_max_items", 6) or 6)
    requirement_exact_terms = {_normalize_name(raw_value)}
    fallback_tokens = set(_tokenize(raw_value))

    def empty_evaluation() -> Dict[str, Any]:
        return {
            "covered": False,
            "evidence": [],
            "score": 0,
            "threshold": _effective_requirement_threshold(
                requirement_kind="constraint",
                target_kind=target_kind,
                target_type=target_type,
                support_policy=support_policy,
            ),
            "score_margin": 0,
            "requirement_role": "constraint",
        }

    if field_name == "measurement_modality":
        modality_name = _normalize_name(raw_value)
        if not modality_name or not _manifest_supports_measurement_modality(modality_name, manifest_surface):
            return False, [], empty_evaluation()
        modality_tokens = set(_tokenize(modality_name))
        evaluation = _evaluate_requirement_support(
            requirement_kind="constraint",
            target_kind=target_kind,
            target_type=target_type,
            evidence=_measurement_modality_evidence(modality_name, manifest_surface),
            overlap_tokens={"measurement_modality", modality_name, *modality_tokens},
            requirement_exact_terms={
                "measurement_modality",
                modality_name,
                f"measurement_modality_{modality_name}",
            },
            support_policy=support_policy,
            manifest_surface=manifest_surface,
            requirement_role="constraint",
            max_items=max_items,
            alias_group_matched=True,
        )
        return bool(evaluation["covered"]), list(evaluation["evidence"]), evaluation

    if not anchor_groups:
        overlap, evidence = _token_overlap(fallback_tokens, manifest_surface)
        if not overlap:
            return False, [], empty_evaluation()
        if not evidence:
            evidence = [{"kind": "generic_other", "value": overlap[0]}]
        evaluation = _evaluate_requirement_support(
            requirement_kind="constraint",
            target_kind=target_kind,
            target_type=target_type,
            evidence=evidence,
            overlap_tokens=overlap,
            requirement_exact_terms=requirement_exact_terms | fallback_tokens,
            support_policy=support_policy,
            manifest_surface=manifest_surface,
            requirement_role="constraint",
            max_items=max_items,
        )
        return bool(evaluation["covered"]), list(evaluation["evidence"]), evaluation

    manifest_tokens = set(manifest_surface.get("tokens", set()))
    evidence_terms = manifest_surface.get("evidence_terms", {})
    evidence: List[Dict[str, str]] = []
    overlap_tokens: Set[str] = set()
    alias_groups_fully_matched = True
    for group in anchor_groups:
        overlap = sorted(group & manifest_tokens)
        if not overlap:
            alias_groups_fully_matched = False
            continue
        overlap_tokens.update(overlap)
        token = overlap[0]
        before_count = len(evidence)
        if isinstance(evidence_terms, Mapping):
            for item in evidence_terms.get(token, []):
                if isinstance(item, Mapping):
                    evidence.append(
                        {
                            "kind": _normalize_support_evidence_kind(item.get("kind")),
                            "value": str(item.get("value") or token),
                        }
                    )
        if len(evidence) == before_count:
            evidence.append({"kind": "generic_other", "value": token})
    if alias_groups_fully_matched and overlap_tokens:
        evaluation = _evaluate_requirement_support(
            requirement_kind="constraint",
            target_kind=target_kind,
            target_type=target_type,
            evidence=evidence,
            overlap_tokens=overlap_tokens,
            requirement_exact_terms=requirement_exact_terms | set().union(*anchor_groups),
            support_policy=support_policy,
            manifest_surface=manifest_surface,
            requirement_role="constraint",
            max_items=max_items,
            alias_group_matched=True,
        )
        if evaluation["covered"]:
            return bool(evaluation["covered"]), list(evaluation["evidence"]), evaluation

    overlap, evidence = _token_overlap(fallback_tokens, manifest_surface)
    if not overlap:
        return False, [], empty_evaluation()
    if not evidence:
        evidence = [{"kind": "generic_other", "value": overlap[0]}]
    evaluation = _evaluate_requirement_support(
        requirement_kind="constraint",
        target_kind=target_kind,
        target_type=target_type,
        evidence=evidence,
        overlap_tokens=overlap,
        requirement_exact_terms=requirement_exact_terms | fallback_tokens,
        support_policy=support_policy,
        manifest_surface=manifest_surface,
        requirement_role="constraint",
        max_items=max_items,
    )
    return bool(evaluation["covered"]), list(evaluation["evidence"]), evaluation


def _match_port_requirement(
    requirement: Mapping[str, Any],
    manifest_surface: Mapping[str, Any],
    support_policy: Mapping[str, Any],
    *,
    target_kind: str,
    target_type: str,
) -> Tuple[bool, List[Dict[str, str]], Dict[str, Any]]:
    requirement_name = _normalize_name(requirement.get("name"))
    if not requirement_name:
        return False, [], {
            "covered": False,
            "evidence": [],
            "score": 0,
            "threshold": _effective_requirement_threshold(
                requirement_kind="port",
                target_kind=target_kind,
                target_type=target_type,
                support_policy=support_policy,
            ),
            "score_margin": 0,
            "requirement_role": _requirement_role(requirement),
        }
    evidence_limits = dict(support_policy.get("evidence_limits") or {})
    max_items = int(evidence_limits.get("port_max_items", 4) or 4)
    requirement_tokens = set(_tokenize(requirement_name))
    requirement_tokens.update(_tokenize(requirement.get("description")))
    requirement_tokens.update(_tokenize(requirement.get("entity")))
    requirement_tokens.update(_tokenize(requirement.get("data_type")))
    requirement_exact_terms = {requirement_name}

    field_names = manifest_surface.get("field_names", {})
    if requirement_name in field_names:
        evaluation = _evaluate_requirement_support(
            requirement_kind="port",
            target_kind=target_kind,
            target_type=target_type,
            evidence=[{"kind": "artifact_field", "value": str(field_names[requirement_name])}],
            overlap_tokens={requirement_name},
            requirement_exact_terms=requirement_exact_terms,
            support_policy=support_policy,
            manifest_surface=manifest_surface,
            requirement_role=_requirement_role(requirement),
            max_items=max_items,
        )
        return bool(evaluation["covered"]), list(evaluation["evidence"]), evaluation

    if requirement_name in set(manifest_surface.get("linkage_field_names", set())):
        evaluation = _evaluate_requirement_support(
            requirement_kind="port",
            target_kind=target_kind,
            target_type=target_type,
            evidence=[{"kind": "artifact_field", "value": requirement_name}],
            overlap_tokens={requirement_name},
            requirement_exact_terms=requirement_exact_terms,
            support_policy=support_policy,
            manifest_surface=manifest_surface,
            requirement_role=_requirement_role(requirement),
            max_items=max_items,
        )
        return bool(evaluation["covered"]), list(evaluation["evidence"]), evaluation
    if requirement_name in set(manifest_surface.get("time_field_names", set())):
        evaluation = _evaluate_requirement_support(
            requirement_kind="port",
            target_kind=target_kind,
            target_type=target_type,
            evidence=[{"kind": "artifact_field", "value": requirement_name}],
            overlap_tokens={requirement_name},
            requirement_exact_terms=requirement_exact_terms,
            support_policy=support_policy,
            manifest_surface=manifest_surface,
            requirement_role=_requirement_role(requirement),
            max_items=max_items,
        )
        return bool(evaluation["covered"]), list(evaluation["evidence"]), evaluation

    alias_evidence = _special_requirement_aliases(requirement_name, manifest_surface)
    if alias_evidence:
        evaluation = _evaluate_requirement_support(
            requirement_kind="port",
            target_kind=target_kind,
            target_type=target_type,
            evidence=alias_evidence,
            overlap_tokens=requirement_tokens,
            requirement_exact_terms=requirement_exact_terms,
            support_policy=support_policy,
            manifest_surface=manifest_surface,
            requirement_role=_requirement_role(requirement),
            max_items=max_items,
            alias_group_matched=True,
        )
        return bool(evaluation["covered"]), list(evaluation["evidence"]), evaluation

    overlap, evidence = _token_overlap(requirement_tokens, manifest_surface)
    if not overlap:
        return False, [], {
            "covered": False,
            "evidence": [],
            "score": 0,
            "threshold": _effective_requirement_threshold(
                requirement_kind="port",
                target_kind=target_kind,
                target_type=target_type,
                support_policy=support_policy,
            ),
            "score_margin": 0,
            "requirement_role": _requirement_role(requirement),
        }

    if not evidence:
        evidence = [{"kind": "generic_other", "value": overlap[0]}]
    evaluation = _evaluate_requirement_support(
        requirement_kind="port",
        target_kind=target_kind,
        target_type=target_type,
        evidence=evidence,
        overlap_tokens=overlap,
        requirement_exact_terms=requirement_exact_terms,
        support_policy=support_policy,
        manifest_surface=manifest_surface,
        requirement_role=_requirement_role(requirement),
        max_items=max_items,
    )
    return bool(evaluation["covered"]), list(evaluation["evidence"]), evaluation


def _match_context_requirement(
    requirement: Mapping[str, Any],
    manifest_surface: Mapping[str, Any],
    support_policy: Mapping[str, Any],
    *,
    target_kind: str,
    target_type: str,
) -> Tuple[bool, List[Dict[str, str]], Dict[str, Any]]:
    requirement_tokens = set(_tokenize(requirement.get("node_type")))
    requirement_tokens.update(_tokenize(requirement.get("description")))
    overlap, evidence = _token_overlap(requirement_tokens, manifest_surface)
    evidence_limits = dict(support_policy.get("evidence_limits") or {})
    max_items = int(evidence_limits.get("context_max_items", 4) or 4)
    if not overlap:
        return False, [], {
            "covered": False,
            "evidence": [],
            "score": 0,
            "threshold": _effective_requirement_threshold(
                requirement_kind="context",
                target_kind=target_kind,
                target_type=target_type,
                support_policy=support_policy,
            ),
            "score_margin": 0,
            "requirement_role": _requirement_role(requirement),
        }
    if not evidence:
        evidence = [{"kind": "generic_other", "value": overlap[0]}]
    evaluation = _evaluate_requirement_support(
        requirement_kind="context",
        target_kind=target_kind,
        target_type=target_type,
        evidence=evidence,
        overlap_tokens=overlap,
        requirement_exact_terms=set(_tokenize(requirement.get("node_type"))),
        support_policy=support_policy,
        manifest_surface=manifest_surface,
        requirement_role=_requirement_role(requirement),
        max_items=max_items,
    )
    return bool(evaluation["covered"]), list(evaluation["evidence"]), evaluation


def _match_join_requirement(
    requirement: Mapping[str, Any],
    manifest_surface: Mapping[str, Any],
    support_policy: Mapping[str, Any],
    *,
    target_kind: str,
    target_type: str,
) -> Tuple[bool, List[Dict[str, str]], Dict[str, Any]]:
    left_match, left_evidence, _ = _match_port_requirement(
        {"name": requirement.get("left_field"), "description": requirement.get("left_field")},
        manifest_surface,
        support_policy,
        target_kind=target_kind,
        target_type=target_type,
    )
    right_match, right_evidence, _ = _match_port_requirement(
        {"name": requirement.get("right_field"), "description": requirement.get("right_field")},
        manifest_surface,
        support_policy,
        target_kind=target_kind,
        target_type=target_type,
    )
    if not left_match and not right_match:
        return False, [], {
            "covered": False,
            "evidence": [],
            "score": 0,
            "threshold": _effective_requirement_threshold(
                requirement_kind="join",
                target_kind=target_kind,
                target_type=target_type,
                support_policy=support_policy,
            ),
            "score_margin": 0,
            "requirement_role": "join",
        }

    requirement_kind = str(requirement.get("requirement_kind") or "")
    tokens = set(manifest_surface.get("tokens", set()))
    kind_ok = False
    kind_evidence: List[Dict[str, str]] = []
    if requirement_kind == "exact_key":
        if manifest_surface.get("key_field_names") or manifest_surface.get("linkage_field_names"):
            kind_ok = True
            kind_evidence.append({"kind": "generic_other", "value": "exact_key_like_fields"})
    elif requirement_kind == "episode_link":
        if "episode_id" in set(manifest_surface.get("linkage_link_types", set())) or "episode" in tokens:
            kind_ok = True
            kind_evidence.append({"kind": "generic_other", "value": "episode_link"})
    elif requirement_kind == "time_anchor":
        time_anchor_tokens = set(
            str(item)
            for item in dict(support_policy.get("join_tokens") or {}).get("time_anchor", [])
            if str(item)
        )
        if manifest_surface.get("time_field_names") or time_anchor_tokens & tokens:
            kind_ok = True
            kind_evidence.append({"kind": "generic_other", "value": "time_anchor"})
    elif requirement_kind == "specimen_link":
        if {"specimen_id", "sample_id", "slide_id"} & set(manifest_surface.get("linkage_link_types", set())):
            kind_ok = True
            kind_evidence.append({"kind": "generic_other", "value": "specimen_link"})
    else:
        kind_ok = True

    if kind_ok and (left_match or right_match):
        requirement_exact_terms = {
            _normalize_name(requirement.get("left_field")),
            _normalize_name(requirement.get("right_field")),
            _normalize_name(requirement_kind),
        }
        evaluation = _evaluate_requirement_support(
            requirement_kind="join",
            target_kind=target_kind,
            target_type=target_type,
            evidence=(left_evidence + right_evidence + kind_evidence),
            overlap_tokens=requirement_exact_terms,
            requirement_exact_terms=requirement_exact_terms,
            support_policy=support_policy,
            manifest_surface=manifest_surface,
            requirement_role="join",
            max_items=6,
            join_kind_matched=bool(kind_ok),
        )
        return bool(evaluation["covered"]), list(evaluation["evidence"]), evaluation
    return False, [], {
        "covered": False,
        "evidence": [],
        "score": 0,
        "threshold": _effective_requirement_threshold(
            requirement_kind="join",
            target_kind=target_kind,
            target_type=target_type,
            support_policy=support_policy,
        ),
        "score_margin": 0,
        "requirement_role": "join",
    }


def _dedupe_evidence(evidence: Sequence[Mapping[str, Any]]) -> List[Dict[str, str]]:
    deduped: List[Dict[str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    for item in evidence:
        kind = str(item.get("kind") or "")
        value = str(item.get("value") or "")
        signature = (kind, value)
        if not kind or not value or signature in seen:
            continue
        deduped.append({"kind": kind, "value": value})
        seen.add(signature)
    return deduped


def _explicit_constraint_requirement_from_port(port: Mapping[str, Any]) -> Dict[str, Any] | None:
    field_name = _normalize_name(port.get("name"))
    if field_name.endswith("_spec"):
        field_name = field_name[: -len("_spec")]
    if not field_name or field_name in _NON_ARTIFACT_EXPLICIT_CONSTRAINT_FIELDS:
        return None

    raw_value = str(port.get("description") or "")
    explicit_value_match = re.search(
        r"^\s*explicit\s+[a-z0-9_]+\s+constraint:\s*(.+?)\s*$",
        raw_value,
        flags=re.IGNORECASE,
    )
    if explicit_value_match:
        raw_value = explicit_value_match.group(1)
    requirement_id = f"constraint:{field_name}"
    if field_name == "measurement_modality" or field_name.startswith("measurement_modality_"):
        modality_value = ""
        if field_name.startswith("measurement_modality_"):
            modality_value = _normalize_name(field_name.removeprefix("measurement_modality_"))
        match = re.search(r"measurement_modality\s+constraint:\s*([a-z0-9_]+)", raw_value, flags=re.IGNORECASE)
        modality_value = _normalize_name(match.group(1)) if match else modality_value
        if modality_value:
            raw_value = modality_value
            requirement_id = f"constraint:measurement_modality:{modality_value}"
            field_name = "measurement_modality"

    return {
        "requirement_id": requirement_id,
        "kind": "constraint",
        "role": "constraint",
        "field": field_name,
        "value": raw_value,
    }


def _node_requirements(node: Mapping[str, Any]) -> List[Dict[str, Any]]:
    requirements: List[Dict[str, Any]] = []
    for port in node.get("inputs", []):
        if not isinstance(port, Mapping):
            continue
        if str(port.get("data_type") or "") == "explicit_constraint":
            requirement = _explicit_constraint_requirement_from_port(port)
            if requirement:
                requirements.append(requirement)
            continue
        name = str(port.get("name") or "")
        if not name:
            continue
        requirements.append(
            {
                "requirement_id": f"input:{name}",
                "kind": "port",
                "role": "input",
                "name": name,
                "entity": str(port.get("entity") or ""),
                "data_type": str(port.get("data_type") or ""),
                "description": str(port.get("description") or ""),
            }
        )
    for port in node.get("outputs", []):
        if not isinstance(port, Mapping):
            continue
        name = str(port.get("name") or "")
        if not name:
            continue
        requirements.append(
            {
                "requirement_id": f"output:{name}",
                "kind": "port",
                "role": "output",
                "name": name,
                "entity": str(port.get("entity") or ""),
                "data_type": str(port.get("data_type") or ""),
                "description": str(port.get("description") or ""),
            }
        )
    return requirements


def _edge_requirements(edge: Mapping[str, Any]) -> List[Dict[str, Any]]:
    requirements: List[Dict[str, Any]] = []
    join_requirements = edge.get("join_requirements") if isinstance(edge.get("join_requirements"), list) else []
    for item in join_requirements:
        if not isinstance(item, Mapping):
            continue
        left_field = str(item.get("left_field") or "")
        right_field = str(item.get("right_field") or "")
        requirement_kind = str(item.get("requirement_kind") or "")
        if not left_field or not right_field or not requirement_kind:
            continue
        requirements.append(
            {
                "requirement_id": f"join:{left_field}:{right_field}:{requirement_kind}",
                "kind": "join",
                "role": "join",
                "left_field": left_field,
                "right_field": right_field,
                "requirement_kind": requirement_kind,
            }
        )
    if requirements:
        return requirements
    return [
        {
            "requirement_id": f"edge:{str(edge.get('edge_id') or '')}",
            "kind": "context",
            "role": "context",
            "node_type": str(edge.get("relation") or ""),
            "description": str(edge.get("description") or ""),
        }
    ]


def _support_shape_scores(
    *,
    coverage_status: str,
    covered_requirement_details: Sequence[Mapping[str, Any]],
    total_requirement_count: int,
    support_policy: Mapping[str, Any],
) -> Dict[str, int]:
    controls = dict(support_policy.get("support_shape_controls") or {})
    strong_margin_threshold = int(controls.get("strong_margin_threshold", 2) or 0)
    concentrated_requirement_bonus = int(controls.get("concentrated_requirement_bonus", 0) or 0)
    diffuse_requirement_penalty = int(controls.get("diffuse_requirement_penalty", 0) or 0)
    single_artifact_full_target_bonus = int(controls.get("single_artifact_full_target_bonus", 0) or 0)
    single_artifact_near_full_bonus = int(controls.get("single_artifact_near_full_bonus", 0) or 0)

    covered_count = len(covered_requirement_details)
    strong_count = sum(
        1
        for item in covered_requirement_details
        if int(item.get("score_margin") or 0) >= strong_margin_threshold
    )
    weak_count = max(0, covered_count - strong_count)

    selection_bonus_score = 0
    selection_bonus_score += strong_count * concentrated_requirement_bonus
    selection_bonus_score -= weak_count * diffuse_requirement_penalty
    if coverage_status == "full":
        selection_bonus_score += single_artifact_full_target_bonus
    elif covered_count > 0 and total_requirement_count > 0 and covered_count == max(0, total_requirement_count - 1):
        selection_bonus_score += single_artifact_near_full_bonus
    return {
        "strong_requirement_count": int(strong_count),
        "weak_requirement_count": int(weak_count),
        "selection_bonus_score": int(selection_bonus_score),
    }


def _target_support_for_node(
    node: Mapping[str, Any],
    manifest_surface: Mapping[str, Any],
    support_policy: Mapping[str, Any],
) -> Dict[str, Any]:
    target_type = str(node.get("node_type") or "")
    covered_requirements: List[str] = []
    evidence: List[Dict[str, str]] = []
    covered_requirement_details: List[Dict[str, Any]] = []
    requirements = _node_requirements(node)
    requirement_ids = [str(item["requirement_id"]) for item in requirements]
    required_modality = _required_measurement_modality(requirements)
    if required_modality and not _manifest_supports_measurement_modality(required_modality, manifest_surface):
        return _empty_target_support(
            target_kind="node",
            target_id=str(node.get("node_id") or ""),
            requirement_ids=requirement_ids,
            notes=f"measurement_modality_gate_failed:{required_modality}",
        )
    target_evidence_limit = int(dict(support_policy.get("evidence_limits") or {}).get("target_max_items", 8) or 8)
    for requirement in requirements:
        if requirement["kind"] == "port":
            covered, requirement_evidence, requirement_eval = _match_port_requirement(
                requirement,
                manifest_surface,
                support_policy,
                target_kind="node",
                target_type=target_type,
            )
        elif requirement["kind"] == "constraint":
            covered, requirement_evidence, requirement_eval = _match_constraint_requirement(
                requirement,
                manifest_surface,
                support_policy,
                target_kind="node",
                target_type=target_type,
            )
        else:
            covered, requirement_evidence, requirement_eval = _match_context_requirement(
                requirement,
                manifest_surface,
                support_policy,
                target_kind="node",
                target_type=target_type,
            )
        if covered:
            covered_requirements.append(str(requirement["requirement_id"]))
            evidence.extend(requirement_evidence)
            covered_requirement_details.append(
                {
                    "requirement_id": str(requirement["requirement_id"]),
                    "requirement_kind": str(requirement["kind"]),
                    "requirement_role": str(requirement_eval.get("requirement_role") or _requirement_role(requirement)),
                    "score": int(requirement_eval.get("score") or 0),
                    "threshold": int(requirement_eval.get("threshold") or 0),
                    "score_margin": int(requirement_eval.get("score_margin") or 0),
                }
            )
    missing_requirements = [item for item in requirement_ids if item not in covered_requirements]
    coverage_status = _support_level_from_coverage(
        target_kind="node",
        target_type=target_type,
        covered_count=len(covered_requirements),
        total_count=len(requirement_ids),
        support_policy=support_policy,
    )
    support_score = sum(max(0, int(item.get("score_margin") or 0) + 1) for item in covered_requirement_details)
    shape_scores = _support_shape_scores(
        coverage_status=coverage_status,
        covered_requirement_details=covered_requirement_details,
        total_requirement_count=len(requirement_ids),
        support_policy=support_policy,
    )
    return {
        "target_kind": "node",
        "target_id": str(node.get("node_id") or ""),
        "coverage_status": coverage_status,
        "covered_requirements": covered_requirements,
        "missing_requirements": missing_requirements,
        "evidence": _dedupe_evidence(evidence)[:target_evidence_limit],
        "requirement_details": covered_requirement_details,
        "support_score": int(support_score),
        "selection_bonus_score": int(shape_scores["selection_bonus_score"]),
        "strong_requirement_count": int(shape_scores["strong_requirement_count"]),
        "weak_requirement_count": int(shape_scores["weak_requirement_count"]),
    }


def _target_support_for_edge(
    edge: Mapping[str, Any],
    manifest_surface: Mapping[str, Any],
    support_policy: Mapping[str, Any],
) -> Dict[str, Any]:
    target_type = str(edge.get("relation") or "")
    covered_requirements: List[str] = []
    evidence: List[Dict[str, str]] = []
    covered_requirement_details: List[Dict[str, Any]] = []
    requirements = _edge_requirements(edge)
    target_evidence_limit = int(dict(support_policy.get("evidence_limits") or {}).get("target_max_items", 8) or 8)
    for requirement in requirements:
        if requirement["kind"] == "join":
            covered, requirement_evidence, requirement_eval = _match_join_requirement(
                requirement,
                manifest_surface,
                support_policy,
                target_kind="edge",
                target_type=target_type,
            )
        else:
            covered, requirement_evidence, requirement_eval = _match_context_requirement(
                requirement,
                manifest_surface,
                support_policy,
                target_kind="edge",
                target_type=target_type,
            )
        if covered:
            covered_requirements.append(str(requirement["requirement_id"]))
            evidence.extend(requirement_evidence)
            covered_requirement_details.append(
                {
                    "requirement_id": str(requirement["requirement_id"]),
                    "requirement_kind": str(requirement["kind"]),
                    "requirement_role": str(requirement_eval.get("requirement_role") or _requirement_role(requirement)),
                    "score": int(requirement_eval.get("score") or 0),
                    "threshold": int(requirement_eval.get("threshold") or 0),
                    "score_margin": int(requirement_eval.get("score_margin") or 0),
                }
            )
    requirement_ids = [str(item["requirement_id"]) for item in requirements]
    missing_requirements = [item for item in requirement_ids if item not in covered_requirements]
    coverage_status = _support_level_from_coverage(
        target_kind="edge",
        target_type=target_type,
        covered_count=len(covered_requirements),
        total_count=len(requirement_ids),
        support_policy=support_policy,
    )
    support_score = sum(max(0, int(item.get("score_margin") or 0) + 1) for item in covered_requirement_details)
    shape_scores = _support_shape_scores(
        coverage_status=coverage_status,
        covered_requirement_details=covered_requirement_details,
        total_requirement_count=len(requirement_ids),
        support_policy=support_policy,
    )
    return {
        "target_kind": "edge",
        "target_id": str(edge.get("edge_id") or ""),
        "coverage_status": coverage_status,
        "covered_requirements": covered_requirements,
        "missing_requirements": missing_requirements,
        "evidence": _dedupe_evidence(evidence)[:target_evidence_limit],
        "requirement_details": covered_requirement_details,
        "support_score": int(support_score),
        "selection_bonus_score": int(shape_scores["selection_bonus_score"]),
        "strong_requirement_count": int(shape_scores["strong_requirement_count"]),
        "weak_requirement_count": int(shape_scores["weak_requirement_count"]),
    }


def build_artifact_support_report(
    *,
    arg_payload: Mapping[str, Any],
    manifest_records: Sequence[Mapping[str, Any]],
    support_policy: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    normalized_support_policy = _normalize_artifact_support_policy(support_policy)
    relevant_node_ids = _artifact_relevant_node_ids(arg_payload)
    relevant_node_id_set = set(relevant_node_ids)
    node_map = {
        str(node.get("node_id") or ""): node
        for node in arg_payload.get("nodes", [])
        if isinstance(node, Mapping) and str(node.get("node_id") or "") in relevant_node_id_set
    }
    relevant_edge_ids = _artifact_relevant_edge_ids(arg_payload, relevant_node_id_set)
    edge_map = {
        str(edge.get("edge_id") or ""): edge
        for edge in arg_payload.get("edges", [])
        if isinstance(edge, Mapping) and str(edge.get("edge_id") or "") in set(relevant_edge_ids)
    }

    artifact_supports: List[Dict[str, Any]] = []
    for manifest_record in sorted(
        (dict(item) for item in manifest_records if isinstance(item, Mapping)),
        key=lambda row: (str(row.get("relative_path") or ""), str(row.get("artifact_id") or "")),
    ):
        manifest_surface = _build_manifest_surface(manifest_record)
        disqualifiers: List[str] = []
        extraction_status = str(manifest_record.get("extraction_status") or "")
        if extraction_status in {"error", "unsupported"}:
            disqualifiers.append(f"artifact extraction_status={extraction_status}")
        if str(manifest_record.get("artifact_kind") or "") == "artifact_manifest_error":
            disqualifiers.append("artifact manifest derivation error")

        target_supports: List[Dict[str, Any]] = []
        for node_id in relevant_node_ids:
            node = node_map[node_id]
            target_supports.append(
                _target_support_for_node(
                    node,
                    manifest_surface,
                    normalized_support_policy,
                )
            )
        for edge_id in relevant_edge_ids:
            edge = edge_map[edge_id]
            target_supports.append(
                _target_support_for_edge(
                    edge,
                    manifest_surface,
                    normalized_support_policy,
                )
            )

        non_none_statuses = [
            str(item.get("coverage_status") or "")
            for item in target_supports
            if str(item.get("coverage_status") or "") != "none"
        ]
        if disqualifiers:
            overall_status = "disqualified"
        elif not non_none_statuses:
            overall_status = "none"
        elif all(status == "full" for status in non_none_statuses):
            overall_status = "full"
        else:
            overall_status = "partial"

        artifact_supports.append(
            {
                "artifact_id": str(manifest_record.get("artifact_id") or ""),
                "relative_path": str(manifest_record.get("relative_path") or ""),
                "overall_status": overall_status,
                "target_supports": target_supports,
                "disqualifiers": disqualifiers,
            }
        )

    report = {
        "schema_version": "artifact_support_report_v1",
        "arg_id": str(arg_payload.get("arg_id") or ""),
        "hypothesis_id": str(arg_payload.get("hypothesis_id") or ""),
        "repository_id": str(arg_payload.get("repository_id") or ""),
        "artifact_supports": artifact_supports,
        "provenance": {
            "source_arg_sha256": _sha256_hex(dict(arg_payload)),
            "source_manifest_collection_sha256": _sha256_hex(
                [
                    {
                        "artifact_id": str(item.get("artifact_id") or ""),
                        "relative_path": str(item.get("relative_path") or ""),
                        "artifact_kind": str(item.get("artifact_kind") or ""),
                        "extraction_status": str(item.get("extraction_status") or ""),
                    }
                    for item in sorted(
                        (dict(record) for record in manifest_records if isinstance(record, Mapping)),
                        key=lambda row: (str(row.get("artifact_id") or ""), str(row.get("relative_path") or "")),
                    )
                ]
            ),
            "evaluator_name": "artifact_support_evaluator",
            "evaluator_version": "artifact_support_report_v1",
            "support_policy_name": str(normalized_support_policy.get("policy_name") or ""),
            "support_policy_version": str(normalized_support_policy.get("policy_version") or ""),
            "support_policy_sha256": _sha256_hex(normalized_support_policy),
        },
    }
    validate_artifact_support_report(report)
    return report


def _required_targets_and_requirements(arg_payload: Mapping[str, Any]) -> Dict[Tuple[str, str], Set[str]]:
    relevant_node_ids = _artifact_relevant_node_ids(arg_payload)
    relevant_node_id_set = set(relevant_node_ids)
    node_map = {
        str(node.get("node_id") or ""): node
        for node in arg_payload.get("nodes", [])
        if isinstance(node, Mapping) and str(node.get("node_id") or "") in relevant_node_id_set
    }
    relevant_edge_ids = _artifact_relevant_edge_ids(arg_payload, relevant_node_id_set)
    edge_map = {
        str(edge.get("edge_id") or ""): edge
        for edge in arg_payload.get("edges", [])
        if isinstance(edge, Mapping) and str(edge.get("edge_id") or "") in set(relevant_edge_ids)
    }

    target_requirements: Dict[Tuple[str, str], Set[str]] = {}
    for node_id in relevant_node_ids:
        target_requirements[("node", node_id)] = {
            str(item["requirement_id"]) for item in _node_requirements(node_map[node_id])
        }
    for edge_id in relevant_edge_ids:
        target_requirements[("edge", edge_id)] = {
            str(item["requirement_id"]) for item in _edge_requirements(edge_map[edge_id])
        }
    return target_requirements


def build_artifact_selection_result(
    *,
    arg_payload: Mapping[str, Any],
    manifest_records: Sequence[Mapping[str, Any]],
    support_report: Mapping[str, Any],
    selection_policy: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    normalized_selection_policy = _normalize_artifact_selection_policy(selection_policy)
    target_requirements = _required_targets_and_requirements(arg_payload)
    covered_by_target: Dict[Tuple[str, str], Set[str]] = {target: set() for target in target_requirements}
    manifest_by_artifact_id = {
        str(item.get("artifact_id") or ""): dict(item)
        for item in manifest_records
        if isinstance(item, Mapping) and str(item.get("artifact_id") or "")
    }

    candidate_rows: List[Dict[str, Any]] = []
    for artifact_support in support_report.get("artifact_supports", []):
        if not isinstance(artifact_support, Mapping):
            continue
        if str(artifact_support.get("overall_status") or "") == "disqualified":
            continue
        artifact_id = str(artifact_support.get("artifact_id") or "")
        relative_path = str(artifact_support.get("relative_path") or "")
        contributions: Dict[Tuple[str, str], Set[str]] = {}
        for target_support in artifact_support.get("target_supports", []):
            if not isinstance(target_support, Mapping):
                continue
            target_kind = str(target_support.get("target_kind") or "")
            target_id = str(target_support.get("target_id") or "")
            target_key = (target_kind, target_id)
            if target_key not in target_requirements:
                continue
            contributions[target_key] = set(
                str(item) for item in target_support.get("covered_requirements", []) if str(item)
            ) & target_requirements[target_key]
        candidate_rows.append(
            {
                "artifact_id": artifact_id,
                "relative_path": relative_path,
                "artifact_kind": str(manifest_by_artifact_id.get(artifact_id, {}).get("artifact_kind") or ""),
                "size_bytes": int(manifest_by_artifact_id.get(artifact_id, {}).get("size_bytes") or 0),
                "contributions": contributions,
                "support_by_target": {
                    (str(item.get("target_kind") or ""), str(item.get("target_id") or "")): dict(item)
                    for item in artifact_support.get("target_supports", [])
                    if isinstance(item, Mapping)
                },
            }
        )

    selected_artifacts: List[Dict[str, Any]] = []
    selected_artifact_ids: Set[str] = set()
    order_index = 1
    selection_gain_weights = dict(normalized_selection_policy.get("selection_gain_weights") or {})
    new_requirement_weight = int(selection_gain_weights.get("new_requirement_weight", 100) or 100)
    full_target_bonus = int(selection_gain_weights.get("full_target_bonus", 0) or 0)
    partial_target_bonus = int(selection_gain_weights.get("partial_target_bonus", 0) or 0)
    single_artifact_sufficiency_bonus = int(
        selection_gain_weights.get("single_artifact_sufficiency_bonus", 0) or 0
    )
    cross_artifact_stitching_penalty = int(
        selection_gain_weights.get("cross_artifact_stitching_penalty", 0) or 0
    )
    whole_slide_image_directory_bonus = int(
        selection_gain_weights.get("whole_slide_image_directory_bonus", 0) or 0
    )
    tie_break_preferences = dict(normalized_selection_policy.get("tie_break_preferences") or {})
    node_requirement_weight = int(selection_gain_weights.get("node_requirement_weight", new_requirement_weight) or new_requirement_weight)
    edge_requirement_weight = int(selection_gain_weights.get("edge_requirement_weight", new_requirement_weight) or new_requirement_weight)
    prefer_smaller_size = bool(tie_break_preferences.get("prefer_smaller_size_bytes_on_equal_gain", True))
    prefer_lexicographic_path = bool(
        tie_break_preferences.get("prefer_lexicographically_smaller_relative_path_on_equal_gain_and_size", True)
    )
    while True:
        best_row: Dict[str, Any] | None = None
        best_gain = 0
        best_gain_score = -1
        best_new_requirements: Dict[Tuple[str, str], Set[str]] = {}

        for candidate in candidate_rows:
            artifact_id = str(candidate.get("artifact_id") or "")
            if artifact_id in selected_artifact_ids:
                continue
            new_requirements: Dict[Tuple[str, str], Set[str]] = {}
            gain = 0
            gain_score = 0
            contributed_target_kinds: Set[str] = set()
            for target_key, contribution in dict(candidate.get("contributions") or {}).items():
                uncovered = set(contribution) - covered_by_target[target_key]
                if uncovered:
                    new_requirements[target_key] = uncovered
                    gain += len(uncovered)
                    target_requirement_weight = node_requirement_weight if str(target_key[0]) == "node" else edge_requirement_weight
                    gain_score += len(uncovered) * target_requirement_weight
                    support_by_target = dict(candidate.get("support_by_target") or {})
                    target_support = dict(support_by_target.get(target_key) or {})
                    coverage_status = str(target_support.get("coverage_status") or "")
                    if coverage_status == "full":
                        gain_score += full_target_bonus + single_artifact_sufficiency_bonus
                    elif coverage_status == "partial":
                        gain_score += partial_target_bonus
                    gain_score += int(target_support.get("selection_bonus_score") or 0)
                    if (
                        whole_slide_image_directory_bonus
                        and str(candidate.get("artifact_kind") or "") == "whole_slide_image_directory"
                        and "input:whole_slide_image" in target_requirements.get(target_key, set())
                    ):
                        gain_score += whole_slide_image_directory_bonus
                    contributed_target_kinds.add(str(target_key[0]))
            if gain <= 0:
                continue
            if contributed_target_kinds == {"edge"}:
                gain_score -= cross_artifact_stitching_penalty
            if best_row is None:
                best_row = candidate
                best_gain = gain
                best_gain_score = gain_score
                best_new_requirements = new_requirements
                continue
            best_size = int(best_row.get("size_bytes") or 0)
            candidate_size = int(candidate.get("size_bytes") or 0)
            if (
                gain_score > best_gain_score
                or (
                    gain_score == best_gain_score
                    and gain > best_gain
                )
                or (
                    gain_score == best_gain_score
                    and gain == best_gain
                    and prefer_smaller_size
                    and candidate_size < best_size
                )
                or (
                    gain_score == best_gain_score
                    and gain == best_gain
                    and prefer_lexicographic_path
                    and candidate_size == best_size
                    and str(candidate.get("relative_path") or "") < str(best_row.get("relative_path") or "")
                )
            ):
                best_row = candidate
                best_gain = gain
                best_gain_score = gain_score
                best_new_requirements = new_requirements

        if best_row is None:
            break

        artifact_id = str(best_row.get("artifact_id") or "")
        selected_artifact_ids.add(artifact_id)
        for target_key, new_requirements in best_new_requirements.items():
            covered_by_target[target_key].update(new_requirements)
        contributes_targets = [
            {"target_kind": target_kind, "target_id": target_id}
            for target_kind, target_id in sorted(best_new_requirements)
        ]
        selected_artifacts.append(
            {
                "artifact_id": artifact_id,
                "relative_path": str(best_row.get("relative_path") or ""),
                "selected_order": order_index,
                "marginal_gain": int(best_gain),
                "marginal_score": int(best_gain_score),
                "contributes_targets": contributes_targets,
                "selection_reason": (
                    f"Greedy coverage selected this artifact for {best_gain} newly covered requirements "
                    f"with weighted gain {best_gain_score} across {len(contributes_targets)} targets."
                ),
            }
        )
        order_index += 1

        if all(target_requirements[target] <= covered_by_target[target] for target in target_requirements):
            break

    satisfied_targets: List[Dict[str, str]] = []
    unsatisfied_targets: List[Dict[str, str]] = []
    rejection_reasons: List[str] = []
    for target_kind, target_id in sorted(target_requirements):
        required_reqs = target_requirements[(target_kind, target_id)]
        covered_reqs = covered_by_target[(target_kind, target_id)]
        target_ref = {"target_kind": target_kind, "target_id": target_id}
        if required_reqs <= covered_reqs:
            satisfied_targets.append(target_ref)
        else:
            unsatisfied_targets.append(target_ref)
            missing = sorted(required_reqs - covered_reqs)
            rejection_reasons.append(
                f"Unsatisfied {target_kind} target {target_id}: missing requirements {missing}"
            )

    decision = "selected" if not unsatisfied_targets and selected_artifacts else "rejected"
    total_size_bytes = sum(
        int(manifest_by_artifact_id.get(str(item.get("artifact_id") or ""), {}).get("size_bytes") or 0)
        for item in selected_artifacts
    )
    result = {
        "schema_version": "artifact_selection_result_v1",
        "arg_id": str(arg_payload.get("arg_id") or ""),
        "hypothesis_id": str(arg_payload.get("hypothesis_id") or ""),
        "repository_id": str(arg_payload.get("repository_id") or ""),
        "decision": decision,
        "selected_artifacts": selected_artifacts,
        "satisfied_targets": satisfied_targets,
        "unsatisfied_targets": unsatisfied_targets,
        "rejection_reasons": rejection_reasons if decision == "rejected" else [],
        "summary": {
            "artifact_count": len(selected_artifacts),
            "total_size_bytes": int(total_size_bytes),
            "satisfied_target_count": len(satisfied_targets),
            "unsatisfied_target_count": len(unsatisfied_targets),
        },
        "provenance": {
            "source_support_report_sha256": _sha256_hex(dict(support_report)),
            "selector_name": "artifact_selector",
            "selector_version": "artifact_selection_result_v1",
            "selection_strategy": str(normalized_selection_policy.get("selection_strategy") or "greedy_coverage_v1"),
            "selection_policy_name": str(normalized_selection_policy.get("policy_name") or ""),
            "selection_policy_version": str(normalized_selection_policy.get("policy_version") or ""),
            "selection_policy_sha256": _sha256_hex(normalized_selection_policy),
        },
    }
    validate_artifact_selection_result(result)
    return result


def run_artifact_support_and_selection_block(
    *,
    arg_payload: Mapping[str, Any],
    manifest_records: Sequence[Mapping[str, Any]],
    support_policy: Mapping[str, Any] | None = None,
    selection_policy: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    support_report = build_artifact_support_report(
        arg_payload=arg_payload,
        manifest_records=manifest_records,
        support_policy=support_policy,
    )
    selection_result = build_artifact_selection_result(
        arg_payload=arg_payload,
        manifest_records=manifest_records,
        support_report=support_report,
        selection_policy=selection_policy,
    )
    return {
        "artifact_support_report": support_report,
        "artifact_selection_result": selection_result,
    }


__all__ = [
    "build_default_artifact_selection_policy",
    "build_default_artifact_support_policy",
    "build_artifact_selection_result",
    "build_artifact_support_report",
    "load_jsonl_records",
    "resolve_artifact_selection_policy",
    "resolve_artifact_support_policy",
    "run_artifact_support_and_selection_block",
    "validate_artifact_selection_result",
    "validate_artifact_support_report",
]
