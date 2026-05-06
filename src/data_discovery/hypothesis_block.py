from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from jsonschema import Draft202012Validator


_SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"
_HYPOTHESIS_INTAKE_SCHEMA_PATH = _SCHEMA_DIR / "hypothesis_intake.schema.json"
_HYPOTHESIS_ADMISSIBILITY_SCHEMA_PATH = _SCHEMA_DIR / "hypothesis_admissibility_report.schema.json"
_ARG_SCHEMA_PATH = _SCHEMA_DIR / "analysis_requirement_graph.schema.json"

_FIELD_NAMES: Tuple[str, ...] = (
    "population",
    "condition",
    "cohort",
    "exposure",
    "comparator",
    "predictor",
    "predictor_measurement",
    "outcome",
    "outcome_measurement",
    "time_anchor",
    "inclusion_rule",
    "exclusion_rule",
    "adjustment_set",
    "estimand",
    "validation_requirement",
)
_FIELD_NAME_SET = set(_FIELD_NAMES)
_SOURCE_NAMES = {"hypothesis_text", "human_followup", "attached_spec"}
_SOURCE_KIND_NAMES = {"human_direct", "human_curated", "human_form_entry"}
_REQUIRED_FIELDS: Tuple[str, ...] = (
    "cohort",
    "exposure",
    "predictor",
    "predictor_measurement",
    "outcome",
    "outcome_measurement",
    "time_anchor",
    "estimand",
    "validation_requirement",
)
_ESTIMAND_POLICIES: Mapping[str, Dict[str, Any]] = {
    "association": {
        "requires_exposure": False,
        "requires_comparator": False,
        "objective": "Estimate the association between predictor and outcome within the explicit analysis cohort.",
    },
    "predictive_effect": {
        "requires_exposure": True,
        "requires_comparator": True,
        "objective": "Estimate whether predictor modifies or predicts differential treatment benefit versus the explicit comparator.",
    },
    "comparative_effect": {
        "requires_exposure": True,
        "requires_comparator": True,
        "objective": "Compare outcomes across explicit treatment definitions using the predictor as part of the analysis target.",
    },
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _load_schema(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_payload(*, payload: Dict[str, Any], schema_path: Path, label: str) -> None:
    schema = _load_schema(schema_path)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(payload), key=lambda err: ("/".join(str(part) for part in err.path), err.validator))
    if not errors:
        return
    first_error = errors[0]
    error_path = "$" + "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in first_error.path)
    raise ValueError(f"{label} schema validation failed at {error_path}: {first_error.message}")


def _normalize_identifier_fragment(value: str, *, default: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return normalized or default


def _normalize_field_name(value: Any) -> str:
    field_name = str(value or "").strip()
    if field_name not in _FIELD_NAME_SET:
        raise ValueError(f"Unsupported hypothesis field: {field_name!r}")
    return field_name


def _normalize_source_name(value: Any) -> str:
    source_name = str(value or "").strip()
    if source_name not in _SOURCE_NAMES:
        raise ValueError(f"Unsupported explicit constraint source: {source_name!r}")
    return source_name


def _normalize_source_kind(value: Any) -> str:
    source_kind = str(value or "").strip()
    if source_kind not in _SOURCE_KIND_NAMES:
        raise ValueError(f"Unsupported hypothesis source_kind: {source_kind!r}")
    return source_kind


def _normalize_constraint(raw_constraint: Mapping[str, Any]) -> Dict[str, str]:
    field_name = _normalize_field_name(raw_constraint.get("field"))
    value = str(raw_constraint.get("value") or "").strip()
    source = _normalize_source_name(raw_constraint.get("source"))
    source_excerpt = str(raw_constraint.get("source_excerpt") or "").strip()
    if not value:
        raise ValueError(f"Explicit constraint for field {field_name!r} must include non-empty value")
    if not source_excerpt:
        raise ValueError(f"Explicit constraint for field {field_name!r} must include non-empty source_excerpt")
    return {
        "field": field_name,
        "value": value,
        "source": source,
        "source_excerpt": source_excerpt,
    }


def _normalize_constraints(raw_constraints: Sequence[Mapping[str, Any]] | None) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    for raw_constraint in raw_constraints or []:
        if not isinstance(raw_constraint, Mapping):
            continue
        normalized.append(_normalize_constraint(raw_constraint))
    unique: Dict[Tuple[str, str, str, str], Dict[str, str]] = {}
    for constraint in normalized:
        signature = (
            constraint["field"],
            constraint["value"],
            constraint["source"],
            constraint["source_excerpt"],
        )
        unique[signature] = constraint
    return [unique[key] for key in sorted(unique.keys())]


def _normalize_notes(value: Any) -> str | None:
    notes = str(value or "").strip()
    return notes or None


def _build_hypothesis_id(*, repository_id: str, hypothesis_text: str, explicit_constraints: Sequence[Mapping[str, Any]]) -> str:
    digest = _sha256_text(
        _canonical_json(
            {
                "repository_id": repository_id,
                "hypothesis_text": hypothesis_text,
                "explicit_constraints": list(explicit_constraints),
            }
        )
    )
    return f"hypothesis_{digest[:24]}"


def build_hypothesis_intake(
    *,
    repository_id: str,
    hypothesis_text: str,
    explicit_constraints: Sequence[Mapping[str, Any]] | None,
    source_kind: str,
    source_label: str | None = None,
    notes: str | None = None,
    hypothesis_id: str | None = None,
) -> Dict[str, Any]:
    repository_id_value = _normalize_identifier_fragment(str(repository_id or ""), default="repository")
    hypothesis_text_value = str(hypothesis_text or "").strip()
    if not hypothesis_text_value:
        raise ValueError("hypothesis_text must be non-empty")
    normalized_constraints = _normalize_constraints(explicit_constraints)
    notes_value = _normalize_notes(notes)
    payload: Dict[str, Any] = {
        "schema_version": "hypothesis_intake_v1",
        "hypothesis_id": hypothesis_id or _build_hypothesis_id(
            repository_id=repository_id_value,
            hypothesis_text=hypothesis_text_value,
            explicit_constraints=normalized_constraints,
        ),
        "repository_id": repository_id_value,
        "hypothesis_text": hypothesis_text_value,
        "explicit_constraints": normalized_constraints,
        "provenance": {
            "source_kind": _normalize_source_kind(source_kind),
            "verbatim_hypothesis_text_sha256": _sha256_text(hypothesis_text_value),
        },
    }
    source_label_value = str(source_label or "").strip()
    if source_label_value:
        payload["provenance"]["source_label"] = source_label_value
    if notes_value:
        payload["notes"] = notes_value
    validate_hypothesis_intake(payload)
    return payload


def validate_hypothesis_intake(payload: Dict[str, Any]) -> None:
    _validate_payload(
        payload=payload,
        schema_path=_HYPOTHESIS_INTAKE_SCHEMA_PATH,
        label="hypothesis_intake_v1",
    )


def _group_constraints_by_field(explicit_constraints: Sequence[Mapping[str, Any]]) -> Dict[str, List[Dict[str, str]]]:
    grouped: Dict[str, List[Dict[str, str]]] = {field_name: [] for field_name in _FIELD_NAMES}
    for constraint in explicit_constraints:
        field_name = str(constraint.get("field") or "")
        if field_name in grouped:
            grouped[field_name].append(dict(constraint))
    return grouped


def _unique_constraint_values(constraints: Sequence[Mapping[str, Any]]) -> List[str]:
    return sorted({str(constraint.get("value") or "").strip() for constraint in constraints if str(constraint.get("value") or "").strip()})


def _canonical_estimand(value: str) -> str:
    return _normalize_identifier_fragment(value, default="estimand")


def _field_assessment(
    *,
    field_name: str,
    constraints: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    unique_values = _unique_constraint_values(constraints)
    assessment: Dict[str, Any] = {"field": field_name}
    if not unique_values:
        assessment["status"] = "missing"
        return assessment
    if len(unique_values) > 1:
        assessment["status"] = "conflicting"
        assessment["observed_values"] = unique_values
        assessment["notes"] = "Multiple explicit values were supplied for this field."
        return assessment
    assessment["status"] = "present"
    assessment["observed_values"] = unique_values
    return assessment


def _clarification_question(field_name: str) -> str:
    prompts: Mapping[str, str] = {
        "cohort": "Specify the exact cohort definition that should be used to build the ARG.",
        "exposure": "Specify the exact exposure or treatment episode definition.",
        "predictor": "Specify the exact predictor or biomarker being evaluated.",
        "predictor_measurement": "Specify how the predictor is measured, including assay or abstraction rule.",
        "outcome": "Specify the exact outcome being analyzed.",
        "outcome_measurement": "Specify how the outcome is measured or labeled.",
        "time_anchor": "Specify the exact time anchor that links exposure, predictor, and outcome.",
        "estimand": "Choose one supported estimand: association, predictive_effect, or comparative_effect.",
        "validation_requirement": "Specify the validation requirement explicitly.",
        "comparator": "Specify the exact comparator required by the chosen estimand.",
    }
    return prompts.get(field_name, f"Specify the exact value for {field_name}.")


def _build_alternative_arg_candidates(
    conflicting_fields: Sequence[str],
    grouped_constraints: Mapping[str, Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for field_name in conflicting_fields:
        for index, value in enumerate(_unique_constraint_values(grouped_constraints.get(field_name, [])), start=1):
            candidates.append(
                {
                    "candidate_id": f"{field_name}_candidate_{index}",
                    "summary": f"{field_name} = {value}",
                    "differing_fields": [field_name],
                }
            )
    return candidates


def _required_fields_for_estimand(estimand_policy: Mapping[str, Any] | None) -> List[str]:
    required_fields = [field_name for field_name in _REQUIRED_FIELDS if field_name != "exposure"]
    if not estimand_policy or bool(estimand_policy.get("requires_exposure", True)):
        required_fields.insert(1, "exposure")
    if estimand_policy and bool(estimand_policy.get("requires_comparator")):
        required_fields.append("comparator")
    return required_fields


def evaluate_hypothesis_admissibility(intake: Dict[str, Any]) -> Dict[str, Any]:
    validate_hypothesis_intake(intake)
    grouped_constraints = _group_constraints_by_field(list(intake.get("explicit_constraints") or []))
    checked_fields: List[Dict[str, Any]] = []
    clarification_requests: List[Dict[str, str]] = []
    rejection_reasons: List[str] = []
    accepted_constraints: List[Dict[str, Any]] = []
    conflicting_fields: List[str] = []
    ambiguous_fields: List[str] = []

    for field_name in _FIELD_NAMES:
        assessment = _field_assessment(field_name=field_name, constraints=grouped_constraints[field_name])
        unique_values = _unique_constraint_values(grouped_constraints[field_name])
        if field_name == "estimand" and assessment["status"] == "present":
            canonical_value = _canonical_estimand(unique_values[0])
            if canonical_value not in _ESTIMAND_POLICIES:
                assessment["status"] = "ambiguous"
                assessment["notes"] = (
                    "Unsupported estimand value. Supported structural estimands are: "
                    + ", ".join(sorted(_ESTIMAND_POLICIES.keys()))
                )
                ambiguous_fields.append(field_name)
        checked_fields.append(assessment)
        status = str(assessment.get("status") or "")
        if status == "conflicting":
            conflicting_fields.append(field_name)
            clarification_requests.append(
                {
                    "field": field_name,
                    "question": f"Resolve the conflicting values for {field_name}.",
                    "reason": "Multiple explicit values create more than one possible ARG.",
                }
            )
            rejection_reasons.append(f"Conflicting explicit constraints for field: {field_name}")
        elif status == "ambiguous":
            clarification_requests.append(
                {
                    "field": field_name,
                    "question": _clarification_question(field_name),
                    "reason": str(assessment.get("notes") or "The field value is structurally ambiguous."),
                }
            )
            rejection_reasons.append(f"Ambiguous explicit constraint for field: {field_name}")
        elif status == "present":
            accepted_constraints.extend(grouped_constraints[field_name])

    present_values = {
        field_name: _unique_constraint_values(grouped_constraints[field_name])[0]
        for field_name in _FIELD_NAMES
        if _unique_constraint_values(grouped_constraints[field_name])
    }

    estimand_value = _canonical_estimand(present_values.get("estimand", ""))
    estimand_policy = _ESTIMAND_POLICIES.get(estimand_value)
    required_fields = _required_fields_for_estimand(estimand_policy)

    missing_required_fields: List[str] = []
    for field_name in required_fields:
        field_assessment = next(item for item in checked_fields if str(item.get("field") or "") == field_name)
        if str(field_assessment.get("status") or "") == "missing":
            missing_required_fields.append(field_name)
            clarification_requests.append(
                {
                    "field": field_name,
                    "question": _clarification_question(field_name),
                    "reason": "This field is required to determine a unique ARG.",
                }
            )
            rejection_reasons.append(f"Missing required field: {field_name}")

    if conflicting_fields or ambiguous_fields:
        decision = "rejected"
        determinacy_status = "ambiguous_arg"
    elif missing_required_fields:
        decision = "rejected"
        determinacy_status = "no_arg"
    else:
        decision = "accepted"
        determinacy_status = "unique_arg"

    accepted_constraints_sorted = sorted(
        accepted_constraints,
        key=lambda row: (
            str(row.get("field") or ""),
            str(row.get("value") or ""),
            str(row.get("source") or ""),
            str(row.get("source_excerpt") or ""),
        ),
    )
    report: Dict[str, Any] = {
        "schema_version": "hypothesis_admissibility_report_v1",
        "hypothesis_id": str(intake.get("hypothesis_id") or ""),
        "repository_id": str(intake.get("repository_id") or ""),
        "decision": decision,
        "determinacy_status": determinacy_status,
        "checked_fields": checked_fields,
        "clarification_requests": clarification_requests,
        "accepted_constraints": accepted_constraints_sorted,
        "alternative_arg_candidates": _build_alternative_arg_candidates(conflicting_fields, grouped_constraints),
        "rejection_reasons": rejection_reasons,
        "provenance": {
            "evaluator_name": "hypothesis_admissibility_evaluator",
            "evaluator_version": "hypothesis_admissibility_v1",
            "source_hypothesis_sha256": str((intake.get("provenance") or {}).get("verbatim_hypothesis_text_sha256") or ""),
        },
    }
    if decision == "accepted":
        report["notes"] = "The explicit constraints determine exactly one supported ARG template."
    else:
        report["notes"] = "The hypothesis is not admissible until the listed clarification requests are resolved."
    validate_hypothesis_admissibility_report(report)
    return report


def validate_hypothesis_admissibility_report(payload: Dict[str, Any]) -> None:
    _validate_payload(
        payload=payload,
        schema_path=_HYPOTHESIS_ADMISSIBILITY_SCHEMA_PATH,
        label="hypothesis_admissibility_report_v1",
    )


def _constraint_map(accepted_constraints: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for constraint in accepted_constraints:
        field_name = str(constraint.get("field") or "")
        value = str(constraint.get("value") or "").strip()
        if field_name and value and field_name not in values:
            values[field_name] = value
    return values


def _data_port(*, name: str, data_type: str, description: str, entity: str | None = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "name": name,
        "data_type": data_type,
        "description": description,
    }
    if entity:
        payload["entity"] = entity
    return payload


def _provenance_field(*, name: str, description: str) -> Dict[str, str]:
    return {"name": name, "description": description}


def _constraint_input_port(field_name: str, value: str) -> Dict[str, Any]:
    return _data_port(
        name=f"{field_name}_spec",
        data_type="explicit_constraint",
        description=f"Explicit {field_name} constraint: {value}",
    )


def _token_set(value: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(value or "").lower()))


def _contains_any_token(value: Any, tokens: Sequence[str]) -> bool:
    observed = _token_set(value)
    normalized = str(value or "").lower()
    return any(str(token).lower() in observed or str(token).lower() in normalized for token in tokens)


def _predictor_measurement_modalities(constraint_values: Mapping[str, str]) -> List[str]:
    text = " ".join(
        [
            str(constraint_values.get("predictor") or ""),
            str(constraint_values.get("predictor_measurement") or ""),
            str(constraint_values.get("validation_requirement") or ""),
        ]
    )
    modalities: List[str] = []
    if _contains_any_token(
        text,
        (
            "rna",
            "mrna",
            "transcript",
            "transcriptomic",
            "expression",
            "gene",
            "molecular",
            "omics",
        ),
    ):
        modalities.append("molecular_expression")
    if _contains_any_token(
        text,
        (
            "wsi",
            "whole",
            "slide",
            "image",
            "pathology",
            "histology",
            "spatial",
            "aggregate",
            "lymphoid",
            "til",
        ),
    ):
        modalities.append("whole_slide_image")
    return sorted(dict.fromkeys(modalities))


def _outcome_measurement_modalities(constraint_values: Mapping[str, str]) -> List[str]:
    text = " ".join(
        [
            str(constraint_values.get("outcome") or ""),
            str(constraint_values.get("outcome_measurement") or ""),
            str(constraint_values.get("validation_requirement") or ""),
        ]
    )
    modalities: List[str] = []
    if _contains_any_token(text, ("clinical", "stage", "node", "nodal", "lymph", "positivity", "positive")):
        modalities.append("clinical")
    if _contains_any_token(text, ("survival", "overall", "os", "death", "deceased", "followup", "follow", "event")):
        modalities.append("survival")
    return sorted(dict.fromkeys(modalities))


def _measurement_modality_port(*, name: str, modality: str, description: str) -> Dict[str, Any]:
    return _data_port(
        name=f"measurement_modality_{_normalize_identifier_fragment(modality, default='modality')}_spec",
        data_type="explicit_constraint",
        description=f"Explicit measurement_modality constraint: {modality}. Role hint: {name}. {description}",
    )


def _build_predictive_effect_nodes(constraint_values: Mapping[str, str]) -> List[Dict[str, Any]]:
    cohort_inputs = [_constraint_input_port("cohort", constraint_values["cohort"])]
    for optional_field in ("population", "condition", "inclusion_rule", "exclusion_rule"):
        if optional_field in constraint_values:
            cohort_inputs.append(_constraint_input_port(optional_field, constraint_values[optional_field]))

    nodes: List[Dict[str, Any]] = [
        {
            "node_id": "cohort_definition",
            "node_type": "cohort_definition",
            "required": True,
            "description": f"Define the admissible cohort as {constraint_values['cohort']}.",
            "inputs": cohort_inputs,
            "outputs": [
                _data_port(
                    name="cohort_id",
                    entity="cohort",
                    data_type="cohort_handle",
                    description="Identifiers for the explicit analysis cohort.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="cohort_source", description="Source artifact for the cohort definition."),
                _provenance_field(name="cohort_rule_version", description="Deterministic cohort rule version."),
            ],
        },
        {
            "node_id": "treated_exposure_definition",
            "node_type": "treated_exposure_definition",
            "required": True,
            "description": (
                f"Define the treated exposure episode as {constraint_values['exposure']} "
                f"using time anchor {constraint_values['time_anchor']}."
            ),
            "inputs": [
                _data_port(
                    name="cohort_id",
                    entity="cohort",
                    data_type="cohort_handle",
                    description="Cohort identifiers passed from the explicit cohort definition.",
                ),
                _constraint_input_port("exposure", constraint_values["exposure"]),
                _constraint_input_port("time_anchor", constraint_values["time_anchor"]),
            ],
            "outputs": [
                _data_port(
                    name="treated_exposure_episode_id",
                    entity="episode",
                    data_type="episode_handle",
                    description="Treatment episodes that satisfy the explicit ICI exposure definition.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="treated_exposure_source", description="Source artifact for treated exposure episodes."),
                _provenance_field(name="treated_exposure_rule_version", description="Deterministic treated exposure rule version."),
            ],
        },
        {
            "node_id": "comparator_exposure_definition",
            "node_type": "comparator_exposure_definition",
            "required": True,
            "description": (
                f"Define the explicit comparator episode as {constraint_values['comparator']} "
                f"using time anchor {constraint_values['time_anchor']}."
            ),
            "inputs": [
                _data_port(
                    name="cohort_id",
                    entity="cohort",
                    data_type="cohort_handle",
                    description="Cohort identifiers passed from the explicit cohort definition.",
                ),
                _constraint_input_port("comparator", constraint_values["comparator"]),
                _constraint_input_port("time_anchor", constraint_values["time_anchor"]),
            ],
            "outputs": [
                _data_port(
                    name="comparator_exposure_episode_id",
                    entity="episode",
                    data_type="episode_handle",
                    description="Comparator treatment episodes required by the predictive-effect estimand.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="comparator_source", description="Source artifact for comparator exposure episodes."),
                _provenance_field(name="comparator_rule_version", description="Deterministic comparator exposure rule version."),
            ],
        },
        {
            "node_id": "raw_predictor_measurement",
            "node_type": "raw_predictor_measurement",
            "required": True,
            "description": (
                f"Collect raw predictor measurements for {constraint_values['predictor']} "
                f"using {constraint_values['predictor_measurement']}."
            ),
            "inputs": [
                _data_port(
                    name="cohort_id",
                    entity="cohort",
                    data_type="cohort_handle",
                    description="Cohort identifiers that bound predictor measurement.",
                ),
                _constraint_input_port("predictor", constraint_values["predictor"]),
                _constraint_input_port("predictor_measurement", constraint_values["predictor_measurement"]),
            ],
            "outputs": [
                _data_port(
                    name="predictor_measurement_record",
                    entity="predictor",
                    data_type="measurement_record_set",
                    description="Raw biomarker measurement records before temporal alignment.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="predictor_source", description="Source artifact for raw predictor measurements."),
                _provenance_field(name="predictor_rule_version", description="Deterministic raw predictor extraction rule."),
            ],
        },
        {
            "node_id": "pretreatment_predictor_alignment",
            "node_type": "pretreatment_predictor_alignment",
            "required": True,
            "description": (
                f"Align raw {constraint_values['predictor']} measurements to the explicit time anchor "
                f"so the analysis uses only pretreatment predictor values."
            ),
            "inputs": [
                _data_port(
                    name="predictor_measurement_record",
                    entity="predictor",
                    data_type="measurement_record_set",
                    description="Raw predictor measurement records awaiting temporal alignment.",
                ),
                _data_port(
                    name="treated_exposure_episode_id",
                    entity="episode",
                    data_type="episode_handle",
                    description="Treated exposure episodes that define the pretreatment anchor.",
                ),
                _constraint_input_port("time_anchor", constraint_values["time_anchor"]),
            ],
            "outputs": [
                _data_port(
                    name="predictor_value",
                    entity="predictor",
                    data_type="measurement_vector",
                    description="Pretreatment predictor values aligned to treated exposure start.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="predictor_alignment_rule_version", description="Deterministic pretreatment alignment rule."),
                _provenance_field(name="predictor_alignment_source", description="Source artifact that links predictor timing to treatment timing."),
            ],
        },
        {
            "node_id": "treated_outcome_measurement",
            "node_type": "treated_outcome_measurement",
            "required": True,
            "description": (
                f"Collect post-treatment outcome observations for the treated arm using "
                f"{constraint_values['outcome_measurement']}."
            ),
            "inputs": [
                _data_port(
                    name="cohort_id",
                    entity="cohort",
                    data_type="cohort_handle",
                    description="Cohort identifiers that bound treated-arm outcome measurement.",
                ),
                _data_port(
                    name="treated_exposure_episode_id",
                    entity="episode",
                    data_type="episode_handle",
                    description="Treated exposure episodes that define the follow-up anchor.",
                ),
                _constraint_input_port("outcome", constraint_values["outcome"]),
                _constraint_input_port("outcome_measurement", constraint_values["outcome_measurement"]),
                _constraint_input_port("time_anchor", constraint_values["time_anchor"]),
            ],
            "outputs": [
                _data_port(
                    name="treated_outcome_observation",
                    entity="outcome",
                    data_type="outcome_observation_set",
                    description="Raw post-treatment outcome observations for the treated arm.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="treated_outcome_source", description="Source artifact for treated-arm outcome observations."),
                _provenance_field(name="treated_outcome_rule_version", description="Deterministic treated-arm outcome extraction rule."),
            ],
        },
        {
            "node_id": "treated_response_label",
            "node_type": "treated_response_label",
            "required": True,
            "description": (
                f"Turn treated-arm outcome observations into the explicit response variable "
                f"{constraint_values['outcome']}."
            ),
            "inputs": [
                _data_port(
                    name="treated_outcome_observation",
                    entity="outcome",
                    data_type="outcome_observation_set",
                    description="Treated-arm outcome observations awaiting response labeling.",
                ),
                _constraint_input_port("outcome_measurement", constraint_values["outcome_measurement"]),
            ],
            "outputs": [
                _data_port(
                    name="treated_response_value",
                    entity="outcome",
                    data_type="measurement_vector",
                    description="Final treated-arm response labels used by the analysis.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="treated_response_source", description="Source artifact for treated-arm response labels."),
                _provenance_field(name="treated_response_rule_version", description="Deterministic treated-arm response labeling rule."),
            ],
        },
        {
            "node_id": "comparator_outcome_measurement",
            "node_type": "comparator_outcome_measurement",
            "required": True,
            "description": (
                f"Collect post-treatment outcome observations for the comparator arm using "
                f"{constraint_values['outcome_measurement']}."
            ),
            "inputs": [
                _data_port(
                    name="cohort_id",
                    entity="cohort",
                    data_type="cohort_handle",
                    description="Cohort identifiers that bound comparator-arm outcome measurement.",
                ),
                _data_port(
                    name="comparator_exposure_episode_id",
                    entity="episode",
                    data_type="episode_handle",
                    description="Comparator exposure episodes that define the follow-up anchor.",
                ),
                _constraint_input_port("outcome", constraint_values["outcome"]),
                _constraint_input_port("outcome_measurement", constraint_values["outcome_measurement"]),
                _constraint_input_port("time_anchor", constraint_values["time_anchor"]),
            ],
            "outputs": [
                _data_port(
                    name="comparator_outcome_observation",
                    entity="outcome",
                    data_type="outcome_observation_set",
                    description="Raw post-treatment outcome observations for the comparator arm.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="comparator_outcome_source", description="Source artifact for comparator-arm outcome observations."),
                _provenance_field(name="comparator_outcome_rule_version", description="Deterministic comparator-arm outcome extraction rule."),
            ],
        },
        {
            "node_id": "comparator_response_label",
            "node_type": "comparator_response_label",
            "required": True,
            "description": (
                f"Turn comparator-arm outcome observations into the explicit response variable "
                f"{constraint_values['outcome']}."
            ),
            "inputs": [
                _data_port(
                    name="comparator_outcome_observation",
                    entity="outcome",
                    data_type="outcome_observation_set",
                    description="Comparator-arm outcome observations awaiting response labeling.",
                ),
                _constraint_input_port("outcome_measurement", constraint_values["outcome_measurement"]),
            ],
            "outputs": [
                _data_port(
                    name="comparator_response_value",
                    entity="outcome",
                    data_type="measurement_vector",
                    description="Final comparator-arm response labels used by the analysis.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="comparator_response_source", description="Source artifact for comparator-arm response labels."),
                _provenance_field(name="comparator_response_rule_version", description="Deterministic comparator-arm response labeling rule."),
            ],
        },
        {
            "node_id": "validation_definition",
            "node_type": "validation_definition",
            "required": True,
            "description": f"Fix validation requirement as {constraint_values['validation_requirement']}.",
            "inputs": [
                _constraint_input_port("validation_requirement", constraint_values["validation_requirement"]),
            ],
            "outputs": [
                _data_port(
                    name="validation_plan",
                    data_type="validation_spec",
                    description="Explicit validation requirement carried into the analysis objective.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="validation_source", description="Source artifact for the validation rule."),
            ],
        },
    ]

    if "adjustment_set" in constraint_values:
        nodes.append(
            {
                "node_id": "adjustment_set_definition",
                "node_type": "adjustment_set_definition",
                "required": True,
                "description": f"Fix the explicit adjustment set as {constraint_values['adjustment_set']}.",
                "inputs": [_constraint_input_port("adjustment_set", constraint_values["adjustment_set"])],
                "outputs": [
                    _data_port(
                        name="adjustment_variables",
                        data_type="covariate_set",
                        description="Explicit covariates that must be carried into the final analysis node.",
                    )
                ],
                "provenance_requirements": [
                    _provenance_field(name="adjustment_source", description="Source artifact for the adjustment set."),
                ],
            }
        )

    analysis_inputs = [
        _data_port(
            name="cohort_id",
            entity="cohort",
            data_type="cohort_handle",
            description="Final admitted cohort for the analysis.",
        ),
        _data_port(
            name="treated_exposure_episode_id",
            entity="episode",
            data_type="episode_handle",
            description="Treated exposure episodes used as the analysis anchor.",
        ),
        _data_port(
            name="comparator_exposure_episode_id",
            entity="episode",
            data_type="episode_handle",
            description="Comparator exposure episodes required by the predictive-effect estimand.",
        ),
        _data_port(
            name="predictor_value",
            entity="predictor",
            data_type="measurement_vector",
            description="Pretreatment predictor values required by the explicit hypothesis.",
        ),
        _data_port(
            name="treated_response_value",
            entity="outcome",
            data_type="measurement_vector",
            description="Treated-arm response labels required by the predictive-effect analysis.",
        ),
        _data_port(
            name="comparator_response_value",
            entity="outcome",
            data_type="measurement_vector",
            description="Comparator-arm response labels required by the predictive-effect analysis.",
        ),
        _constraint_input_port("estimand", constraint_values["estimand"]),
        _data_port(
            name="validation_plan",
            data_type="validation_spec",
            description="Validation requirement that constrains the analysis output.",
        ),
    ]
    if "adjustment_set" in constraint_values:
        analysis_inputs.append(
            _data_port(
                name="adjustment_variables",
                data_type="covariate_set",
                description="Explicit adjustment variables for the final analysis objective.",
            )
        )

    nodes.append(
        {
            "node_id": "analysis_objective",
            "node_type": "analysis_objective",
            "required": True,
            "description": _ESTIMAND_POLICIES["predictive_effect"]["objective"],
            "inputs": analysis_inputs,
            "outputs": [
                _data_port(
                    name="analysis_target",
                    data_type="analysis_spec",
                    description="The explicit predictive-effect analysis target implied by the admissible hypothesis.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="analysis_spec_source", description="Source artifact for the analysis specification."),
                _provenance_field(name="analysis_spec_version", description="Deterministic analysis specification version."),
            ],
        }
    )
    return nodes


def _build_predictive_effect_edges(constraint_values: Mapping[str, str]) -> List[Dict[str, Any]]:
    edges: List[Dict[str, Any]] = [
        {
            "edge_id": "cohort_to_treated_exposure",
            "source_node_id": "cohort_definition",
            "target_node_id": "treated_exposure_definition",
            "relation": "filters",
            "required": True,
            "description": "The explicit cohort filters the treated exposure episodes considered by the analysis.",
            "join_requirements": [
                {"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}
            ],
        },
        {
            "edge_id": "cohort_to_comparator_exposure",
            "source_node_id": "cohort_definition",
            "target_node_id": "comparator_exposure_definition",
            "relation": "filters",
            "required": True,
            "description": "The explicit cohort filters the comparator exposure episodes considered by the analysis.",
            "join_requirements": [
                {"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}
            ],
        },
        {
            "edge_id": "cohort_to_raw_predictor",
            "source_node_id": "cohort_definition",
            "target_node_id": "raw_predictor_measurement",
            "relation": "depends_on",
            "required": True,
            "description": "Raw predictor collection is restricted to the explicit cohort.",
            "join_requirements": [
                {"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}
            ],
        },
        {
            "edge_id": "raw_predictor_to_alignment",
            "source_node_id": "raw_predictor_measurement",
            "target_node_id": "pretreatment_predictor_alignment",
            "relation": "depends_on",
            "required": True,
            "description": "Pretreatment alignment depends on the raw predictor measurement records.",
            "join_requirements": [
                {
                    "left_field": "predictor_measurement_record",
                    "right_field": "predictor_measurement_record",
                    "requirement_kind": "exact_key",
                }
            ],
        },
        {
            "edge_id": "treated_exposure_to_alignment",
            "source_node_id": "treated_exposure_definition",
            "target_node_id": "pretreatment_predictor_alignment",
            "relation": "aligns",
            "required": True,
            "description": "Pretreatment alignment uses the treated exposure episode as the temporal anchor.",
            "join_requirements": [
                {
                    "left_field": "treated_exposure_episode_id",
                    "right_field": "treated_exposure_episode_id",
                    "requirement_kind": "episode_link",
                }
            ],
        },
        {
            "edge_id": "cohort_to_treated_outcome",
            "source_node_id": "cohort_definition",
            "target_node_id": "treated_outcome_measurement",
            "relation": "depends_on",
            "required": True,
            "description": "Treated-arm outcome measurement is restricted to the explicit cohort.",
            "join_requirements": [
                {"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}
            ],
        },
        {
            "edge_id": "treated_exposure_to_treated_outcome",
            "source_node_id": "treated_exposure_definition",
            "target_node_id": "treated_outcome_measurement",
            "relation": "aligns",
            "required": True,
            "description": "Treated-arm outcome observations must align to the treated exposure episode and time anchor.",
            "join_requirements": [
                {
                    "left_field": "treated_exposure_episode_id",
                    "right_field": "treated_exposure_episode_id",
                    "requirement_kind": "episode_link",
                }
            ],
        },
        {
            "edge_id": "treated_outcome_to_response_label",
            "source_node_id": "treated_outcome_measurement",
            "target_node_id": "treated_response_label",
            "relation": "derives",
            "required": True,
            "description": "The treated-arm response label is derived from the treated-arm outcome observations.",
            "join_requirements": [
                {
                    "left_field": "treated_outcome_observation",
                    "right_field": "treated_outcome_observation",
                    "requirement_kind": "exact_key",
                }
            ],
        },
        {
            "edge_id": "cohort_to_comparator_outcome",
            "source_node_id": "cohort_definition",
            "target_node_id": "comparator_outcome_measurement",
            "relation": "depends_on",
            "required": True,
            "description": "Comparator-arm outcome measurement is restricted to the explicit cohort.",
            "join_requirements": [
                {"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}
            ],
        },
        {
            "edge_id": "comparator_exposure_to_comparator_outcome",
            "source_node_id": "comparator_exposure_definition",
            "target_node_id": "comparator_outcome_measurement",
            "relation": "aligns",
            "required": True,
            "description": "Comparator-arm outcome observations must align to the comparator exposure episode and time anchor.",
            "join_requirements": [
                {
                    "left_field": "comparator_exposure_episode_id",
                    "right_field": "comparator_exposure_episode_id",
                    "requirement_kind": "episode_link",
                }
            ],
        },
        {
            "edge_id": "comparator_outcome_to_response_label",
            "source_node_id": "comparator_outcome_measurement",
            "target_node_id": "comparator_response_label",
            "relation": "derives",
            "required": True,
            "description": "The comparator-arm response label is derived from the comparator-arm outcome observations.",
            "join_requirements": [
                {
                    "left_field": "comparator_outcome_observation",
                    "right_field": "comparator_outcome_observation",
                    "requirement_kind": "exact_key",
                }
            ],
        },
        {
            "edge_id": "cohort_to_analysis",
            "source_node_id": "cohort_definition",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis uses the explicit cohort.",
            "join_requirements": [
                {"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}
            ],
        },
        {
            "edge_id": "treated_exposure_to_analysis",
            "source_node_id": "treated_exposure_definition",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis uses the explicit treated exposure definition.",
            "join_requirements": [
                {
                    "left_field": "treated_exposure_episode_id",
                    "right_field": "treated_exposure_episode_id",
                    "requirement_kind": "episode_link",
                }
            ],
        },
        {
            "edge_id": "comparator_exposure_to_analysis",
            "source_node_id": "comparator_exposure_definition",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis uses the explicit comparator exposure definition.",
            "join_requirements": [
                {
                    "left_field": "comparator_exposure_episode_id",
                    "right_field": "comparator_exposure_episode_id",
                    "requirement_kind": "episode_link",
                }
            ],
        },
        {
            "edge_id": "predictor_alignment_to_analysis",
            "source_node_id": "pretreatment_predictor_alignment",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis uses the pretreatment-aligned predictor values.",
            "join_requirements": [
                {
                    "left_field": "predictor_value",
                    "right_field": "predictor_value",
                    "requirement_kind": "exact_key",
                }
            ],
        },
        {
            "edge_id": "treated_response_to_analysis",
            "source_node_id": "treated_response_label",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis uses the treated-arm response labels.",
            "join_requirements": [
                {
                    "left_field": "treated_response_value",
                    "right_field": "treated_response_value",
                    "requirement_kind": "exact_key",
                }
            ],
        },
        {
            "edge_id": "comparator_response_to_analysis",
            "source_node_id": "comparator_response_label",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis uses the comparator-arm response labels.",
            "join_requirements": [
                {
                    "left_field": "comparator_response_value",
                    "right_field": "comparator_response_value",
                    "requirement_kind": "exact_key",
                }
            ],
        },
        {
            "edge_id": "validation_to_analysis",
            "source_node_id": "validation_definition",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis must satisfy the explicit validation requirement.",
            "join_requirements": [
                {
                    "left_field": "validation_plan",
                    "right_field": "validation_plan",
                    "requirement_kind": "exact_key",
                }
            ],
        },
    ]
    if "adjustment_set" in constraint_values:
        edges.append(
            {
                "edge_id": "adjustment_to_analysis",
                "source_node_id": "adjustment_set_definition",
                "target_node_id": "analysis_objective",
                "relation": "depends_on",
                "required": True,
                "description": "The final analysis uses the explicit adjustment set.",
                "join_requirements": [
                    {
                        "left_field": "adjustment_variables",
                        "right_field": "adjustment_variables",
                        "requirement_kind": "exact_key",
                    }
                ],
            }
        )
    return edges


def _build_association_nodes(constraint_values: Mapping[str, str]) -> List[Dict[str, Any]]:
    cohort_inputs = [_constraint_input_port("cohort", constraint_values["cohort"])]
    for optional_field in ("population", "condition", "inclusion_rule", "exclusion_rule"):
        if optional_field in constraint_values:
            cohort_inputs.append(_constraint_input_port(optional_field, constraint_values[optional_field]))
    has_exposure = "exposure" in constraint_values
    predictor_modalities = _predictor_measurement_modalities(constraint_values)
    outcome_modalities = _outcome_measurement_modalities(constraint_values)
    needs_patient_id = bool(predictor_modalities or outcome_modalities)
    measurement_needs_patient_id = bool(has_exposure or needs_patient_id)
    cohort_outputs = [
        _data_port(
            name="cohort_id",
            entity="cohort",
            data_type="cohort_handle",
            description="Identifiers for the explicit analysis cohort.",
        )
    ]
    if needs_patient_id and not has_exposure:
        cohort_outputs.append(
            _data_port(
                name="patient_id",
                entity="patient",
                data_type="identifier_set",
                description="Patient identifiers for joining multimodal cohort, predictor, and outcome evidence.",
            )
        )
    nodes: List[Dict[str, Any]] = [
        {
            "node_id": "cohort_definition",
            "node_type": "cohort_definition",
            "required": True,
            "description": f"Define the admissible cohort as {constraint_values['cohort']}.",
            "inputs": cohort_inputs,
            "outputs": cohort_outputs,
            "provenance_requirements": [
                _provenance_field(name="cohort_source", description="Source artifact for the cohort definition."),
                _provenance_field(name="cohort_rule_version", description="Deterministic cohort rule version."),
            ],
        },
    ]

    def predictor_inputs() -> List[Dict[str, Any]]:
        inputs = [
            _data_port(
                name="cohort_id",
                entity="cohort",
                data_type="cohort_handle",
                description="Cohort identifiers that bound predictor measurement.",
            ),
            _constraint_input_port("predictor", constraint_values["predictor"]),
            _constraint_input_port("predictor_measurement", constraint_values["predictor_measurement"]),
            _constraint_input_port("time_anchor", constraint_values["time_anchor"]),
        ]
        if "population" in constraint_values:
            inputs.insert(1, _constraint_input_port("population", constraint_values["population"]))
        if measurement_needs_patient_id:
            inputs.insert(
                1,
                _data_port(
                    name="patient_id",
                    entity="patient",
                    data_type="identifier_set",
                    description="Patient identifiers used to join predictor evidence to the cohort.",
                ),
            )
        return inputs

    def outcome_inputs() -> List[Dict[str, Any]]:
        inputs = [
            _data_port(
                name="cohort_id",
                entity="cohort",
                data_type="cohort_handle",
                description="Cohort identifiers that bound outcome measurement.",
            ),
            _constraint_input_port("outcome", constraint_values["outcome"]),
            _constraint_input_port("outcome_measurement", constraint_values["outcome_measurement"]),
            _constraint_input_port("time_anchor", constraint_values["time_anchor"]),
        ]
        if "population" in constraint_values:
            inputs.insert(1, _constraint_input_port("population", constraint_values["population"]))
        if measurement_needs_patient_id:
            inputs.insert(
                1,
                _data_port(
                    name="patient_id",
                    entity="patient",
                    data_type="identifier_set",
                    description="Patient identifiers used to join outcome evidence to the cohort.",
                ),
            )
        return inputs

    if predictor_modalities:
        if "molecular_expression" in predictor_modalities:
            nodes.append(
                {
                    "node_id": "molecular_predictor_measurement",
                    "node_type": "molecular_predictor_measurement",
                    "required": True,
                    "description": (
                        f"Measure molecular predictor {constraint_values['predictor']} using "
                        f"{constraint_values['predictor_measurement']}."
                    ),
                    "inputs": [
                        *predictor_inputs(),
                        _measurement_modality_port(
                            name="molecular_expression_modality",
                            modality="molecular_expression",
                            description="Predictor measurement requires molecular expression evidence.",
                        ),
                    ],
                    "outputs": [
                        _data_port(
                            name="molecular_expression_value",
                            entity="predictor",
                            data_type="measurement_vector",
                            description="Molecular expression values for the predictor.",
                        )
                    ],
                    "provenance_requirements": [
                        _provenance_field(
                            name="molecular_predictor_source",
                            description="Source artifact for molecular predictor values.",
                        ),
                        _provenance_field(
                            name="molecular_predictor_rule_version",
                            description="Deterministic molecular predictor measurement rule.",
                        ),
                    ],
                }
            )
        if "whole_slide_image" in predictor_modalities:
            nodes.append(
                {
                    "node_id": "image_predictor_measurement",
                    "node_type": "image_predictor_measurement",
                    "required": True,
                    "description": (
                        f"Measure image-derived predictor features for {constraint_values['predictor']} using "
                        f"{constraint_values['predictor_measurement']}."
                    ),
                    "inputs": [
                        *predictor_inputs(),
                        _data_port(
                            name="whole_slide_image",
                            entity="slide",
                            data_type="image_artifact",
                            description="Whole-slide pathology image artifact used to derive image predictor features.",
                        ),
                        _data_port(
                            name="slide_id",
                            entity="slide",
                            data_type="identifier",
                            description="Slide identifier used to join WSI-derived features to patient-level data.",
                        ),
                        _measurement_modality_port(
                            name="whole_slide_image_modality",
                            modality="whole_slide_image",
                            description="Predictor measurement requires whole-slide image evidence.",
                        ),
                    ],
                    "outputs": [
                        _data_port(
                            name="image_derived_feature",
                            entity="predictor",
                            data_type="measurement_vector",
                            description="Image-derived predictor feature values from whole-slide pathology images.",
                        )
                    ],
                    "provenance_requirements": [
                        _provenance_field(
                            name="image_predictor_source",
                            description="Source artifact for WSI image predictor features.",
                        ),
                        _provenance_field(
                            name="image_predictor_rule_version",
                            description="Deterministic image predictor measurement rule.",
                        ),
                    ],
                }
            )
    else:
        nodes.append(
            {
                "node_id": "predictor_measurement",
                "node_type": "predictor_measurement",
                "required": True,
                "description": (
                    f"Measure predictor {constraint_values['predictor']} using "
                    f"{constraint_values['predictor_measurement']}."
                ),
                "inputs": predictor_inputs(),
                "outputs": [
                    _data_port(
                        name="predictor_value",
                        entity="predictor",
                        data_type="measurement_vector",
                        description=(
                            "Predictor measurements aligned to the explicit analysis population and time anchor."
                        ),
                    )
                ],
                "provenance_requirements": [
                    _provenance_field(name="predictor_source", description="Source artifact for predictor values."),
                    _provenance_field(name="predictor_rule_version", description="Deterministic predictor measurement rule."),
                ],
            }
        )

    if outcome_modalities:
        if "clinical" in outcome_modalities:
            clinical_outputs = [
                _data_port(
                    name="clinical_outcome_value",
                    entity="outcome",
                    data_type="measurement_vector",
                    description="Clinical endpoint values required by the hypothesis.",
                )
            ]
            if _contains_any_token(
                " ".join([constraint_values.get("outcome", ""), constraint_values.get("outcome_measurement", "")]),
                ("node", "nodal", "lymph"),
            ):
                clinical_outputs.append(
                    _data_port(
                        name="lymph_node_status",
                        entity="outcome",
                        data_type="measurement_vector",
                        description="Lymph-node status values required by the clinical outcome measurement.",
                    )
                )
            nodes.append(
                {
                    "node_id": "clinical_outcome_measurement",
                    "node_type": "clinical_outcome_measurement",
                    "required": True,
                    "description": (
                        f"Measure clinical outcome {constraint_values['outcome']} using "
                        f"{constraint_values['outcome_measurement']}."
                    ),
                    "inputs": [
                        *outcome_inputs(),
                        _measurement_modality_port(
                            name="clinical_outcome_modality",
                            modality="clinical",
                            description="Outcome measurement requires clinical endpoint evidence.",
                        ),
                    ],
                    "outputs": clinical_outputs,
                    "provenance_requirements": [
                        _provenance_field(
                            name="clinical_outcome_source",
                            description="Source artifact for clinical outcome values.",
                        ),
                        _provenance_field(
                            name="clinical_outcome_rule_version",
                            description="Deterministic clinical outcome measurement rule.",
                        ),
                    ],
                }
            )
        if "survival" in outcome_modalities:
            nodes.append(
                {
                    "node_id": "survival_outcome_measurement",
                    "node_type": "survival_outcome_measurement",
                    "required": True,
                    "description": (
                        f"Measure survival outcome {constraint_values['outcome']} using "
                        f"{constraint_values['outcome_measurement']}."
                    ),
                    "inputs": [
                        *outcome_inputs(),
                        _measurement_modality_port(
                            name="survival_outcome_modality",
                            modality="survival",
                            description="Outcome measurement requires survival endpoint evidence.",
                        ),
                    ],
                    "outputs": [
                        _data_port(
                            name="survival_time",
                            entity="outcome",
                            data_type="duration_vector",
                            description="Survival follow-up time required by the outcome measurement.",
                        ),
                        _data_port(
                            name="survival_event",
                            entity="outcome",
                            data_type="event_vector",
                            description="Survival event indicator required by the outcome measurement.",
                        ),
                    ],
                    "provenance_requirements": [
                        _provenance_field(
                            name="survival_outcome_source",
                            description="Source artifact for survival outcome values.",
                        ),
                        _provenance_field(
                            name="survival_outcome_rule_version",
                            description="Deterministic survival outcome measurement rule.",
                        ),
                    ],
                }
            )
    else:
        nodes.append(
            {
                "node_id": "outcome_measurement",
                "node_type": "outcome_measurement",
                "required": True,
                "description": (
                    f"Measure outcome {constraint_values['outcome']} using "
                    f"{constraint_values['outcome_measurement']}."
                ),
                "inputs": outcome_inputs(),
                "outputs": [
                    _data_port(
                        name="outcome_value",
                        entity="outcome",
                        data_type="measurement_vector",
                        description=(
                            "Outcome measurements aligned to the explicit analysis population and time anchor."
                        ),
                    )
                ],
                "provenance_requirements": [
                    _provenance_field(name="outcome_source", description="Source artifact for outcome values."),
                    _provenance_field(name="outcome_rule_version", description="Deterministic outcome measurement rule."),
                ],
            }
        )

    nodes.append(
        {
            "node_id": "validation_definition",
            "node_type": "validation_definition",
            "required": True,
            "description": f"Fix validation requirement as {constraint_values['validation_requirement']}.",
            "inputs": [
                _constraint_input_port("validation_requirement", constraint_values["validation_requirement"]),
            ],
            "outputs": [
                _data_port(
                    name="validation_plan",
                    data_type="validation_spec",
                    description="Explicit validation requirement carried into the analysis objective.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="validation_source", description="Source artifact for the validation rule."),
            ],
        },
    )

    if "adjustment_set" in constraint_values:
        nodes.append(
            {
                "node_id": "adjustment_set_definition",
                "node_type": "adjustment_set_definition",
                "required": True,
                "description": f"Fix the explicit adjustment set as {constraint_values['adjustment_set']}.",
                "inputs": [_constraint_input_port("adjustment_set", constraint_values["adjustment_set"])],
                "outputs": [
                    _data_port(
                        name="adjustment_variables",
                        data_type="covariate_set",
                        description="Explicit covariates that must be carried into the final analysis node.",
                    )
                ],
                "provenance_requirements": [
                    _provenance_field(name="adjustment_source", description="Source artifact for the adjustment set."),
                ],
            }
        )

    if has_exposure:
        nodes.insert(
            1,
            {
                "node_id": "exposure_definition",
                "node_type": "exposure_definition",
                "required": True,
                "description": f"Define the exposed patient set as {constraint_values['exposure']}.",
                "inputs": [
                    _data_port(
                        name="cohort_id",
                        entity="cohort",
                        data_type="cohort_handle",
                        description="Cohort identifiers passed from the explicit cohort definition.",
                    ),
                    _constraint_input_port("exposure", constraint_values["exposure"]),
                    _constraint_input_port("time_anchor", constraint_values["time_anchor"]),
                ],
                "outputs": [
                    _data_port(
                        name="patient_id",
                        entity="patient",
                        data_type="identifier_set",
                        description="Patient identifiers satisfying the explicit exposure definition.",
                    )
                ],
                "provenance_requirements": [
                    _provenance_field(name="exposure_source", description="Source artifact for the exposure definition."),
                    _provenance_field(name="exposure_rule_version", description="Deterministic exposure rule version."),
                ],
            },
        )

    analysis_inputs = [
        _data_port(
            name="cohort_id",
            entity="cohort",
            data_type="cohort_handle",
            description="Final admitted cohort for the analysis.",
        ),
        _constraint_input_port("estimand", constraint_values["estimand"]),
        _data_port(
            name="validation_plan",
            data_type="validation_spec",
            description="Validation requirement that constrains the analysis output.",
        ),
    ]
    if not predictor_modalities:
        analysis_inputs.insert(
            1,
            _data_port(
                name="predictor_value",
                entity="predictor",
                data_type="measurement_vector",
                description="Predictor values required by the explicit hypothesis.",
            ),
        )
    if not outcome_modalities:
        insert_index = 2 if not predictor_modalities else 1
        analysis_inputs.insert(
            insert_index,
            _data_port(
                name="outcome_value",
                entity="outcome",
                data_type="measurement_vector",
                description="Outcome values required by the explicit hypothesis.",
            ),
        )
    if "adjustment_set" in constraint_values:
        analysis_inputs.append(
            _data_port(
                name="adjustment_variables",
                data_type="covariate_set",
                description="Explicit adjustment variables for the final analysis objective.",
            )
        )

    if needs_patient_id and not has_exposure:
        analysis_inputs.insert(
            1,
            _data_port(
                name="patient_id",
                entity="patient",
                data_type="identifier_set",
                description="Patient identifiers used to join multimodal predictor and outcome evidence.",
            ),
        )
    if "molecular_expression" in predictor_modalities:
        analysis_inputs.append(
            _data_port(
                name="molecular_expression_value",
                entity="predictor",
                data_type="measurement_vector",
                description="Molecular expression predictor values available to the final analysis.",
            )
        )
    if "whole_slide_image" in predictor_modalities:
        analysis_inputs.append(
            _data_port(
                name="image_derived_feature",
                entity="predictor",
                data_type="measurement_vector",
                description="WSI-derived predictor features available to the final analysis.",
            )
        )
    if "clinical" in outcome_modalities:
        analysis_inputs.append(
            _data_port(
                name="clinical_outcome_value",
                entity="outcome",
                data_type="measurement_vector",
                description="Clinical endpoint values available to the final analysis.",
            )
        )
    if "survival" in outcome_modalities:
        analysis_inputs.extend(
            [
                _data_port(
                    name="survival_time",
                    entity="outcome",
                    data_type="duration_vector",
                    description="Survival time available to the final analysis.",
                ),
                _data_port(
                    name="survival_event",
                    entity="outcome",
                    data_type="event_vector",
                    description="Survival event indicator available to the final analysis.",
                ),
            ]
        )

    if has_exposure:
        analysis_inputs.insert(
            1,
            _data_port(
                name="patient_id",
                entity="patient",
                data_type="identifier_set",
                description="Exposed patient identifiers used for the analysis.",
            ),
        )

    nodes.append(
        {
            "node_id": "analysis_objective",
            "node_type": "analysis_objective",
            "required": True,
            "description": _ESTIMAND_POLICIES["association"]["objective"],
            "inputs": analysis_inputs,
            "outputs": [
                _data_port(
                    name="analysis_target",
                    data_type="analysis_spec",
                    description="The explicit analysis target implied by the admissible hypothesis.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="analysis_spec_source", description="Source artifact for the analysis specification."),
                _provenance_field(name="analysis_spec_version", description="Deterministic analysis specification version."),
            ],
        }
    )
    return nodes


def _build_nonpredictive_nodes(constraint_values: Mapping[str, str]) -> List[Dict[str, Any]]:

    cohort_inputs = [_constraint_input_port("cohort", constraint_values["cohort"])]
    for optional_field in ("population", "condition", "inclusion_rule", "exclusion_rule"):
        if optional_field in constraint_values:
            cohort_inputs.append(_constraint_input_port(optional_field, constraint_values[optional_field]))
    nodes: List[Dict[str, Any]] = [
        {
            "node_id": "cohort_definition",
            "node_type": "cohort_definition",
            "required": True,
            "description": f"Define the admissible cohort as {constraint_values['cohort']}.",
            "inputs": cohort_inputs,
            "outputs": [
                _data_port(
                    name="cohort_id",
                    entity="cohort",
                    data_type="cohort_handle",
                    description="Identifiers for the explicit analysis cohort.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="cohort_source", description="Source artifact for the cohort definition."),
                _provenance_field(name="cohort_rule_version", description="Deterministic cohort rule version."),
            ],
        },
        {
            "node_id": "exposure_definition",
            "node_type": "exposure_definition",
            "required": True,
            "description": f"Define the exposure episode as {constraint_values['exposure']}.",
            "inputs": [
                _data_port(
                    name="cohort_id",
                    entity="cohort",
                    data_type="cohort_handle",
                    description="Cohort identifiers passed from the explicit cohort definition.",
                ),
                _constraint_input_port("exposure", constraint_values["exposure"]),
                _constraint_input_port("time_anchor", constraint_values["time_anchor"]),
            ],
            "outputs": [
                _data_port(
                    name="exposure_episode_id",
                    entity="episode",
                    data_type="episode_handle",
                    description="Exposure episodes that satisfy the explicit treatment definition.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="exposure_source", description="Source artifact for the exposure definition."),
                _provenance_field(name="exposure_rule_version", description="Deterministic exposure rule version."),
            ],
        },
        {
            "node_id": "predictor_measurement",
            "node_type": "predictor_measurement",
            "required": True,
            "description": (
                f"Measure predictor {constraint_values['predictor']} using "
                f"{constraint_values['predictor_measurement']}."
            ),
            "inputs": [
                _data_port(
                    name="cohort_id",
                    entity="cohort",
                    data_type="cohort_handle",
                    description="Cohort identifiers that bound predictor measurement.",
                ),
                _data_port(
                    name="exposure_episode_id",
                    entity="episode",
                    data_type="episode_handle",
                    description="Exposure episodes that define the analysis anchor.",
                ),
                _constraint_input_port("predictor", constraint_values["predictor"]),
                _constraint_input_port("predictor_measurement", constraint_values["predictor_measurement"]),
                _constraint_input_port("time_anchor", constraint_values["time_anchor"]),
            ],
            "outputs": [
                _data_port(
                    name="predictor_value",
                    entity="predictor",
                    data_type="measurement_vector",
                    description="Predictor measurements aligned to the explicit time anchor.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="predictor_source", description="Source artifact for predictor values."),
                _provenance_field(name="predictor_rule_version", description="Deterministic predictor measurement rule."),
            ],
        },
        {
            "node_id": "outcome_measurement",
            "node_type": "outcome_measurement",
            "required": True,
            "description": (
                f"Measure outcome {constraint_values['outcome']} using "
                f"{constraint_values['outcome_measurement']}."
            ),
            "inputs": [
                _data_port(
                    name="cohort_id",
                    entity="cohort",
                    data_type="cohort_handle",
                    description="Cohort identifiers that bound outcome measurement.",
                ),
                _data_port(
                    name="exposure_episode_id",
                    entity="episode",
                    data_type="episode_handle",
                    description="Exposure episodes that define the analysis anchor.",
                ),
                _constraint_input_port("outcome", constraint_values["outcome"]),
                _constraint_input_port("outcome_measurement", constraint_values["outcome_measurement"]),
                _constraint_input_port("time_anchor", constraint_values["time_anchor"]),
            ],
            "outputs": [
                _data_port(
                    name="outcome_value",
                    entity="outcome",
                    data_type="measurement_vector",
                    description="Outcome measurements aligned to the explicit time anchor.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="outcome_source", description="Source artifact for outcome values."),
                _provenance_field(name="outcome_rule_version", description="Deterministic outcome measurement rule."),
            ],
        },
        {
            "node_id": "validation_definition",
            "node_type": "validation_definition",
            "required": True,
            "description": f"Fix validation requirement as {constraint_values['validation_requirement']}.",
            "inputs": [
                _constraint_input_port("validation_requirement", constraint_values["validation_requirement"]),
            ],
            "outputs": [
                _data_port(
                    name="validation_plan",
                    data_type="validation_spec",
                    description="Explicit validation requirement carried into the analysis objective.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="validation_source", description="Source artifact for the validation rule."),
            ],
        },
    ]
    if "comparator" in constraint_values:
        nodes.append(
            {
                "node_id": "comparator_definition",
                "node_type": "comparator_definition",
                "required": True,
                "description": f"Define the explicit comparator as {constraint_values['comparator']}.",
                "inputs": [_constraint_input_port("comparator", constraint_values["comparator"])],
                "outputs": [
                    _data_port(
                        name="comparator_arm",
                        entity="comparator",
                        data_type="comparator_handle",
                        description="Comparator arm required by the chosen estimand.",
                    )
                ],
                "provenance_requirements": [
                    _provenance_field(name="comparator_source", description="Source artifact for the comparator definition."),
                ],
            }
        )
    if "adjustment_set" in constraint_values:
        nodes.append(
            {
                "node_id": "adjustment_set_definition",
                "node_type": "adjustment_set_definition",
                "required": True,
                "description": f"Fix the explicit adjustment set as {constraint_values['adjustment_set']}.",
                "inputs": [_constraint_input_port("adjustment_set", constraint_values["adjustment_set"])],
                "outputs": [
                    _data_port(
                        name="adjustment_variables",
                        data_type="covariate_set",
                        description="Explicit covariates that must be carried into the final analysis node.",
                    )
                ],
                "provenance_requirements": [
                    _provenance_field(name="adjustment_source", description="Source artifact for the adjustment set."),
                ],
            }
        )

    analysis_inputs = [
        _data_port(
            name="cohort_id",
            entity="cohort",
            data_type="cohort_handle",
            description="Final admitted cohort for the analysis.",
        ),
        _data_port(
            name="exposure_episode_id",
            entity="episode",
            data_type="episode_handle",
            description="Exposure episodes used as the analysis anchor.",
        ),
        _data_port(
            name="predictor_value",
            entity="predictor",
            data_type="measurement_vector",
            description="Predictor values required by the explicit hypothesis.",
        ),
        _data_port(
            name="outcome_value",
            entity="outcome",
            data_type="measurement_vector",
            description="Outcome values required by the explicit hypothesis.",
        ),
        _constraint_input_port("estimand", constraint_values["estimand"]),
        _data_port(
            name="validation_plan",
            data_type="validation_spec",
            description="Validation requirement that constrains the analysis output.",
        ),
    ]
    if "comparator" in constraint_values:
        analysis_inputs.append(
            _data_port(
                name="comparator_arm",
                entity="comparator",
                data_type="comparator_handle",
                description="Comparator arm required by the chosen estimand.",
            )
        )
    if "adjustment_set" in constraint_values:
        analysis_inputs.append(
            _data_port(
                name="adjustment_variables",
                data_type="covariate_set",
                description="Explicit adjustment variables for the final analysis objective.",
            )
        )

    nodes.append(
        {
            "node_id": "analysis_objective",
            "node_type": "analysis_objective",
            "required": True,
            "description": _ESTIMAND_POLICIES[_canonical_estimand(constraint_values["estimand"])]["objective"],
            "inputs": analysis_inputs,
            "outputs": [
                _data_port(
                    name="analysis_target",
                    data_type="analysis_spec",
                    description="The explicit analysis target implied by the admissible hypothesis.",
                )
            ],
            "provenance_requirements": [
                _provenance_field(name="analysis_spec_source", description="Source artifact for the analysis specification."),
                _provenance_field(name="analysis_spec_version", description="Deterministic analysis specification version."),
            ],
        }
    )
    return nodes


def _build_arg_nodes(constraint_values: Mapping[str, str]) -> List[Dict[str, Any]]:
    estimand_value = _canonical_estimand(constraint_values.get("estimand", ""))
    if estimand_value == "predictive_effect":
        return _build_predictive_effect_nodes(constraint_values)
    if estimand_value == "association":
        return _build_association_nodes(constraint_values)
    return _build_nonpredictive_nodes(constraint_values)


def _build_association_edges(constraint_values: Mapping[str, str]) -> List[Dict[str, Any]]:
    has_exposure = "exposure" in constraint_values
    predictor_modalities = _predictor_measurement_modalities(constraint_values)
    outcome_modalities = _outcome_measurement_modalities(constraint_values)
    predictor_targets: List[Tuple[str, str, str]] = []
    if predictor_modalities:
        if "molecular_expression" in predictor_modalities:
            predictor_targets.append(("molecular_predictor_measurement", "molecular_predictor", "sample_id"))
        if "whole_slide_image" in predictor_modalities:
            predictor_targets.append(("image_predictor_measurement", "image_predictor", "slide_id"))
    else:
        predictor_targets.append(("predictor_measurement", "predictor", ""))

    outcome_targets: List[Tuple[str, str]] = []
    if outcome_modalities:
        if "clinical" in outcome_modalities:
            outcome_targets.append(("clinical_outcome_measurement", "clinical_outcome"))
        if "survival" in outcome_modalities:
            outcome_targets.append(("survival_outcome_measurement", "survival_outcome"))
    else:
        outcome_targets.append(("outcome_measurement", "outcome"))

    def cohort_join_requirements(*, include_patient_id: bool, specimen_field: str = "") -> List[Dict[str, str]]:
        joins = [{"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}]
        if include_patient_id:
            joins.append({"left_field": "patient_id", "right_field": "patient_id", "requirement_kind": "exact_key"})
        if specimen_field:
            joins.append({"left_field": specimen_field, "right_field": "patient_id", "requirement_kind": "specimen_link"})
        return joins

    def exposure_join_requirements(*, specimen_field: str = "") -> List[Dict[str, str]]:
        joins = [{"left_field": "patient_id", "right_field": "patient_id", "requirement_kind": "exact_key"}]
        if specimen_field:
            joins.append({"left_field": specimen_field, "right_field": "patient_id", "requirement_kind": "specimen_link"})
        return joins

    edges: List[Dict[str, Any]] = [
        {
            "edge_id": "cohort_to_analysis",
            "source_node_id": "cohort_definition",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis uses the explicit cohort.",
            "join_requirements": cohort_join_requirements(
                include_patient_id=bool((predictor_modalities or outcome_modalities) and not has_exposure)
            ),
        },
        {
            "edge_id": "validation_to_analysis",
            "source_node_id": "validation_definition",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis must satisfy the explicit validation requirement.",
        },
    ]

    for node_id, edge_label, specimen_field in predictor_targets:
        edges.append(
            {
                "edge_id": f"cohort_to_{edge_label}",
                "source_node_id": "cohort_definition",
                "target_node_id": node_id,
                "relation": "depends_on",
                "required": True,
                "description": f"{node_id} is restricted to the explicit cohort.",
                "join_requirements": cohort_join_requirements(
                    include_patient_id=bool((predictor_modalities or outcome_modalities) and not has_exposure),
                    specimen_field=specimen_field if not has_exposure else "",
                ),
            }
        )
        edges.append(
            {
                "edge_id": f"{edge_label}_to_analysis",
                "source_node_id": node_id,
                "target_node_id": "analysis_objective",
                "relation": "depends_on",
                "required": True,
                "description": f"The final analysis uses {node_id}.",
            }
        )

    for node_id, edge_label in outcome_targets:
        edges.append(
            {
                "edge_id": f"cohort_to_{edge_label}",
                "source_node_id": "cohort_definition",
                "target_node_id": node_id,
                "relation": "depends_on",
                "required": True,
                "description": f"{node_id} is restricted to the explicit cohort.",
                "join_requirements": cohort_join_requirements(
                    include_patient_id=bool((predictor_modalities or outcome_modalities) and not has_exposure)
                ),
            }
        )
        edges.append(
            {
                "edge_id": f"{edge_label}_to_analysis",
                "source_node_id": node_id,
                "target_node_id": "analysis_objective",
                "relation": "depends_on",
                "required": True,
                "description": f"The final analysis uses {node_id}.",
            }
        )

    if "adjustment_set" in constraint_values:
        edges.append(
            {
                "edge_id": "adjustment_to_analysis",
                "source_node_id": "adjustment_set_definition",
                "target_node_id": "analysis_objective",
                "relation": "depends_on",
                "required": True,
                "description": "The final analysis uses the explicit adjustment set.",
            }
        )
    if has_exposure:
        exposure_edges: List[Dict[str, Any]] = [
            {
                "edge_id": "cohort_to_exposure",
                "source_node_id": "cohort_definition",
                "target_node_id": "exposure_definition",
                "relation": "filters",
                "required": True,
                "description": "The explicit cohort filters the exposed patient set considered by the analysis.",
                "join_requirements": [
                    {"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}
                ],
            },
        ]
        for node_id, edge_label, specimen_field in predictor_targets:
            exposure_edges.append(
                {
                    "edge_id": f"exposure_to_{edge_label}",
                    "source_node_id": "exposure_definition",
                    "target_node_id": node_id,
                    "relation": "aligns",
                    "required": True,
                    "description": f"{node_id} must align to the exposed patient set and time anchor.",
                    "join_requirements": exposure_join_requirements(specimen_field=specimen_field),
                }
            )
        for node_id, edge_label in outcome_targets:
            exposure_edges.append(
                {
                    "edge_id": f"exposure_to_{edge_label}",
                    "source_node_id": "exposure_definition",
                    "target_node_id": node_id,
                    "relation": "aligns",
                    "required": True,
                    "description": f"{node_id} must align to the exposed patient set and time anchor.",
                    "join_requirements": exposure_join_requirements(),
                }
            )
        edges = [
            *exposure_edges,
            *edges,
            {
                "edge_id": "exposure_to_analysis",
                "source_node_id": "exposure_definition",
                "target_node_id": "analysis_objective",
                "relation": "depends_on",
                "required": True,
                "description": "The final analysis uses the exposed patient set defined by the explicit treatment constraint.",
                "join_requirements": [
                    {"left_field": "patient_id", "right_field": "patient_id", "requirement_kind": "exact_key"}
                ],
            },
        ]
    return edges


def _build_nonpredictive_edges(constraint_values: Mapping[str, str]) -> List[Dict[str, Any]]:

    edges: List[Dict[str, Any]] = [
        {
            "edge_id": "cohort_to_exposure",
            "source_node_id": "cohort_definition",
            "target_node_id": "exposure_definition",
            "relation": "filters",
            "required": True,
            "description": "The explicit cohort filters the exposure episodes considered by the analysis.",
            "join_requirements": [
                {"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}
            ],
        },
        {
            "edge_id": "cohort_to_predictor",
            "source_node_id": "cohort_definition",
            "target_node_id": "predictor_measurement",
            "relation": "depends_on",
            "required": True,
            "description": "Predictor measurement is restricted to the explicit cohort.",
            "join_requirements": [
                {"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}
            ],
        },
        {
            "edge_id": "cohort_to_outcome",
            "source_node_id": "cohort_definition",
            "target_node_id": "outcome_measurement",
            "relation": "depends_on",
            "required": True,
            "description": "Outcome measurement is restricted to the explicit cohort.",
            "join_requirements": [
                {"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}
            ],
        },
        {
            "edge_id": "exposure_to_predictor",
            "source_node_id": "exposure_definition",
            "target_node_id": "predictor_measurement",
            "relation": "aligns",
            "required": True,
            "description": "Predictor values must align to the explicit exposure episode and time anchor.",
            "join_requirements": [
                {
                    "left_field": "exposure_episode_id",
                    "right_field": "exposure_episode_id",
                    "requirement_kind": "episode_link",
                }
            ],
        },
        {
            "edge_id": "exposure_to_outcome",
            "source_node_id": "exposure_definition",
            "target_node_id": "outcome_measurement",
            "relation": "aligns",
            "required": True,
            "description": "Outcome values must align to the explicit exposure episode and time anchor.",
            "join_requirements": [
                {
                    "left_field": "exposure_episode_id",
                    "right_field": "exposure_episode_id",
                    "requirement_kind": "episode_link",
                }
            ],
        },
        {
            "edge_id": "cohort_to_analysis",
            "source_node_id": "cohort_definition",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis uses the explicit cohort.",
            "join_requirements": [
                {"left_field": "cohort_id", "right_field": "cohort_id", "requirement_kind": "exact_key"}
            ],
        },
        {
            "edge_id": "exposure_to_analysis",
            "source_node_id": "exposure_definition",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis uses the explicit exposure episode definition.",
            "join_requirements": [
                {
                    "left_field": "exposure_episode_id",
                    "right_field": "exposure_episode_id",
                    "requirement_kind": "episode_link",
                }
            ],
        },
        {
            "edge_id": "predictor_to_analysis",
            "source_node_id": "predictor_measurement",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis uses the explicit predictor measurements.",
        },
        {
            "edge_id": "outcome_to_analysis",
            "source_node_id": "outcome_measurement",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis uses the explicit outcome measurements.",
        },
        {
            "edge_id": "validation_to_analysis",
            "source_node_id": "validation_definition",
            "target_node_id": "analysis_objective",
            "relation": "depends_on",
            "required": True,
            "description": "The final analysis must satisfy the explicit validation requirement.",
        },
    ]
    if "comparator" in constraint_values:
        edges.append(
            {
                "edge_id": "comparator_to_analysis",
                "source_node_id": "comparator_definition",
                "target_node_id": "analysis_objective",
                "relation": "depends_on",
                "required": True,
                "description": "The final analysis uses the explicit comparator definition.",
            }
        )
    if "adjustment_set" in constraint_values:
        edges.append(
            {
                "edge_id": "adjustment_to_analysis",
                "source_node_id": "adjustment_set_definition",
                "target_node_id": "analysis_objective",
                "relation": "depends_on",
                "required": True,
                "description": "The final analysis uses the explicit adjustment set.",
            }
        )
    return edges


def _build_arg_edges(constraint_values: Mapping[str, str]) -> List[Dict[str, Any]]:
    estimand_value = _canonical_estimand(constraint_values.get("estimand", ""))
    if estimand_value == "predictive_effect":
        return _build_predictive_effect_edges(constraint_values)
    if estimand_value == "association":
        return _build_association_edges(constraint_values)
    return _build_nonpredictive_edges(constraint_values)


def build_analysis_requirement_graph(
    *,
    intake: Dict[str, Any],
    admissibility_report: Dict[str, Any],
) -> Dict[str, Any]:
    validate_hypothesis_intake(intake)
    validate_hypothesis_admissibility_report(admissibility_report)
    if str(admissibility_report.get("decision") or "") != "accepted":
        raise ValueError("Cannot build analysis_requirement_graph_v1 from a rejected admissibility report")

    constraint_values = _constraint_map(list(admissibility_report.get("accepted_constraints") or []))
    estimand_value = _canonical_estimand(constraint_values.get("estimand", ""))
    if estimand_value not in _ESTIMAND_POLICIES:
        raise ValueError("Accepted admissibility report must contain a supported estimand")

    report_digest = _sha256_text(_canonical_json(admissibility_report))
    arg_id = f"arg_{report_digest[:24]}"
    arg: Dict[str, Any] = {
        "schema_version": "analysis_requirement_graph_v1",
        "arg_id": arg_id,
        "hypothesis_id": str(intake.get("hypothesis_id") or ""),
        "repository_id": str(intake.get("repository_id") or ""),
        "hypothesis_text": str(intake.get("hypothesis_text") or ""),
        "objective": _ESTIMAND_POLICIES[estimand_value]["objective"],
        "nodes": _build_arg_nodes(constraint_values),
        "edges": _build_arg_edges(constraint_values),
        "provenance": {
            "source_admissibility_report_sha256": report_digest,
            "arg_builder_name": "analysis_requirement_graph_builder",
            "arg_builder_version": "analysis_requirement_graph_v1",
        },
    }
    validate_analysis_requirement_graph(arg)
    return arg


def validate_analysis_requirement_graph(payload: Dict[str, Any]) -> None:
    _validate_payload(
        payload=payload,
        schema_path=_ARG_SCHEMA_PATH,
        label="analysis_requirement_graph_v1",
    )


def run_hypothesis_intake_admissibility_block(
    *,
    repository_id: str,
    hypothesis_text: str,
    explicit_constraints: Sequence[Mapping[str, Any]] | None,
    source_kind: str,
    source_label: str | None = None,
    notes: str | None = None,
    hypothesis_id: str | None = None,
) -> Dict[str, Any]:
    intake = build_hypothesis_intake(
        repository_id=repository_id,
        hypothesis_text=hypothesis_text,
        explicit_constraints=explicit_constraints,
        source_kind=source_kind,
        source_label=source_label,
        notes=notes,
        hypothesis_id=hypothesis_id,
    )
    admissibility_report = evaluate_hypothesis_admissibility(intake)
    arg = None
    if str(admissibility_report.get("decision") or "") == "accepted":
        arg = build_analysis_requirement_graph(
            intake=intake,
            admissibility_report=admissibility_report,
        )
    return {
        "hypothesis_intake": intake,
        "hypothesis_admissibility_report": admissibility_report,
        "analysis_requirement_graph": arg,
    }


__all__ = [
    "build_analysis_requirement_graph",
    "build_hypothesis_intake",
    "evaluate_hypothesis_admissibility",
    "run_hypothesis_intake_admissibility_block",
    "validate_analysis_requirement_graph",
    "validate_hypothesis_admissibility_report",
    "validate_hypothesis_intake",
]
