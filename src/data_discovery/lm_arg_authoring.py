from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Mapping

from .hypothesis_block import (
    build_hypothesis_intake,
    evaluate_hypothesis_admissibility,
    validate_analysis_requirement_graph,
)


SUPPORTED_CONSTRAINT_FIELDS: tuple[str, ...] = (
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

SUPPORTED_ESTIMANDS: tuple[str, ...] = (
    "association",
    "predictive_effect",
    "comparative_effect",
)
SUPPORTED_ARG_RELATIONS: tuple[str, ...] = (
    "depends_on",
    "join",
    "derives",
    "aligns",
    "filters",
    "aggregates",
)
SUPPORTED_JOIN_KINDS: tuple[str, ...] = (
    "exact_key",
    "time_anchor",
    "specimen_link",
    "episode_link",
    "other",
)
GENERIC_DISCOVERY_NODE_TYPES: tuple[str, ...] = (
    "entity_set",
    "identifier_mapping",
    "measurement_source",
    "feature_source",
    "label_source",
    "modality_source",
    "time_index_source",
    "provenance_source",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def normalize_identifier(value: Any, *, default: str) -> str:
    normalized = re.sub(r"[^a-z0-9_.-]+", "_", str(value or "").strip().lower()).strip("_.-")
    if not normalized:
        normalized = default
    if not re.match(r"^[a-z]", normalized):
        normalized = f"{default}_{normalized}"
    return normalized


def normalize_port_name(value: Any, *, default: str) -> str:
    normalized = re.sub(r"[^a-z0-9_]+", "_", str(value or "").strip().lower()).strip("_")
    if not normalized:
        normalized = default
    if not re.match(r"^[a-z]", normalized):
        normalized = f"{default}_{normalized}"
    return normalized


def response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str):
        return output_text.strip()
    chunks: list[str] = []
    for item in list(getattr(response, "output", None) or []):
        for part in list(getattr(item, "content", None) or []):
            text = getattr(part, "text", None)
            if isinstance(text, str):
                chunks.append(text)
    return "\n".join(chunks).strip()


def response_usage(response: Any) -> Dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    if isinstance(usage, Mapping):
        raw_usage = usage
    elif hasattr(usage, "model_dump"):
        raw_usage = usage.model_dump()
    else:
        raw_usage = {
            key: getattr(usage, key)
            for key in ("input_tokens", "output_tokens", "total_tokens")
            if getattr(usage, key, None) is not None
        }
    normalized: Dict[str, int] = {}
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        value = raw_usage.get(key) if isinstance(raw_usage, Mapping) else None
        if isinstance(value, int):
            normalized[key] = value
    return normalized


def parse_json_object(text: str) -> Dict[str, Any]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LM output was not valid JSON: {text[:500]}") from exc
    if not isinstance(payload, dict):
        raise ValueError("LM output must be a JSON object.")
    return payload


def _short_text(value: Any, *, default: str = "") -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip())
    return text or default


def _normalize_named_record(raw: Any, *, index: int, default_prefix: str) -> Dict[str, str] | None:
    if not isinstance(raw, Mapping):
        return None
    name = _short_text(raw.get("name") or raw.get("field") or raw.get("value"))
    if not name:
        return None
    description = _short_text(raw.get("description") or raw.get("source_excerpt") or name)
    entity = _short_text(raw.get("entity"))
    modality = _short_text(raw.get("modality") or raw.get("measurement_modality"))
    role = _short_text(raw.get("role") or raw.get("kind"))
    item: Dict[str, str] = {
        "name": name,
        "description": description,
        "stable_id": normalize_identifier(name, default=f"{default_prefix}_{index}"),
    }
    if entity:
        item["entity"] = entity
    if modality:
        item["modality"] = normalize_port_name(modality, default="modality")
    if role:
        item["role"] = normalize_port_name(role, default="role")
    return item


def _normalize_named_records(raw_items: Any, *, default_prefix: str) -> list[Dict[str, str]]:
    if not isinstance(raw_items, list):
        return []
    unique: dict[str, Dict[str, str]] = {}
    for index, raw_item in enumerate(raw_items, start=1):
        item = _normalize_named_record(raw_item, index=index, default_prefix=default_prefix)
        if item is None:
            continue
        unique[item["stable_id"]] = item
    return [unique[key] for key in sorted(unique)]


def _normalize_join_record(raw: Any, *, index: int) -> Dict[str, str] | None:
    if not isinstance(raw, Mapping):
        return None
    left = _short_text(raw.get("left") or raw.get("left_identifier") or raw.get("left_field"))
    right = _short_text(raw.get("right") or raw.get("right_identifier") or raw.get("right_field"))
    description = _short_text(raw.get("description") or raw.get("source_excerpt") or f"{left} joins to {right}")
    if not left and not right:
        return None
    requirement_kind = _short_text(raw.get("requirement_kind"), default="exact_key")
    if requirement_kind not in SUPPORTED_JOIN_KINDS:
        requirement_kind = "other"
    stable_id = normalize_identifier(f"{left}_{right}_{index}", default=f"join_{index}")
    return {
        "stable_id": stable_id,
        "left": left or "left_identifier",
        "right": right or "right_identifier",
        "description": description,
        "requirement_kind": requirement_kind,
    }


def _normalize_join_records(raw_items: Any) -> list[Dict[str, str]]:
    if not isinstance(raw_items, list):
        return []
    unique: dict[str, Dict[str, str]] = {}
    for index, raw_item in enumerate(raw_items, start=1):
        item = _normalize_join_record(raw_item, index=index)
        if item is None:
            continue
        unique[item["stable_id"]] = item
    return [unique[key] for key in sorted(unique)]


def normalize_generic_explicit_requirements(raw_requirements: Any) -> Dict[str, Any]:
    if not isinstance(raw_requirements, Mapping):
        raise ValueError("LM response must include generic_explicit_requirements as an object")
    requirements = {
        "schema_version": "generic_explicit_requirements_v1",
        "entities": _normalize_named_records(raw_requirements.get("entities"), default_prefix="entity"),
        "identifiers": _normalize_named_records(raw_requirements.get("identifiers"), default_prefix="identifier"),
        "measurements": _normalize_named_records(raw_requirements.get("measurements"), default_prefix="measurement"),
        "features": _normalize_named_records(raw_requirements.get("features"), default_prefix="feature"),
        "labels": _normalize_named_records(raw_requirements.get("labels"), default_prefix="label"),
        "modalities": _normalize_named_records(raw_requirements.get("modalities"), default_prefix="modality"),
        "time_axes": _normalize_named_records(raw_requirements.get("time_axes"), default_prefix="time_axis"),
        "join_requirements": _normalize_join_records(raw_requirements.get("join_requirements")),
        "provenance_requirements": _normalize_named_records(
            raw_requirements.get("provenance_requirements"),
            default_prefix="provenance",
        ),
        "notes": [str(item).strip() for item in list(raw_requirements.get("notes") or []) if str(item).strip()],
    }
    target_count = sum(
        len(requirements[key])
        for key in ("entities", "identifiers", "measurements", "features", "labels", "modalities", "time_axes")
    )
    if target_count <= 0:
        raise ValueError("Generic explicit requirements must include at least one retrieval target.")
    return requirements


def build_generic_explicit_requirement_authoring_prompt(
    *,
    repository_context: str,
    hypothesis_text: str,
) -> str:
    return f"""You convert a natural-language data-analysis hypothesis or task into generic retrieval requirements.

This is for data discovery only. Do not select files and do not write code.

Use a domain-agnostic vocabulary:
- entities: record sets such as patient, sample, slide, document, region, gene, asset, time series, or other analysis entities.
- identifiers: keys needed to connect entities or files.
- measurements: observed quantities needed from data artifacts.
- features: predictor/covariate/input variables needed from data artifacts.
- labels: outcome/target/response variables needed from data artifacts.
- modalities: data representation categories such as tabular, text, image, whole_slide_image, molecular_expression, sensor, graph, or other.
- time_axes: dates/times/follow-up/index axes needed for analysis.
- join_requirements: relationships between identifiers needed to combine artifacts.
- provenance_requirements: source or metadata evidence needed to trust the retrieved artifacts.

Rules:
- Return only JSON.
- Do not use clinical-only terms like exposure/comparator unless they are literally in the hypothesis.
- Do not create validation-plan requirements as data artifacts.
- Do not force-select repository paths or filenames.
- Repository context may provide aliases and available modalities, but it must not become a path-specific boost.
- Keep each description short and retrieval-facing.

Repository context:
{repository_context or "No repository-specific metadata supplied."}

Hypothesis or task:
{hypothesis_text}

Return JSON with:
{{
  "generic_explicit_requirements": {{
    "entities": [{{"name": "...", "description": "..."}}],
    "identifiers": [{{"name": "...", "entity": "...", "description": "..."}}],
    "measurements": [{{"name": "...", "entity": "...", "modality": "...", "description": "..."}}],
    "features": [{{"name": "...", "entity": "...", "modality": "...", "description": "..."}}],
    "labels": [{{"name": "...", "entity": "...", "modality": "...", "description": "..."}}],
    "modalities": [{{"name": "...", "description": "..."}}],
    "time_axes": [{{"name": "...", "entity": "...", "description": "..."}}],
    "join_requirements": [{{"left": "...", "right": "...", "requirement_kind": "exact_key", "description": "..."}}],
    "provenance_requirements": [{{"name": "...", "description": "..."}}],
    "notes": ["..."]
  }}
}}
""".strip()


def author_generic_explicit_requirements_with_lm(
    *,
    client: Any,
    model: str,
    hypothesis_text: str,
    repository_context: str = "",
    max_output_tokens: int = 8000,
    timeout: float = 180.0,
) -> Dict[str, Any]:
    if client is None:
        raise RuntimeError("client is required for LM generic requirement authoring; no fallback is available.")
    prompt = build_generic_explicit_requirement_authoring_prompt(
        repository_context=repository_context,
        hypothesis_text=hypothesis_text,
    )
    response = client.responses.create(
        model=model,
        instructions="You produce strict JSON for generic data-discovery requirement authoring.",
        input=prompt,
        text={"format": {"type": "json_object"}},
        max_output_tokens=max_output_tokens,
        timeout=timeout,
    )
    raw_text = response_text(response)
    if not raw_text:
        raise RuntimeError("LM generic requirement authoring returned empty output_text.")
    payload = parse_json_object(raw_text)
    raw_requirements = payload.get("generic_explicit_requirements")
    if raw_requirements is None and any(
        key in payload
        for key in (
            "entities",
            "identifiers",
            "measurements",
            "features",
            "labels",
            "modalities",
            "time_axes",
            "join_requirements",
            "provenance_requirements",
        )
    ):
        raw_requirements = payload
    requirements = normalize_generic_explicit_requirements(raw_requirements)
    return {
        "schema_version": "lm_generic_explicit_requirement_authoring_v1",
        "generic_explicit_requirements": requirements,
        "model": model,
        "response_id": str(getattr(response, "id", "") or ""),
        "usage": response_usage(response),
    }


def build_generic_hypothesis_intake(
    *,
    repository_id: str,
    hypothesis_text: str,
    generic_explicit_requirements: Mapping[str, Any],
    source_label: str | None = None,
) -> Dict[str, Any]:
    normalized_repository_id = normalize_identifier(repository_id, default="repository")
    seed = {
        "repository_id": normalized_repository_id,
        "hypothesis_text": str(hypothesis_text or "").strip(),
        "generic_explicit_requirements": dict(generic_explicit_requirements),
    }
    return {
        "schema_version": "generic_hypothesis_intake_v1",
        "hypothesis_id": f"hyp_generic_{sha256_json(seed)[:24]}",
        "repository_id": normalized_repository_id,
        "hypothesis_text": str(hypothesis_text or "").strip(),
        "generic_explicit_requirements": dict(generic_explicit_requirements),
        "source_kind": "natural_language",
        "source_label": source_label or "lm_authored_generic_requirements",
        "provenance": {
            "builder_name": "generic_hypothesis_intake_builder",
            "builder_version": "generic_hypothesis_intake_builder_v1",
            "source_requirements_sha256": sha256_json(dict(generic_explicit_requirements)),
        },
    }


def evaluate_generic_discovery_admissibility(intake: Mapping[str, Any]) -> Dict[str, Any]:
    requirements = dict(intake.get("generic_explicit_requirements") or {})
    target_sections = ("entities", "identifiers", "measurements", "features", "labels", "modalities", "time_axes")
    target_count = sum(len(list(requirements.get(section) or [])) for section in target_sections)
    rejection_reasons: list[str] = []
    if not str(intake.get("hypothesis_text") or "").strip():
        rejection_reasons.append("Missing hypothesis_text.")
    if target_count <= 0:
        rejection_reasons.append("No generic retrieval requirements were authored.")
    decision = "rejected" if rejection_reasons else "accepted"
    return {
        "schema_version": "generic_discovery_admissibility_report_v1",
        "hypothesis_id": str(intake.get("hypothesis_id") or ""),
        "repository_id": str(intake.get("repository_id") or ""),
        "decision": decision,
        "checked_fields": [
            {
                "field": section,
                "status": "present" if len(list(requirements.get(section) or [])) else "absent",
                "count": len(list(requirements.get(section) or [])),
            }
            for section in target_sections
        ],
        "rejection_reasons": rejection_reasons,
        "notes": [
            "Generic profile checks only whether the LM produced retrieval targets; it does not impose clinical exposure/comparator fields."
        ],
    }


def build_generic_analysis_requirement_graph_authoring_prompt(
    *,
    repository_context: str,
    hypothesis_text: str,
    generic_explicit_requirements: Mapping[str, Any],
    hypothesis_id: str,
    repository_id: str,
) -> str:
    return f"""You convert generic explicit retrieval requirements into a compact data-discovery ARG blueprint.

The blueprint is a data retrieval contract, not an analysis plan. Each node describes information that an ideal retrieved artifact should contain or expose.

Allowed node_type values:
{", ".join(GENERIC_DISCOVERY_NODE_TYPES)}

Allowed edge relation values:
{", ".join(SUPPORTED_ARG_RELATIONS)}

Allowed join requirement_kind values:
{", ".join(SUPPORTED_JOIN_KINDS)}

Rules:
- Return only JSON.
- Do not select files.
- Do not write code.
- Do not emit clinical-only node types such as cohort_definition, predictor_measurement, outcome_measurement, exposure_definition, analysis_objective, or validation_definition.
- Do not create validation-plan nodes. Validation plans are not retrieved data.
- Use entity_set, identifier_mapping, measurement_source, feature_source, label_source, modality_source, time_index_source, and provenance_source only.
- Keep node count small: one node per distinct data role.
- Every node must have at least one output and one provenance_requirement.
- Every input/output/provenance name must be lowercase snake_case.
- Edges should be join/align/dependency requirements between retrieved data roles, not a derivation workflow.

Repository context:
{repository_context or "No repository-specific metadata supplied."}

Hypothesis or task:
{hypothesis_text}

Generic explicit requirements:
{json.dumps(dict(generic_explicit_requirements), indent=2, ensure_ascii=False, sort_keys=True)}

Return JSON with:
{{
  "generic_arg_blueprint": {{
    "objective": "Retrieve artifacts sufficient to evaluate the hypothesis or task.",
    "nodes": [
      {{
        "node_id": "feature_source_marker_expression",
        "node_type": "feature_source",
        "required": true,
        "description": "...",
        "inputs": [
          {{"name": "patient_id", "data_type": "identifier", "description": "..."}}
        ],
        "outputs": [
          {{"name": "marker_expression_value", "entity": "patient", "data_type": "feature_value", "description": "..."}}
        ],
        "provenance_requirements": [
          {{"name": "feature_source", "description": "..."}}
        ]
      }}
    ],
    "edges": [
      {{
        "edge_id": "feature_to_label_join",
        "source_node_id": "feature_source_marker_expression",
        "target_node_id": "label_source_survival",
        "relation": "join",
        "required": true,
        "description": "...",
        "join_requirements": [
          {{"left_field": "patient_id", "right_field": "patient_id", "requirement_kind": "exact_key"}}
        ]
      }}
    ]
  }},
  "notes": ["..."]
}}
""".strip()


def _normalize_generic_arg_node(raw_node: Any, *, index: int) -> Dict[str, Any]:
    node = _normalize_arg_node(raw_node, index=index)
    node_type = str(node.get("node_type") or "")
    if node_type not in GENERIC_DISCOVERY_NODE_TYPES:
        node["node_type"] = "measurement_source"
    return node


def normalize_generic_analysis_requirement_graph(
    *,
    raw_blueprint: Any,
    repository_id: str,
    hypothesis_text: str,
    hypothesis_id: str,
    admissibility_report: Mapping[str, Any],
) -> Dict[str, Any]:
    if not isinstance(raw_blueprint, Mapping):
        raise ValueError("LM response must include generic_arg_blueprint as an object.")
    normalized_repository_id = normalize_identifier(repository_id, default="repository")
    nodes = [
        _normalize_generic_arg_node(raw_node, index=index)
        for index, raw_node in enumerate(list(raw_blueprint.get("nodes") or []), start=1)
        if isinstance(raw_node, Mapping)
    ]
    if not nodes:
        raise ValueError("LM-authored generic ARG blueprint must contain at least one node.")
    unique_nodes: list[Dict[str, Any]] = []
    seen_node_ids: set[str] = set()
    for node in nodes:
        node_id = str(node["node_id"])
        if node_id in seen_node_ids:
            node["node_id"] = normalize_identifier(f"{node_id}_{len(seen_node_ids) + 1}", default="node")
        seen_node_ids.add(str(node["node_id"]))
        unique_nodes.append(node)
    node_ids = {str(node["node_id"]) for node in unique_nodes}
    edges: list[Dict[str, Any]] = []
    seen_edge_ids: set[str] = set()
    for index, raw_edge in enumerate(list(raw_blueprint.get("edges") or []), start=1):
        edge = _normalize_arg_edge(raw_edge, index=index, node_ids=node_ids)
        if edge is None:
            continue
        edge_id = str(edge["edge_id"])
        if edge_id in seen_edge_ids:
            edge["edge_id"] = normalize_identifier(f"{edge_id}_{len(seen_edge_ids) + 1}", default="edge")
        seen_edge_ids.add(str(edge["edge_id"]))
        edges.append(edge)
    arg_seed = {
        "repository_id": normalized_repository_id,
        "hypothesis_id": hypothesis_id,
        "hypothesis_text": hypothesis_text,
        "nodes": unique_nodes,
        "edges": edges,
    }
    arg = {
        "schema_version": "analysis_requirement_graph_v1",
        "arg_id": f"arg_generic_lm_{sha256_json(arg_seed)[:24]}",
        "hypothesis_id": normalize_identifier(hypothesis_id, default="hypothesis"),
        "repository_id": normalized_repository_id,
        "hypothesis_text": str(hypothesis_text or "").strip(),
        "objective": _short_text(
            raw_blueprint.get("objective"),
            default="Retrieve data artifacts sufficient to evaluate the hypothesis or task.",
        ),
        "nodes": unique_nodes,
        "edges": edges,
        "provenance": {
            "source_admissibility_report_sha256": sha256_json(dict(admissibility_report)),
            "arg_builder_name": "generic_lm_arg_builder",
            "arg_builder_version": "generic_lm_arg_builder_v1",
        },
    }
    validate_analysis_requirement_graph(arg)
    return arg


def author_generic_analysis_requirement_graph_with_lm(
    *,
    client: Any,
    model: str,
    repository_id: str,
    hypothesis_text: str,
    generic_explicit_requirements: Mapping[str, Any],
    hypothesis_id: str,
    admissibility_report: Mapping[str, Any],
    repository_context: str = "",
    max_output_tokens: int = 12000,
    timeout: float = 180.0,
) -> Dict[str, Any]:
    if client is None:
        raise RuntimeError("client is required for LM generic ARG authoring; no fallback is available.")
    prompt = build_generic_analysis_requirement_graph_authoring_prompt(
        repository_context=repository_context,
        hypothesis_text=hypothesis_text,
        generic_explicit_requirements=generic_explicit_requirements,
        hypothesis_id=hypothesis_id,
        repository_id=repository_id,
    )
    response = client.responses.create(
        model=model,
        instructions="You produce strict JSON for generic data-discovery ARG authoring.",
        input=prompt,
        text={"format": {"type": "json_object"}},
        max_output_tokens=max_output_tokens,
        timeout=timeout,
    )
    raw_text = response_text(response)
    if not raw_text:
        raise RuntimeError("LM generic ARG authoring returned empty output_text.")
    payload = parse_json_object(raw_text)
    raw_blueprint = payload.get("generic_arg_blueprint")
    if raw_blueprint is None and isinstance(payload.get("nodes"), list):
        raw_blueprint = payload
    arg = normalize_generic_analysis_requirement_graph(
        raw_blueprint=raw_blueprint,
        repository_id=repository_id,
        hypothesis_text=hypothesis_text,
        hypothesis_id=hypothesis_id,
        admissibility_report=admissibility_report,
    )
    return {
        "schema_version": "lm_generic_analysis_requirement_graph_authoring_v1",
        "generic_arg_blueprint": raw_blueprint,
        "analysis_requirement_graph": arg,
        "notes": [str(item) for item in list(payload.get("notes") or []) if str(item).strip()],
        "model": model,
        "response_id": str(getattr(response, "id", "") or ""),
        "usage": response_usage(response),
    }


def build_generic_lm_authored_arg(
    *,
    client: Any,
    model: str,
    repository_id: str,
    hypothesis_text: str,
    repository_context: str = "",
    source_label: str | None = None,
    constraint_max_output_tokens: int = 12000,
    arg_max_output_tokens: int = 24000,
    timeout: float = 420.0,
) -> Dict[str, Any]:
    authored = author_generic_explicit_requirements_with_lm(
        client=client,
        model=model,
        hypothesis_text=hypothesis_text,
        repository_context=repository_context,
        max_output_tokens=constraint_max_output_tokens,
        timeout=timeout,
    )
    requirements = dict(authored["generic_explicit_requirements"])
    intake = build_generic_hypothesis_intake(
        repository_id=repository_id,
        hypothesis_text=hypothesis_text,
        generic_explicit_requirements=requirements,
        source_label=source_label,
    )
    admissibility_report = evaluate_generic_discovery_admissibility(intake)
    arg_authoring: Dict[str, Any] | None = None
    arg_payload: Dict[str, Any] | None = None
    if str(admissibility_report.get("decision") or "") == "accepted":
        arg_authoring = author_generic_analysis_requirement_graph_with_lm(
            client=client,
            model=model,
            repository_id=repository_id,
            hypothesis_text=hypothesis_text,
            generic_explicit_requirements=requirements,
            hypothesis_id=str(intake.get("hypothesis_id") or ""),
            admissibility_report=admissibility_report,
            repository_context=repository_context,
            max_output_tokens=arg_max_output_tokens,
            timeout=timeout,
        )
        arg_payload = dict(arg_authoring["analysis_requirement_graph"])
    return {
        "schema_version": "generic_lm_arg_authoring_result_v1",
        "discovery_profile": "generic",
        "lm_generic_explicit_requirement_authoring": authored,
        "lm_generic_analysis_requirement_graph_authoring": arg_authoring,
        "lm_explicit_constraint_authoring": None,
        "lm_analysis_requirement_graph_authoring": None,
        "hypothesis_intake": intake,
        "hypothesis_admissibility_report": admissibility_report,
        "analysis_requirement_graph": arg_payload,
    }


def _normalize_constraint(raw: Mapping[str, Any]) -> Dict[str, str]:
    field = str(raw.get("field") or "").strip()
    value = str(raw.get("value") or "").strip()
    source_excerpt = str(raw.get("source_excerpt") or "").strip()
    if field not in SUPPORTED_CONSTRAINT_FIELDS:
        raise ValueError(f"Unsupported explicit constraint field from LM: {field!r}")
    if field == "estimand" and value not in SUPPORTED_ESTIMANDS:
        raise ValueError(f"LM estimand must be one of {SUPPORTED_ESTIMANDS}; observed={value!r}")
    if not value:
        raise ValueError(f"Explicit constraint {field!r} is missing value")
    if not source_excerpt:
        raise ValueError(f"Explicit constraint {field!r} is missing source_excerpt")
    return {
        "field": field,
        "value": value,
        "source": "hypothesis_text",
        "source_excerpt": source_excerpt,
    }


def normalize_lm_explicit_constraints(raw_constraints: Any) -> list[Dict[str, str]]:
    if not isinstance(raw_constraints, list):
        raise ValueError("LM response must include explicit_constraints as a list")
    constraints = [_normalize_constraint(item) for item in raw_constraints if isinstance(item, Mapping)]
    unique: dict[tuple[str, str, str], Dict[str, str]] = {}
    for item in constraints:
        unique[(item["field"], item["value"], item["source_excerpt"])] = item
    return [unique[key] for key in sorted(unique)]


def build_explicit_constraint_authoring_prompt(
    *,
    repository_context: str,
    hypothesis_text: str,
) -> str:
    return f"""You convert a scientific or data-analysis hypothesis into explicit retrieval constraints.

The downstream system is deterministic. It can only build an ARG from explicit constraints with these fields:
{", ".join(SUPPORTED_CONSTRAINT_FIELDS)}

Rules:
- Return only JSON.
- Do not select files.
- Do not use repository-specific path hints.
- Use source=\"hypothesis_text\" implicitly; do not include source in each row.
- Every constraint must include field, value, and source_excerpt copied or tightly paraphrased from the hypothesis.
- estimand must be exactly one of: {", ".join(SUPPORTED_ESTIMANDS)}.
- If there is no treatment/comparator, use estimand=\"association\".
- Use at most one row per field. For composite predictors or outcomes, combine them into one value rather than emitting duplicate fields.
- Include every structurally required field: cohort, predictor, predictor_measurement, outcome, outcome_measurement, time_anchor, estimand, validation_requirement. Include exposure and comparator only if structurally present or needed.
- Prefer constraints that describe required data roles: cohort, predictor, predictor_measurement, outcome, outcome_measurement, time_anchor, validation_requirement.
- If a required detail is genuinely absent, infer the least-specific retrieval-safe value and record the uncertainty in notes; do not fabricate dataset paths.

Repository context:
{repository_context or "No repository-specific metadata supplied."}

Hypothesis:
{hypothesis_text}

Return JSON with:
{{
  "explicit_constraints": [
    {{"field": "cohort", "value": "...", "source_excerpt": "..."}}
  ],
  "notes": ["..."]
}}
""".strip()


def author_explicit_constraints_with_lm(
    *,
    client: Any,
    model: str,
    hypothesis_text: str,
    repository_context: str = "",
    max_output_tokens: int = 4000,
    timeout: float = 180.0,
) -> Dict[str, Any]:
    if client is None:
        raise RuntimeError("client is required for LM ARG authoring; no fallback is available.")
    prompt = build_explicit_constraint_authoring_prompt(
        repository_context=repository_context,
        hypothesis_text=hypothesis_text,
    )
    response = client.responses.create(
        model=model,
        instructions="You produce strict JSON for retrieval constraint authoring.",
        input=prompt,
        text={"format": {"type": "json_object"}},
        max_output_tokens=max_output_tokens,
        timeout=timeout,
    )
    raw_text = response_text(response)
    if not raw_text:
        raise RuntimeError("LM ARG authoring returned empty output_text.")
    payload = parse_json_object(raw_text)
    constraints = normalize_lm_explicit_constraints(payload.get("explicit_constraints"))
    return {
        "schema_version": "lm_explicit_constraint_authoring_v1",
        "explicit_constraints": constraints,
        "notes": [str(item) for item in list(payload.get("notes") or []) if str(item).strip()],
        "model": model,
        "response_id": str(getattr(response, "id", "") or ""),
        "usage": response_usage(response),
    }


def build_analysis_requirement_graph_authoring_prompt(
    *,
    repository_context: str,
    hypothesis_text: str,
    explicit_constraints: list[Mapping[str, Any]],
    hypothesis_id: str,
    repository_id: str,
) -> str:
    return f"""You convert explicit retrieval constraints into an analysis requirement graph (ARG).

The ARG is not an analysis plan. It is a data-discovery contract: each required node/port/provenance field describes information that a retrieved artifact should support.

Rules:
- Return only JSON.
- Do not select files.
- Do not write code.
- Do not use repository-specific path hints.
- Build a graph that is specific enough to retrieve the data needed by the hypothesis.
- If the hypothesis is multimodal, create separate required measurement nodes for each modality, e.g. molecular expression, whole-slide image/image-derived feature, clinical endpoint, survival endpoint.
- Use generic data roles, not disease-specific or dataset-path-specific boosts.
- Every node must have at least one output and at least one provenance_requirement.
- Every input/output/provenance name must be lowercase snake_case.
- Every edge must connect existing node_ids.
- Use relation only from: {", ".join(SUPPORTED_ARG_RELATIONS)}.
- Use join requirement_kind only from: {", ".join(SUPPORTED_JOIN_KINDS)}.
- Include an analysis_objective node that consumes the required predictor/outcome/validation outputs.

Useful generic port names:
- identifiers: cohort_id, patient_id, sample_id, slide_id, specimen_id
- molecular: molecular_expression_value, gene_expression_value, biomarker_value
- images: whole_slide_image, image_derived_feature, tls_like_aggregate_feature
- clinical: clinical_outcome_value, lymph_node_status, stage_value, response_value
- survival: survival_time, survival_event
- analysis: validation_plan, analysis_target

Repository context:
{repository_context or "No repository-specific metadata supplied."}

Hypothesis:
{hypothesis_text}

Explicit constraints:
{json.dumps(explicit_constraints, indent=2, ensure_ascii=False, sort_keys=True)}

Return JSON with:
{{
  "analysis_requirement_graph": {{
    "schema_version": "analysis_requirement_graph_v1",
    "arg_id": "temporary_arg_id",
    "hypothesis_id": "{hypothesis_id}",
    "repository_id": "{repository_id}",
    "hypothesis_text": "...",
    "objective": "...",
    "nodes": [
      {{
        "node_id": "cohort_definition",
        "node_type": "cohort_definition",
        "required": true,
        "description": "...",
        "inputs": [
          {{"name": "cohort", "data_type": "explicit_constraint", "description": "Explicit cohort constraint: ..."}}
        ],
        "outputs": [
          {{"name": "cohort_id", "entity": "cohort", "data_type": "identifier_set", "description": "..."}}
        ],
        "provenance_requirements": [
          {{"name": "cohort_source", "description": "Source artifact for the cohort definition."}}
        ]
      }}
    ],
    "edges": [
      {{
        "edge_id": "cohort_to_analysis",
        "source_node_id": "cohort_definition",
        "target_node_id": "analysis_objective",
        "relation": "depends_on",
        "required": true,
        "description": "...",
        "join_requirements": [
          {{"left_field": "patient_id", "right_field": "patient_id", "requirement_kind": "exact_key"}}
        ]
      }}
    ],
    "provenance": {{
      "source_admissibility_report_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "arg_builder_name": "lm_arg_builder",
      "arg_builder_version": "lm_arg_builder_v1"
    }}
  }},
  "notes": ["..."]
}}
""".strip()


def _normalize_data_port(raw_port: Any, *, default_name: str) -> Dict[str, Any]:
    if not isinstance(raw_port, Mapping):
        raise ValueError("ARG data ports must be JSON objects.")
    port: Dict[str, Any] = {
        "name": normalize_port_name(raw_port.get("name"), default=default_name),
        "data_type": str(raw_port.get("data_type") or "data").strip() or "data",
        "description": str(raw_port.get("description") or raw_port.get("name") or default_name).strip(),
    }
    entity = str(raw_port.get("entity") or "").strip()
    if entity:
        port["entity"] = entity
    return port


def _normalize_provenance_requirement(raw_field: Any, *, default_name: str) -> Dict[str, str]:
    if not isinstance(raw_field, Mapping):
        raise ValueError("ARG provenance requirements must be JSON objects.")
    name = normalize_port_name(raw_field.get("name"), default=default_name)
    description = str(raw_field.get("description") or name).strip()
    return {"name": name, "description": description}


def _normalize_arg_node(raw_node: Any, *, index: int) -> Dict[str, Any]:
    if not isinstance(raw_node, Mapping):
        raise ValueError("ARG nodes must be JSON objects.")
    node_id = normalize_identifier(raw_node.get("node_id"), default=f"node_{index}")
    node_type = normalize_identifier(raw_node.get("node_type") or node_id, default="requirement_node")
    inputs = [
        _normalize_data_port(port, default_name=f"input_{port_index}")
        for port_index, port in enumerate(list(raw_node.get("inputs") or []), start=1)
    ]
    outputs = [
        _normalize_data_port(port, default_name=f"output_{port_index}")
        for port_index, port in enumerate(list(raw_node.get("outputs") or []), start=1)
    ]
    if not outputs:
        outputs = [
            {
                "name": "requirement_output",
                "data_type": "data_requirement",
                "description": "Output required to satisfy this ARG node.",
            }
        ]
    provenance = [
        _normalize_provenance_requirement(field, default_name=f"{node_id}_source")
        for field in list(raw_node.get("provenance_requirements") or [])
    ]
    if not provenance:
        provenance = [
            {
                "name": f"{normalize_port_name(node_id, default='node')}_source",
                "description": "Source artifact supporting this ARG node.",
            }
        ]
    return {
        "node_id": node_id,
        "node_type": node_type,
        "required": bool(raw_node.get("required", True)),
        "description": str(raw_node.get("description") or node_id).strip(),
        "inputs": inputs,
        "outputs": outputs,
        "provenance_requirements": provenance,
    }


def _normalize_join_requirement(raw_join: Any) -> Dict[str, str]:
    if not isinstance(raw_join, Mapping):
        raise ValueError("ARG join requirements must be JSON objects.")
    requirement_kind = str(raw_join.get("requirement_kind") or "other").strip()
    if requirement_kind not in SUPPORTED_JOIN_KINDS:
        requirement_kind = "other"
    return {
        "left_field": normalize_port_name(raw_join.get("left_field"), default="left_field"),
        "right_field": normalize_port_name(raw_join.get("right_field"), default="right_field"),
        "requirement_kind": requirement_kind,
    }


def _normalize_arg_edge(raw_edge: Any, *, index: int, node_ids: set[str]) -> Dict[str, Any] | None:
    if not isinstance(raw_edge, Mapping):
        raise ValueError("ARG edges must be JSON objects.")
    source = normalize_identifier(raw_edge.get("source_node_id"), default="")
    target = normalize_identifier(raw_edge.get("target_node_id"), default="")
    if source not in node_ids or target not in node_ids:
        return None
    relation = str(raw_edge.get("relation") or "depends_on").strip()
    if relation not in SUPPORTED_ARG_RELATIONS:
        relation = "depends_on"
    edge: Dict[str, Any] = {
        "edge_id": normalize_identifier(raw_edge.get("edge_id"), default=f"edge_{index}"),
        "source_node_id": source,
        "target_node_id": target,
        "relation": relation,
        "required": bool(raw_edge.get("required", True)),
    }
    description = str(raw_edge.get("description") or "").strip()
    if description:
        edge["description"] = description
    joins = [
        _normalize_join_requirement(item)
        for item in list(raw_edge.get("join_requirements") or [])
        if isinstance(item, Mapping)
    ]
    if joins:
        edge["join_requirements"] = joins
    return edge


def normalize_lm_analysis_requirement_graph(
    *,
    raw_arg: Any,
    repository_id: str,
    hypothesis_text: str,
    hypothesis_id: str,
    admissibility_report: Mapping[str, Any],
) -> Dict[str, Any]:
    if not isinstance(raw_arg, Mapping):
        raise ValueError("LM response must include analysis_requirement_graph as an object.")
    normalized_repository_id = normalize_identifier(repository_id, default="repository")
    nodes = [
        _normalize_arg_node(raw_node, index=index)
        for index, raw_node in enumerate(list(raw_arg.get("nodes") or []), start=1)
        if isinstance(raw_node, Mapping)
    ]
    if not nodes:
        raise ValueError("LM-authored ARG must contain at least one node.")
    seen_node_ids: set[str] = set()
    unique_nodes: list[Dict[str, Any]] = []
    for node in nodes:
        node_id = str(node["node_id"])
        if node_id in seen_node_ids:
            node["node_id"] = normalize_identifier(f"{node_id}_{len(seen_node_ids) + 1}", default="node")
        seen_node_ids.add(str(node["node_id"]))
        unique_nodes.append(node)
    node_ids = {str(node["node_id"]) for node in unique_nodes}
    edges: list[Dict[str, Any]] = []
    seen_edge_ids: set[str] = set()
    for index, raw_edge in enumerate(list(raw_arg.get("edges") or []), start=1):
        edge = _normalize_arg_edge(raw_edge, index=index, node_ids=node_ids)
        if edge is None:
            continue
        edge_id = str(edge["edge_id"])
        if edge_id in seen_edge_ids:
            edge["edge_id"] = normalize_identifier(f"{edge_id}_{len(seen_edge_ids) + 1}", default="edge")
        seen_edge_ids.add(str(edge["edge_id"]))
        edges.append(edge)
    report_digest = sha256_json(dict(admissibility_report))
    arg_seed = {
        "repository_id": normalized_repository_id,
        "hypothesis_id": hypothesis_id,
        "hypothesis_text": hypothesis_text,
        "nodes": unique_nodes,
        "edges": edges,
    }
    arg: Dict[str, Any] = {
        "schema_version": "analysis_requirement_graph_v1",
        "arg_id": f"arg_lm_{sha256_json(arg_seed)[:24]}",
        "hypothesis_id": normalize_identifier(hypothesis_id, default="hypothesis"),
        "repository_id": normalized_repository_id,
        "hypothesis_text": str(hypothesis_text or "").strip(),
        "objective": str(raw_arg.get("objective") or "Retrieve data artifacts sufficient to evaluate the hypothesis.").strip(),
        "nodes": unique_nodes,
        "edges": edges,
        "provenance": {
            "source_admissibility_report_sha256": report_digest,
            "arg_builder_name": "lm_arg_builder",
            "arg_builder_version": "lm_arg_builder_v1",
        },
    }
    validate_analysis_requirement_graph(arg)
    return arg


def author_analysis_requirement_graph_with_lm(
    *,
    client: Any,
    model: str,
    repository_id: str,
    hypothesis_text: str,
    explicit_constraints: list[Mapping[str, Any]],
    hypothesis_id: str,
    admissibility_report: Mapping[str, Any],
    repository_context: str = "",
    max_output_tokens: int = 8000,
    timeout: float = 180.0,
) -> Dict[str, Any]:
    if client is None:
        raise RuntimeError("client is required for LM ARG authoring; no fallback is available.")
    prompt = build_analysis_requirement_graph_authoring_prompt(
        repository_context=repository_context,
        hypothesis_text=hypothesis_text,
        explicit_constraints=explicit_constraints,
        hypothesis_id=hypothesis_id,
        repository_id=repository_id,
    )
    response = client.responses.create(
        model=model,
        instructions="You produce strict JSON for analysis requirement graph authoring.",
        input=prompt,
        text={"format": {"type": "json_object"}},
        max_output_tokens=max_output_tokens,
        timeout=timeout,
    )
    raw_text = response_text(response)
    if not raw_text:
        raise RuntimeError("LM ARG authoring returned empty output_text.")
    payload = parse_json_object(raw_text)
    raw_arg = payload.get("analysis_requirement_graph")
    arg = normalize_lm_analysis_requirement_graph(
        raw_arg=raw_arg,
        repository_id=repository_id,
        hypothesis_text=hypothesis_text,
        hypothesis_id=hypothesis_id,
        admissibility_report=admissibility_report,
    )
    return {
        "schema_version": "lm_analysis_requirement_graph_authoring_v1",
        "analysis_requirement_graph": arg,
        "notes": [str(item) for item in list(payload.get("notes") or []) if str(item).strip()],
        "model": model,
        "response_id": str(getattr(response, "id", "") or ""),
        "usage": response_usage(response),
    }


def build_lm_authored_arg(
    *,
    client: Any,
    model: str,
    repository_id: str,
    hypothesis_text: str,
    repository_context: str = "",
    source_label: str | None = None,
    constraint_max_output_tokens: int = 4000,
    arg_max_output_tokens: int = 8000,
    timeout: float = 180.0,
) -> Dict[str, Any]:
    authored = author_explicit_constraints_with_lm(
        client=client,
        model=model,
        hypothesis_text=hypothesis_text,
        repository_context=repository_context,
        max_output_tokens=constraint_max_output_tokens,
        timeout=timeout,
    )
    intake = build_hypothesis_intake(
        repository_id=repository_id,
        hypothesis_text=hypothesis_text,
        explicit_constraints=authored["explicit_constraints"],
        source_kind="human_curated",
        source_label=source_label,
        notes="Explicit constraints were authored by an LM from the hypothesis text.",
    )
    admissibility_report = evaluate_hypothesis_admissibility(intake)
    arg_authoring: Dict[str, Any] | None = None
    arg_payload: Dict[str, Any] | None = None
    if str(admissibility_report.get("decision") or "") == "accepted":
        arg_authoring = author_analysis_requirement_graph_with_lm(
            client=client,
            model=model,
            repository_id=repository_id,
            hypothesis_text=hypothesis_text,
            explicit_constraints=authored["explicit_constraints"],
            hypothesis_id=str(intake.get("hypothesis_id") or ""),
            admissibility_report=admissibility_report,
            repository_context=repository_context,
            max_output_tokens=arg_max_output_tokens,
            timeout=timeout,
        )
        arg_payload = dict(arg_authoring["analysis_requirement_graph"])
    return {
        "schema_version": "lm_arg_authoring_result_v2",
        "lm_explicit_constraint_authoring": authored,
        "lm_analysis_requirement_graph_authoring": arg_authoring,
        "hypothesis_intake": intake,
        "hypothesis_admissibility_report": admissibility_report,
        "analysis_requirement_graph": arg_payload,
    }


def load_dotenv_file(path: str | Path) -> None:
    env_path = Path(path).expanduser().resolve()
    if not env_path.exists():
        raise FileNotFoundError(f"dotenv file not found: {env_path}")
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def make_openai_client_from_env() -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is required for LM ARG authoring.") from exc
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing OpenAI configuration. Expected OPENAI_API_KEY.")
    kwargs: Dict[str, str] = {"api_key": api_key}
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    organization = os.environ.get("OPENAI_ORG_ID", "").strip()
    project = os.environ.get("OPENAI_PROJECT", "").strip()
    if base_url:
        kwargs["base_url"] = base_url
    if organization:
        kwargs["organization"] = organization
    if project:
        kwargs["project"] = project
    return OpenAI(**kwargs)


def make_azure_client_from_env() -> Any:
    try:
        from openai import AzureOpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is required for LM ARG authoring.") from exc
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()
    api_key = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
    api_version = (os.environ.get("AZURE_OPENAI_API_VERSION") or "2025-04-01-preview").strip()
    if not endpoint or not api_key:
        raise RuntimeError(
            "Missing Azure OpenAI configuration. Expected AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY."
        )
    return AzureOpenAI(api_key=api_key, api_version=api_version, azure_endpoint=endpoint)


__all__ = [
    "GENERIC_DISCOVERY_NODE_TYPES",
    "SUPPORTED_CONSTRAINT_FIELDS",
    "SUPPORTED_ESTIMANDS",
    "SUPPORTED_ARG_RELATIONS",
    "author_explicit_constraints_with_lm",
    "author_generic_analysis_requirement_graph_with_lm",
    "author_generic_explicit_requirements_with_lm",
    "author_analysis_requirement_graph_with_lm",
    "build_analysis_requirement_graph_authoring_prompt",
    "build_explicit_constraint_authoring_prompt",
    "build_generic_analysis_requirement_graph_authoring_prompt",
    "build_generic_explicit_requirement_authoring_prompt",
    "build_generic_lm_authored_arg",
    "build_lm_authored_arg",
    "load_dotenv_file",
    "make_azure_client_from_env",
    "make_openai_client_from_env",
    "normalize_generic_analysis_requirement_graph",
    "normalize_generic_explicit_requirements",
    "normalize_lm_analysis_requirement_graph",
    "normalize_lm_explicit_constraints",
    "response_usage",
]
