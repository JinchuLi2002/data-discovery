from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from .artifact_support_selection import (
    load_jsonl_records,
    resolve_artifact_selection_policy,
    resolve_artifact_support_policy,
    run_artifact_support_and_selection_block,
)
from .hypothesis_block import run_hypothesis_intake_admissibility_block


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_hex(value: Any) -> str:
    import hashlib

    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(dict(payload)), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _summarize_unsatisfied_targets(selection_result: Mapping[str, Any]) -> list[str]:
    rows: list[str] = []
    for item in list(selection_result.get("unsatisfied_targets") or []):
        if not isinstance(item, Mapping):
            continue
        target_kind = str(item.get("target_kind") or "")
        target_id = str(item.get("target_id") or "")
        if target_kind and target_id:
            rows.append(f"{target_kind}:{target_id}")
    return sorted(rows)


def run_live_hypothesis_against_manifest_index(
    *,
    repository_id: str,
    hypothesis_text: str,
    explicit_constraints: Sequence[Mapping[str, Any]],
    manifest_records: Sequence[Mapping[str, Any]],
    source_kind: str = "human_curated",
    source_label: str | None = None,
    notes: str | None = None,
    hypothesis_id: str | None = None,
    support_policy: Mapping[str, Any] | None = None,
    selection_policy: Mapping[str, Any] | None = None,
    run_label: str = "live_hypothesis",
) -> Dict[str, Any]:
    normalized_support_policy = resolve_artifact_support_policy(support_policy)
    normalized_selection_policy = resolve_artifact_selection_policy(selection_policy)

    front_end = run_hypothesis_intake_admissibility_block(
        repository_id=repository_id,
        hypothesis_text=hypothesis_text,
        explicit_constraints=list(explicit_constraints),
        source_kind=source_kind,
        source_label=source_label,
        notes=notes,
        hypothesis_id=hypothesis_id,
    )
    admissibility_report = front_end["hypothesis_admissibility_report"]
    accepted_arg = front_end["analysis_requirement_graph"]

    support_report: Dict[str, Any] | None = None
    selection_result: Dict[str, Any] | None = None
    selected_relative_paths: list[str] = []
    unsatisfied_targets: list[str] = []

    if str(admissibility_report.get("decision") or "") == "accepted" and isinstance(accepted_arg, Mapping):
        support_and_selection = run_artifact_support_and_selection_block(
            arg_payload=accepted_arg,
            manifest_records=manifest_records,
            support_policy=normalized_support_policy,
            selection_policy=normalized_selection_policy,
        )
        support_report = dict(support_and_selection["artifact_support_report"])
        selection_result = dict(support_and_selection["artifact_selection_result"])
        selected_relative_paths = [
            str(item.get("relative_path") or "")
            for item in list(selection_result.get("selected_artifacts") or [])
            if isinstance(item, Mapping) and str(item.get("relative_path") or "")
        ]
        unsatisfied_targets = _summarize_unsatisfied_targets(selection_result)

    run_summary = {
        "schema_version": "live_hypothesis_run_summary_v1",
        "run_label": str(run_label or "live_hypothesis"),
        "repository_id": str(repository_id or ""),
        "hypothesis_id": str((front_end.get("hypothesis_intake") or {}).get("hypothesis_id") or hypothesis_id or ""),
        "hypothesis_text": str(hypothesis_text or ""),
        "explicit_constraint_count": len(list(explicit_constraints or [])),
        "artifact_manifest_count": len(list(manifest_records)),
        "admissibility_decision": str(admissibility_report.get("decision") or ""),
        "determinacy_status": str(admissibility_report.get("determinacy_status") or ""),
        "clarification_request_count": len(list(admissibility_report.get("clarification_requests") or [])),
        "selection_decision": str((selection_result or {}).get("decision") or "not_run"),
        "selected_relative_paths": selected_relative_paths,
        "selected_artifact_count": len(selected_relative_paths),
        "unsatisfied_targets": unsatisfied_targets,
        "arg_id": str((accepted_arg or {}).get("arg_id") or ""),
        "arg_node_count": len(list((accepted_arg or {}).get("nodes") or [])),
        "arg_edge_count": len(list((accepted_arg or {}).get("edges") or [])),
        "support_policy_name": str(normalized_support_policy.get("policy_name") or ""),
        "support_policy_version": str(normalized_support_policy.get("policy_version") or ""),
        "support_policy_sha256": _sha256_hex(normalized_support_policy),
        "selection_policy_name": str(normalized_selection_policy.get("policy_name") or ""),
        "selection_policy_version": str(normalized_selection_policy.get("policy_version") or ""),
        "selection_policy_sha256": _sha256_hex(normalized_selection_policy),
    }

    return {
        "schema_version": "live_hypothesis_run_v1",
        "run_label": str(run_label or "live_hypothesis"),
        "hypothesis_intake": dict(front_end["hypothesis_intake"]),
        "hypothesis_admissibility_report": dict(admissibility_report),
        "analysis_requirement_graph": dict(accepted_arg) if isinstance(accepted_arg, Mapping) else None,
        "artifact_support_report": support_report,
        "artifact_selection_result": selection_result,
        "run_summary": run_summary,
        "provenance": {
            "runner_name": "live_hypothesis_runner",
            "runner_version": "live_hypothesis_runner_v1",
            "support_policy_sha256": _sha256_hex(normalized_support_policy),
            "selection_policy_sha256": _sha256_hex(normalized_selection_policy),
        },
    }


def write_live_hypothesis_run_outputs(
    *,
    output_dir: str | Path,
    run_payload: Mapping[str, Any],
) -> Dict[str, str]:
    resolved_output_dir = Path(output_dir).expanduser().resolve()
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "output_dir": str(resolved_output_dir),
        "live_hypothesis_manifest_path": str(resolved_output_dir / "live_hypothesis_manifest.json"),
        "hypothesis_intake_path": str(resolved_output_dir / "hypothesis_intake.json"),
        "hypothesis_admissibility_report_path": str(resolved_output_dir / "hypothesis_admissibility_report.json"),
        "analysis_requirement_graph_path": str(resolved_output_dir / "analysis_requirement_graph.json"),
        "artifact_support_report_path": str(resolved_output_dir / "artifact_support_report.json"),
        "artifact_selection_result_path": str(resolved_output_dir / "artifact_selection_result.json"),
        "run_summary_path": str(resolved_output_dir / "run_summary.json"),
    }

    _write_json(
        Path(paths["live_hypothesis_manifest_path"]),
        {
            "schema_version": "live_hypothesis_manifest_v1",
            "run_label": str(run_payload.get("run_label") or ""),
            "provenance": dict(run_payload.get("provenance") or {}),
        },
    )
    _write_json(Path(paths["hypothesis_intake_path"]), dict(run_payload.get("hypothesis_intake") or {}))
    _write_json(
        Path(paths["hypothesis_admissibility_report_path"]),
        dict(run_payload.get("hypothesis_admissibility_report") or {}),
    )
    if isinstance(run_payload.get("analysis_requirement_graph"), Mapping):
        _write_json(Path(paths["analysis_requirement_graph_path"]), dict(run_payload["analysis_requirement_graph"]))
    if isinstance(run_payload.get("artifact_support_report"), Mapping):
        _write_json(Path(paths["artifact_support_report_path"]), dict(run_payload["artifact_support_report"]))
    if isinstance(run_payload.get("artifact_selection_result"), Mapping):
        _write_json(Path(paths["artifact_selection_result_path"]), dict(run_payload["artifact_selection_result"]))
    _write_json(Path(paths["run_summary_path"]), dict(run_payload.get("run_summary") or {}))
    return paths


__all__ = [
    "run_live_hypothesis_against_manifest_index",
    "write_live_hypothesis_run_outputs",
    "load_jsonl_records",
]
