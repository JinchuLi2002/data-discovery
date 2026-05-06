from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from .artifact_support_selection import load_jsonl_records
from .dataset_index import build_phase1_dataset_index
from .live_hypothesis_runner import (
    run_live_hypothesis_against_manifest_index,
    write_live_hypothesis_run_outputs,
)
from .lm_arg_authoring import build_generic_lm_authored_arg, build_lm_authored_arg


def build_artifact_index(
    *,
    repository_root: str | Path,
    output_dir: str | Path,
    repository_metadata_config: str | Path | None = None,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Build deterministic artifact manifests for a repository folder.

    `repository_metadata_config` is optional repository-level metadata, such as
    declared WSI-to-patient linkage files. It must be provenance-backed input
    data, not hypothesis-specific file boosts.
    """

    return build_phase1_dataset_index(
        dataset_root=repository_root,
        output_dir=output_dir,
        show_progress=show_progress,
        linkage_overrides_path=repository_metadata_config,
    )


def load_manifest_records(manifest_path: str | Path) -> list[Dict[str, Any]]:
    return load_jsonl_records(manifest_path)


def discover_for_hypothesis(
    *,
    repository_id: str,
    hypothesis_text: str,
    explicit_constraints: Sequence[Mapping[str, Any]],
    manifest_path: str | Path,
    output_dir: str | Path | None = None,
    source_label: str | None = None,
    support_policy: Mapping[str, Any] | None = None,
    selection_policy: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run hypothesis -> ARG -> manifest support -> greedy selection."""

    manifest_records = load_manifest_records(manifest_path)
    run_payload = run_live_hypothesis_against_manifest_index(
        repository_id=repository_id,
        hypothesis_text=hypothesis_text,
        explicit_constraints=explicit_constraints,
        manifest_records=manifest_records,
        source_kind="human_curated",
        source_label=source_label,
        support_policy=support_policy,
        selection_policy=selection_policy,
    )
    if output_dir is not None:
        run_payload["output_paths"] = write_live_hypothesis_run_outputs(
            output_dir=output_dir,
            run_payload=run_payload,
        )
    return run_payload


def discover_for_hypothesis_with_lm_arg(
    *,
    client: Any,
    model: str,
    repository_id: str,
    hypothesis_text: str,
    manifest_path: str | Path,
    manifest_records: Sequence[Mapping[str, Any]] | None = None,
    output_dir: str | Path | None = None,
    repository_context: str = "",
    source_label: str | None = None,
    support_policy: Mapping[str, Any] | None = None,
    selection_policy: Mapping[str, Any] | None = None,
    discovery_profile: str = "generic",
    constraint_max_output_tokens: int = 12000,
    arg_max_output_tokens: int = 24000,
    timeout: float = 420.0,
) -> Dict[str, Any]:
    """Use an LM to author retrieval requirements and an ARG, then run deterministic retrieval.

    The default `generic` profile uses domain-agnostic retrieval requirements.
    The legacy `clinical` profile retains the older explicit-constraint gate.
    File scoring and greedy selection remain deterministic in both profiles.
    """

    profile = str(discovery_profile or "generic").strip().lower()
    if profile == "generic":
        front_end = build_generic_lm_authored_arg(
            client=client,
            model=model,
            repository_id=repository_id,
            hypothesis_text=hypothesis_text,
            repository_context=repository_context,
            source_label=source_label,
            constraint_max_output_tokens=constraint_max_output_tokens,
            arg_max_output_tokens=arg_max_output_tokens,
            timeout=timeout,
        )
    elif profile == "clinical":
        front_end = build_lm_authored_arg(
            client=client,
            model=model,
            repository_id=repository_id,
            hypothesis_text=hypothesis_text,
            repository_context=repository_context,
            source_label=source_label,
            constraint_max_output_tokens=constraint_max_output_tokens,
            arg_max_output_tokens=arg_max_output_tokens,
            timeout=timeout,
        )
        front_end["discovery_profile"] = "clinical"
    else:
        raise ValueError("discovery_profile must be either 'generic' or 'clinical'.")

    intake_dict = dict(front_end["hypothesis_intake"])
    lm_arg_authoring_record = {
        "schema_version": "lm_arg_authoring_record_v2",
        "discovery_profile": str(front_end.get("discovery_profile") or profile),
        "explicit_constraint_authoring": front_end.get("lm_explicit_constraint_authoring"),
        "analysis_requirement_graph_authoring": front_end.get("lm_analysis_requirement_graph_authoring"),
        "generic_explicit_requirement_authoring": front_end.get("lm_generic_explicit_requirement_authoring"),
        "generic_analysis_requirement_graph_authoring": front_end.get(
            "lm_generic_analysis_requirement_graph_authoring"
        ),
    }
    admissibility = dict(front_end["hypothesis_admissibility_report"])
    arg_payload = front_end.get("analysis_requirement_graph")
    if str(admissibility.get("decision") or "") != "accepted" or not isinstance(arg_payload, Mapping):
        run_payload = {
            "schema_version": "live_hypothesis_run_v1",
            "run_label": "live_hypothesis_lm_arg",
            "hypothesis_intake": front_end["hypothesis_intake"],
            "hypothesis_admissibility_report": admissibility,
            "analysis_requirement_graph": arg_payload if isinstance(arg_payload, Mapping) else None,
            "artifact_support_report": None,
            "artifact_selection_result": None,
            "run_summary": {
                "schema_version": "live_hypothesis_run_summary_v1",
                "run_label": "live_hypothesis_lm_arg",
                "repository_id": repository_id,
                "hypothesis_id": str(intake_dict.get("hypothesis_id") or ""),
                "hypothesis_text": hypothesis_text,
                "discovery_profile": str(front_end.get("discovery_profile") or profile),
                "admissibility_decision": str(admissibility.get("decision") or ""),
                "selection_decision": "not_run",
                "selected_relative_paths": [],
                "selected_artifact_count": 0,
                "unsatisfied_targets": [],
            },
            "provenance": {
                "runner_name": "data_discovery_lm_arg_runner",
                "runner_version": "data_discovery_lm_arg_runner_v1",
            },
            "lm_arg_authoring": {
                **lm_arg_authoring_record,
            },
        }
    else:
        from .artifact_support_selection import run_artifact_support_and_selection_block

        loaded_manifest_records = (
            [dict(item) for item in manifest_records]
            if manifest_records is not None
            else load_manifest_records(manifest_path)
        )
        support_and_selection = run_artifact_support_and_selection_block(
            arg_payload=arg_payload,
            manifest_records=loaded_manifest_records,
            support_policy=support_policy,
            selection_policy=selection_policy,
        )
        selection_result = dict(support_and_selection["artifact_selection_result"])
        selected_relative_paths = [
            str(item.get("relative_path") or "")
            for item in list(selection_result.get("selected_artifacts") or [])
            if isinstance(item, Mapping) and str(item.get("relative_path") or "")
        ]
        run_payload = {
            "schema_version": "live_hypothesis_run_v1",
            "run_label": "live_hypothesis_lm_arg",
            "hypothesis_intake": front_end["hypothesis_intake"],
            "hypothesis_admissibility_report": admissibility,
            "analysis_requirement_graph": dict(arg_payload),
            "artifact_support_report": dict(support_and_selection["artifact_support_report"]),
            "artifact_selection_result": selection_result,
            "run_summary": {
                "schema_version": "live_hypothesis_run_summary_v1",
                "run_label": "live_hypothesis_lm_arg",
                "repository_id": repository_id,
                "hypothesis_id": str(intake_dict.get("hypothesis_id") or ""),
                "hypothesis_text": hypothesis_text,
                "discovery_profile": str(front_end.get("discovery_profile") or profile),
                "explicit_constraint_count": len(list(intake_dict.get("explicit_constraints") or [])),
                "generic_requirement_count": sum(
                    len(list(dict(intake_dict.get("generic_explicit_requirements") or {}).get(section) or []))
                    for section in (
                        "entities",
                        "identifiers",
                        "measurements",
                        "features",
                        "labels",
                        "modalities",
                        "time_axes",
                    )
                ),
                "artifact_manifest_count": len(loaded_manifest_records),
                "admissibility_decision": str(admissibility.get("decision") or ""),
                "selection_decision": str(selection_result.get("decision") or ""),
                "selected_relative_paths": selected_relative_paths,
                "selected_artifact_count": len(selected_relative_paths),
                "unsatisfied_targets": list(selection_result.get("unsatisfied_targets") or []),
            },
            "provenance": {
                "runner_name": "data_discovery_lm_arg_runner",
                "runner_version": "data_discovery_lm_arg_runner_v1",
            },
            "lm_arg_authoring": {
                **lm_arg_authoring_record,
            },
        }
    if output_dir is not None:
        run_payload["output_paths"] = write_live_hypothesis_run_outputs(
            output_dir=output_dir,
            run_payload=run_payload,
        )
        output_path = Path(output_dir).expanduser().resolve() / "lm_arg_authoring.json"
        output_path.write_text(
            __import__("json").dumps(run_payload["lm_arg_authoring"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        run_payload["output_paths"]["lm_arg_authoring_path"] = str(output_path)
    return run_payload

