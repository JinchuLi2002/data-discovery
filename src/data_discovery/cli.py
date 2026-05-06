from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import build_artifact_index
from .api import discover_for_hypothesis_with_lm_arg
from .lm_arg_authoring import load_dotenv_file, make_openai_client_from_env


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deterministic data discovery utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_index = subparsers.add_parser("build-index", help="Build artifact manifests for a repository root.")
    build_index.add_argument("--repository-root", required=True)
    build_index.add_argument("--output-dir", required=True)
    build_index.add_argument("--repository-metadata-config", default="")
    build_index.add_argument("--no-progress", action="store_true")

    lm_discover = subparsers.add_parser("discover-lm-arg", help="Run hypothesis discovery with LM-authored ARG inputs.")
    lm_discover.add_argument("--repository-id", required=True)
    lm_discover.add_argument("--hypothesis-text", required=True)
    lm_discover.add_argument("--manifest-path", required=True)
    lm_discover.add_argument("--output-dir", required=True)
    lm_discover.add_argument("--model", default="gpt-5-mini")
    lm_discover.add_argument("--repository-context", default="")
    lm_discover.add_argument("--discovery-profile", choices=["generic", "clinical"], default="generic")
    lm_discover.add_argument("--env-path", default="")
    lm_discover.add_argument("--constraint-max-output-tokens", type=int, default=12000)
    lm_discover.add_argument("--arg-max-output-tokens", type=int, default=24000)
    lm_discover.add_argument("--timeout", type=float, default=420.0)

    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "build-index":
        result = build_artifact_index(
            repository_root=Path(args.repository_root),
            output_dir=Path(args.output_dir),
            repository_metadata_config=Path(args.repository_metadata_config) if args.repository_metadata_config else None,
            show_progress=not bool(args.no_progress),
        )
    elif args.command == "discover-lm-arg":
        if args.env_path:
            load_dotenv_file(args.env_path)
        client = make_openai_client_from_env()
        result = discover_for_hypothesis_with_lm_arg(
            client=client,
            model=args.model,
            repository_id=args.repository_id,
            hypothesis_text=args.hypothesis_text,
            repository_context=args.repository_context,
            discovery_profile=args.discovery_profile,
            manifest_path=Path(args.manifest_path),
            output_dir=Path(args.output_dir),
            constraint_max_output_tokens=args.constraint_max_output_tokens,
            arg_max_output_tokens=args.arg_max_output_tokens,
            timeout=args.timeout,
        )
    else:
        raise ValueError(f"Unsupported command: {args.command}")

    print(json.dumps(result.get("run_summary", result.get("summary", result)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
