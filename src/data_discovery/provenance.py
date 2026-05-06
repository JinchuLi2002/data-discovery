from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict


def canonical_json(value: Any) -> str:
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_text(canonical_json(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in sorted(value.items(), key=lambda row: str(row[0]))}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        rendered = [_json_safe(item) for item in value]
        return sorted(rendered, key=canonical_json)
    return str(value)


def read_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return payload


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_json_safe(payload), sort_keys=True, ensure_ascii=False))
        handle.write("\n")


def empty_lm_usage_summary() -> Dict[str, int]:
    return {
        "request_count": 0,
        "cache_hit_count": 0,
        "live_request_count": 0,
        "requests_with_usage_count": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }


def _usage_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        raw = value.strip()
        if raw:
            try:
                return int(raw)
            except ValueError:
                return 0
    return 0


def extract_lm_usage_payload(lm_client: Any) -> Dict[str, Any] | None:
    raw_usage = getattr(lm_client, "last_usage", None)
    if not isinstance(raw_usage, dict):
        return None
    payload = _json_safe(copy.deepcopy(raw_usage))
    return payload if isinstance(payload, dict) else None


def merge_lm_usage_summaries(values: Any) -> Dict[str, int]:
    merged = empty_lm_usage_summary()
    rows = values if isinstance(values, list) else [values]
    for item in rows:
        if not isinstance(item, dict):
            continue
        for key in list(merged.keys()):
            merged[key] += _usage_int(item.get(key))
    return merged


def summarize_lm_usage_tree(value: Any) -> Dict[str, int]:
    records: list[Dict[str, Any]] = []
    seen_signatures: set[tuple[str, str, str, str]] = set()

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if "lm_usage" in node:
                signature = (
                    str(node.get("cache_key") or ""),
                    str(node.get("prompt_path") or ""),
                    str(node.get("raw_path") or ""),
                    str(node.get("prompt_digest") or ""),
                )
                if any(signature):
                    if signature in seen_signatures:
                        pass
                    else:
                        seen_signatures.add(signature)
                        records.append(
                            {
                                "cache_hit": bool(node.get("cache_hit")),
                                "lm_usage": copy.deepcopy(node.get("lm_usage"))
                                if isinstance(node.get("lm_usage"), dict)
                                else None,
                            }
                        )
                else:
                    records.append(
                        {
                            "cache_hit": bool(node.get("cache_hit")),
                            "lm_usage": copy.deepcopy(node.get("lm_usage"))
                            if isinstance(node.get("lm_usage"), dict)
                            else None,
                        }
                    )
            for child in node.values():
                visit(child)
            return
        if isinstance(node, list):
            for item in node:
                visit(item)

    visit(value)

    summary = empty_lm_usage_summary()
    summary["request_count"] = len(records)
    for record in records:
        if bool(record.get("cache_hit")):
            summary["cache_hit_count"] += 1
        else:
            summary["live_request_count"] += 1
        usage = record.get("lm_usage")
        if not isinstance(usage, dict):
            continue
        summary["requests_with_usage_count"] += 1
        summary["input_tokens"] += _usage_int(usage.get("input_tokens"))
        summary["output_tokens"] += _usage_int(usage.get("output_tokens"))
        total_tokens = _usage_int(usage.get("total_tokens"))
        if total_tokens == 0:
            total_tokens = _usage_int(usage.get("input_tokens")) + _usage_int(usage.get("output_tokens"))
        summary["total_tokens"] += total_tokens
    return summary


def summarize_lm_usage_artifacts(root: Path) -> Dict[str, int]:
    summary = empty_lm_usage_summary()
    if not root.exists():
        return summary

    prompt_payloads: Dict[str, Dict[str, Any]] = {}
    for prompt_path in sorted(root.rglob("*.prompt.json")):
        try:
            prompt_payload = read_json(prompt_path)
        except Exception:
            continue
        key = str(prompt_path.relative_to(root).as_posix())
        if key.endswith(".prompt.json"):
            key = key[: -len(".prompt.json")]
        prompt_payloads[key] = prompt_payload

    for raw_path in sorted(root.rglob("*.raw.json")):
        key = str(raw_path.relative_to(root).as_posix())
        if key.endswith(".raw.json"):
            key = key[: -len(".raw.json")]
        prompt_payload = prompt_payloads.get(key)
        if not isinstance(prompt_payload, dict):
            continue
        summary["request_count"] += 1
        if bool(prompt_payload.get("cache_hit")):
            summary["cache_hit_count"] += 1
        else:
            summary["live_request_count"] += 1
        try:
            raw_payload = read_json(raw_path)
        except Exception:
            continue
        usage = raw_payload.get("lm_usage")
        if not isinstance(usage, dict):
            continue
        summary["requests_with_usage_count"] += 1
        summary["input_tokens"] += _usage_int(usage.get("input_tokens"))
        summary["output_tokens"] += _usage_int(usage.get("output_tokens"))
        total_tokens = _usage_int(usage.get("total_tokens"))
        if total_tokens == 0:
            total_tokens = _usage_int(usage.get("input_tokens")) + _usage_int(usage.get("output_tokens"))
        summary["total_tokens"] += total_tokens
    return summary


def safe_call_id_token(value: str) -> str:
    token = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in str(value or ""))
    token = token.strip("._-")
    return token[:80] or "task"


def relative_to_root(path: Path, *, root: Path) -> str:
    resolved_path = path.expanduser().resolve()
    resolved_root = root.expanduser().resolve()
    try:
        return str(resolved_path.relative_to(resolved_root).as_posix())
    except ValueError:
        return str(resolved_path)


def _load_cache_map(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    cache_map: Dict[str, Any] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            cache_key = str(row.get("cache_key") or "").strip()
            if cache_key:
                cache_map[cache_key] = copy.deepcopy(row.get("response"))
    return cache_map


def _append_cache_entry(path: Path, *, cache_key: str, model: Dict[str, Any], response: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "cache_key": cache_key,
                    "model": _json_safe(model),
                    "response": _json_safe(response),
                },
                sort_keys=True,
                ensure_ascii=False,
            )
        )
        handle.write("\n")


def _write_prompt_artifact(
    *,
    prompt_path: Path,
    stage_name: str,
    call_id: str,
    model: Dict[str, Any],
    cache_key: str,
    prompt_digest: str,
    cache_hit: bool,
    system_prompt: str,
    user_prompt: str,
    response_schema_name: str | None = None,
    response_schema: Dict[str, Any] | None = None,
    response_mode: str = "json",
) -> None:
    write_json(
        prompt_path,
        {
            "stage_name": stage_name,
            "call_id": call_id,
            "model": dict(model),
            "cache_key": cache_key,
            "prompt_digest": prompt_digest,
            "cache_hit": bool(cache_hit),
            "response_mode": response_mode,
            "response_schema_name": response_schema_name,
            "response_schema": copy.deepcopy(response_schema) if isinstance(response_schema, dict) else None,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        },
    )


def call_lm_json_with_cache(
    *,
    bundle_dir: Path,
    stage_name: str,
    cache_filename: str,
    prompt_subdir: str,
    lm_client: Any,
    model: Dict[str, Any],
    replay_mode: bool,
    call_id: str,
    system_prompt: str,
    user_prompt: str,
    response_schema_name: str | None = None,
    response_schema: Dict[str, Any] | None = None,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    artifacts_dir = bundle_dir / "artifacts"
    prompt_digest = sha256_json(
        {
            "stage_name": stage_name,
            "model": model,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response_schema_name": response_schema_name,
            "response_schema": response_schema if isinstance(response_schema, dict) else None,
        }
    )
    cache_key = sha256_text(f"{stage_name}::{call_id}::{prompt_digest}")
    cache_path = artifacts_dir / cache_filename
    prompt_path = artifacts_dir / prompt_subdir / f"{call_id}.prompt.json"
    raw_path = artifacts_dir / prompt_subdir / f"{call_id}.raw.json"
    cache_map = _load_cache_map(cache_path)
    usage_payload: Dict[str, Any] | None = None

    cache_hit = cache_key in cache_map
    _write_prompt_artifact(
        prompt_path=prompt_path,
        stage_name=stage_name,
        call_id=call_id,
        model=model,
        cache_key=cache_key,
        prompt_digest=prompt_digest,
        cache_hit=bool(cache_hit),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_schema_name=response_schema_name,
        response_schema=response_schema,
        response_mode="json",
    )
    if cache_hit:
        parsed = cache_map[cache_key]
        if not isinstance(parsed, dict):
            raise ValueError(f"Cached {stage_name} response for {call_id!r} is not a JSON object")
    else:
        if replay_mode:
            raise RuntimeError(
                f"Replay mode is enabled and no cached response exists for {stage_name} call '{call_id}'."
            )
        schema_enabled = bool(response_schema_name) and isinstance(response_schema, dict)
        if schema_enabled and hasattr(lm_client, "complete_json_schema"):
            try:
                raw_response = lm_client.complete_json_schema(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=dict(model),
                    schema_name=str(response_schema_name),
                    schema=copy.deepcopy(response_schema),
                )
            except Exception as exc:
                write_json(
                    raw_path,
                    {
                        "error": {"type": exc.__class__.__name__, "message": str(exc)},
                        "lm_usage": extract_lm_usage_payload(lm_client),
                        "response_text": str(getattr(exc, "response_text", "") or ""),
                        "response_fragments": copy.deepcopy(getattr(exc, "response_fragments", None)),
                    },
                )
                raise
        else:
            try:
                raw_response = lm_client.complete_json(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=dict(model),
                )
            except Exception as exc:
                write_json(
                    raw_path,
                    {
                        "error": {"type": exc.__class__.__name__, "message": str(exc)},
                        "lm_usage": extract_lm_usage_payload(lm_client),
                        "response_text": str(getattr(exc, "response_text", "") or ""),
                        "response_fragments": copy.deepcopy(getattr(exc, "response_fragments", None)),
                    },
                )
                raise
        if isinstance(raw_response, str):
            decoded = json.loads(raw_response)
            if not isinstance(decoded, dict):
                raise ValueError(f"{stage_name} LM response decoded to non-object payload")
            parsed = decoded
        elif isinstance(raw_response, dict):
            parsed = raw_response
        else:
            raise ValueError(f"{stage_name} LM response must be a JSON object or JSON string")
        usage_payload = extract_lm_usage_payload(lm_client)
        _append_cache_entry(cache_path, cache_key=cache_key, model=model, response=parsed)

    write_json(raw_path, {"response": copy.deepcopy(parsed), "lm_usage": copy.deepcopy(usage_payload)})
    return copy.deepcopy(parsed), {
        "cache_hit": bool(cache_hit),
        "cache_key": cache_key,
        "lm_usage": copy.deepcopy(usage_payload),
        "prompt_digest": prompt_digest,
        "prompt_path": str(relative_to_root(prompt_path, root=bundle_dir)),
        "raw_path": str(relative_to_root(raw_path, root=bundle_dir)),
    }


def call_lm_text_with_cache(
    *,
    bundle_dir: Path,
    stage_name: str,
    cache_filename: str,
    prompt_subdir: str,
    lm_client: Any,
    model: Dict[str, Any],
    replay_mode: bool,
    call_id: str,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, Dict[str, Any]]:
    artifacts_dir = bundle_dir / "artifacts"
    prompt_digest = sha256_json(
        {
            "stage_name": stage_name,
            "model": model,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response_mode": "text",
        }
    )
    cache_key = sha256_text(f"{stage_name}::{call_id}::{prompt_digest}")
    cache_path = artifacts_dir / cache_filename
    prompt_path = artifacts_dir / prompt_subdir / f"{call_id}.prompt.json"
    raw_path = artifacts_dir / prompt_subdir / f"{call_id}.raw.json"
    cache_map = _load_cache_map(cache_path)
    usage_payload: Dict[str, Any] | None = None

    cache_hit = cache_key in cache_map
    _write_prompt_artifact(
        prompt_path=prompt_path,
        stage_name=stage_name,
        call_id=call_id,
        model=model,
        cache_key=cache_key,
        prompt_digest=prompt_digest,
        cache_hit=bool(cache_hit),
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_mode="text",
    )
    if cache_hit:
        cached = cache_map[cache_key]
        if not isinstance(cached, str):
            raise ValueError(f"Cached {stage_name} response for {call_id!r} is not text")
        response_text = cached
    else:
        if replay_mode:
            raise RuntimeError(
                f"Replay mode is enabled and no cached response exists for {stage_name} call '{call_id}'."
            )
        if not hasattr(lm_client, "complete_text"):
            raise ValueError(f"{stage_name} LM client does not support complete_text")
        try:
            response_text = str(
                lm_client.complete_text(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=dict(model),
                )
            )
        except Exception as exc:
            write_json(
                raw_path,
                {
                    "error": {"type": exc.__class__.__name__, "message": str(exc)},
                    "lm_usage": extract_lm_usage_payload(lm_client),
                    "response_text": str(getattr(exc, "response_text", "") or ""),
                    "response_fragments": copy.deepcopy(getattr(exc, "response_fragments", None)),
                },
            )
            raise
        usage_payload = extract_lm_usage_payload(lm_client)
        _append_cache_entry(cache_path, cache_key=cache_key, model=model, response=response_text)

    write_json(raw_path, {"response_text": response_text, "lm_usage": copy.deepcopy(usage_payload)})
    return response_text, {
        "cache_hit": bool(cache_hit),
        "cache_key": cache_key,
        "lm_usage": copy.deepcopy(usage_payload),
        "prompt_digest": prompt_digest,
        "prompt_path": str(relative_to_root(prompt_path, root=bundle_dir)),
        "raw_path": str(relative_to_root(raw_path, root=bundle_dir)),
    }
