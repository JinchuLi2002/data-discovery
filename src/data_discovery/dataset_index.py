from __future__ import annotations

import csv
import json
import mimetypes
import os
import re
import tarfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple
from xml.etree import ElementTree

from .provenance import canonical_json, sha256_file, sha256_text, write_json

_IGNORED_BASENAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
_IGNORED_DIRNAMES = {"__MACOSX", ".ipynb_checkpoints", "__pycache__"}

_SPREADSHEET_SUFFIXES = {".xlsx", ".xlsm", ".xltx", ".xltm"}
_DELIMITED_SUFFIXES = {".csv", ".tsv"}
_TEXT_SUFFIXES = {
    ".html",
    ".htm",
    ".json",
    ".log",
    ".md",
    ".py",
    ".sql",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}
_ARCHIVE_SUFFIXES = {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz"}
_IMAGE_SUFFIXES = {
    ".jpeg",
    ".jpg",
    ".ndpi",
    ".ome.tif",
    ".ome.tiff",
    ".png",
    ".svs",
    ".tif",
    ".tiff",
}
_WSI_SUFFIXES = {".ndpi", ".ome.tif", ".ome.tiff", ".svs", ".tif", ".tiff"}
_METADATA_MEDIA_CATEGORIES = {"spreadsheet", "delimited_text", "text"}
_MAX_NEARBY_METADATA_CANDIDATES = 12
_MAX_SLIDE_IDENTIFIER_CANDIDATES = 24
_CONFIGURED_METADATA_DISTANCE = 999_999
_WSI_LINKAGE_OVERRIDE_SCHEMA_VERSION = "wsi_patient_linkage_overrides_v1"
_WSI_PATIENT_LINKAGE_SCHEMA_VERSION = "wsi_patient_linkage_v1"
_WSI_PATIENT_LINKAGE_SUMMARY_SCHEMA_VERSION = "wsi_patient_linkage_summary_v1"
_WSI_PATIENT_LINKAGE_MANIFEST_SCHEMA_VERSION = "wsi_patient_linkage_manifest_summary_v1"
_METADATA_LINKAGE_ROLES = {
    "configured_patient_slide_join_candidate",
    "patient_slide_join_candidate",
    "patient_metadata_candidate",
    "slide_metadata_candidate",
    "nearby_metadata_candidate",
}

_DEFAULT_MAX_TEXT_CHARS = 2000
_DEFAULT_MAX_TEXT_LINES = 20
_DEFAULT_MAX_TABULAR_ROWS = 5
_DEFAULT_MAX_TABULAR_COLUMNS = 12
_DEFAULT_MAX_CELL_CHARS = 160
_DEFAULT_MAX_SHEETS = 8
_DEFAULT_MAX_ARCHIVE_MEMBERS = 40
_DEFAULT_LLM_FRIENDLY_MEDIA_CATEGORIES = ("text", "delimited_text", "spreadsheet")
_DEFAULT_TEXT_TABLE_SNIFF_CHARS = 4096
_DEFAULT_TEXT_TABLE_SNIFF_LINES = 12
_DEFAULT_TEXT_TABLE_SNIFF_LINE_CHARS = 12000
_TEXT_TABLE_SNIFF_SUFFIXES = {".txt", ".log"}
_TEXT_TABLE_DELIMITER_CANDIDATES: Tuple[Tuple[str, str], ...] = (
    ("\t", "tab"),
    (",", "comma"),
    (";", "semicolon"),
    ("|", "pipe"),
)
_SEMANTIC_PATH_TAGS: Mapping[str, str] = {
    "annotation": "annotation",
    "annotations": "annotation",
    "classifiers": "classifier",
    "clinical": "clinical",
    "clinical_data": "clinical",
    "image": "imaging",
    "images": "imaging",
    "institutional": "institutional",
    "papillary": "papillary",
    "public": "public",
    "qmif": "qmif",
    "tcga": "tcga",
}
_DEFAULT_MAX_ROW_IDENTIFIER_SCAN_ROWS = 15000
_DEFAULT_MAX_LEXICAL_ENTITY_COUNT = 20000
_DEFAULT_MAX_EVIDENCE_ROW_IDENTIFIERS = 12
_SYMBOL_LIKE_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{1,31}$")
_IDENTIFIER_LIKE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{1,63}$")
_TCGA_PATIENT_BARCODE_PATTERN = re.compile(r"\b(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})\b", flags=re.IGNORECASE)
_TCGA_WSI_BARCODE_PATTERN = re.compile(
    r"\b(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?:-[A-Z0-9]{2,4}){1,6})\b",
    flags=re.IGNORECASE,
)
_TCGA_FILENAME_LINKAGE_RULE_ID = "tcga_wsi_filename_barcode"
_TCGA_FILENAME_LINKAGE_SOURCE = "derived_from_tcga_wsi_filename_barcode"


def _progress_iter(iterable: Iterator[Path], *, enabled: bool, desc: str) -> Iterator[Path]:
    if not enabled:
        yield from iterable
        return
    try:
        from tqdm import tqdm  # type: ignore
    except Exception:
        yield from iterable
        return
    yield from tqdm(iterable, desc=desc, unit="file")


def _normalize_media_category_filter(value: Sequence[str] | None) -> List[str]:
    if value is None:
        return []
    normalized = sorted(
        {
            str(item).strip()
            for item in value
            if str(item).strip()
        }
    )
    return normalized


def _should_skip_name(name: str, *, is_dir: bool) -> bool:
    if name in _IGNORED_BASENAMES:
        return True
    if is_dir and name in _IGNORED_DIRNAMES:
        return True
    return False


def _iter_dataset_files(dataset_root: Path) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(dataset_root):
        dirnames[:] = sorted(
            [name for name in dirnames if not _should_skip_name(name, is_dir=True)],
            key=str.lower,
        )
        for filename in sorted(
            [name for name in filenames if not _should_skip_name(name, is_dir=False)],
            key=str.lower,
        ):
            yield (Path(dirpath) / filename).resolve()


def _combined_suffix(path: Path) -> str:
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if len(suffixes) >= 2 and suffixes[-2:] in ([".ome", ".tif"], [".ome", ".tiff"]):
        return "".join(suffixes[-2:])
    if len(suffixes) >= 2 and suffixes[-2:] in ([".tar", ".gz"], [".tar", ".bz2"], [".tar", ".xz"]):
        return "".join(suffixes[-2:])
    return suffixes[-1] if suffixes else ""


def _normalized_suffixes(path: Path) -> List[str]:
    combined_suffix = _combined_suffix(path)
    if combined_suffix in {".ome.tif", ".ome.tiff", ".tar.gz", ".tar.bz2", ".tar.xz"}:
        if combined_suffix.startswith(".ome."):
            return [".ome", path.suffix.lower()]
        return [".tar", path.suffix.lower()]
    if path.suffix:
        return [path.suffix.lower()]
    return []


def _is_wsi_inventory_record(inventory_record: Mapping[str, Any]) -> bool:
    if bool(inventory_record.get("is_wsi_directory")):
        return True
    if str(inventory_record.get("media_category") or "") != "image":
        return False
    combined_suffix = str(inventory_record.get("combined_suffix") or "").lower()
    suffix = str(inventory_record.get("suffix") or "").lower()
    return combined_suffix in _WSI_SUFFIXES or suffix in _WSI_SUFFIXES


def _slide_identifier_from_path(relative_path: str) -> str:
    stem = Path(str(relative_path or "")).name
    for suffix in sorted(_WSI_SUFFIXES, key=len, reverse=True):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return _normalize_name(stem, default="slide")


def _slide_identifier_candidates_for_record(inventory_record: Mapping[str, Any]) -> List[Dict[str, Any]]:
    if not _is_wsi_inventory_record(inventory_record):
        return []
    raw_candidates: List[Tuple[str, str]] = []
    if bool(inventory_record.get("is_wsi_directory")):
        for raw_value in list(inventory_record.get("slide_identifier_values") or [])[:_MAX_SLIDE_IDENTIFIER_CANDIDATES]:
            raw_candidates.append((str(raw_value), "directory_child_slide_stem"))
    else:
        raw_candidates.append((str(inventory_record.get("relative_path") or ""), "wsi_filename_stem"))

    candidates: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for raw_value, evidence_value in raw_candidates:
        candidate = _slide_identifier_from_path(raw_value)
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        candidates.append(
            {
                "identifier_type": "slide_id",
                "value": candidate,
                "evidence": [{"kind": "image_metadata", "value": evidence_value}],
            }
        )
    return candidates


def _media_category(path: Path) -> str:
    combined_suffix = _combined_suffix(path)
    suffix = path.suffix.lower()
    mime_type, _ = mimetypes.guess_type(str(path))

    if suffix in _SPREADSHEET_SUFFIXES:
        return "spreadsheet"
    if suffix in _DELIMITED_SUFFIXES:
        return "delimited_text"
    if suffix in _TEXT_SUFFIXES:
        return "text"
    if suffix == ".pdf":
        return "pdf"
    if combined_suffix in _IMAGE_SUFFIXES or suffix in _IMAGE_SUFFIXES:
        return "image"
    if suffix in _ARCHIVE_SUFFIXES:
        return "archive"
    if isinstance(mime_type, str) and mime_type.startswith("text/"):
        return "text"
    if isinstance(mime_type, str) and mime_type.startswith("image/"):
        return "image"
    return "binary_other"


def _bounded_view_candidate(media_category: str) -> bool:
    return media_category in {"spreadsheet", "delimited_text", "text", "archive"}


def _trim_text(value: Any, *, max_chars: int) -> str:
    text = str(value if value is not None else "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)] + "..."


def _trim_row(values: Sequence[Any], *, max_columns: int, max_cell_chars: int) -> List[str]:
    trimmed: List[str] = []
    for value in list(values)[: max(1, int(max_columns))]:
        trimmed.append(_trim_text(value, max_chars=max_cell_chars))
    return trimmed


def _dedupe_preserve_order(values: Sequence[str]) -> List[str]:
    deduped: List[str] = []
    seen: set[str] = set()
    for value in values:
        item = str(value).strip()
        if not item or item in seen:
            continue
        deduped.append(item)
        seen.add(item)
    return deduped


def _read_line_prefix_sample(
    path: Path,
    *,
    max_lines: int,
    max_line_chars: int,
) -> List[str]:
    line_sample: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for _ in range(max(1, int(max_lines))):
            line = handle.readline()
            if not line:
                break
            line_sample.append(line[: max(1, int(max_line_chars))].rstrip("\r\n"))
    return line_sample


def _is_symbol_like_identifier(value: str) -> bool:
    raw = value.strip()
    if not raw or len(raw) > 32:
        return False
    if not _SYMBOL_LIKE_IDENTIFIER_PATTERN.fullmatch(raw):
        return False
    if _looks_like_date(raw) or _is_int_like(raw) or _is_float_like(raw):
        return False
    return bool(re.search(r"[A-Z]", raw) or re.search(r"\d", raw))


def _is_identifier_like(value: str) -> bool:
    raw = value.strip()
    if not raw or len(raw) > 64:
        return False
    if not _IDENTIFIER_LIKE_PATTERN.fullmatch(raw):
        return False
    if _looks_like_date(raw) or _is_int_like(raw) or _is_float_like(raw):
        return False
    return True


def _classify_row_identifier_kind(values: Sequence[str]) -> str:
    observed = [str(value).strip() for value in values if str(value).strip()]
    if not observed:
        return "unknown"
    symbol_like = sum(1 for value in observed if _is_symbol_like_identifier(value))
    identifier_like = sum(1 for value in observed if _is_identifier_like(value))
    if symbol_like and symbol_like >= max(2, len(observed) // 2):
        return "symbol_like"
    if identifier_like and identifier_like >= max(2, len(observed) // 2):
        return "identifier_like"
    return "mixed"


def _build_table_structure_hints(
    *,
    header_row: Sequence[str],
    row_identifiers: Sequence[str],
    row_identifier_kind: str,
    column_count_hint: int,
) -> List[str]:
    hints: List[str] = []
    if int(column_count_hint) >= 20:
        hints.append("wide_table")
    if row_identifiers:
        hints.append("row_identifier_inventory_present")
    if int(column_count_hint) >= 20 and row_identifiers:
        hints.append("matrix_like_table")
    if row_identifier_kind == "symbol_like":
        hints.append("symbol_like_row_identifiers")
    elif row_identifier_kind == "identifier_like":
        hints.append("identifier_like_row_identifiers")
    header_like_sample_ids = 0
    for value in list(header_row)[1:13]:
        raw = str(value).strip()
        if not raw:
            continue
        if _is_identifier_like(raw) and any(character.isdigit() for character in raw):
            header_like_sample_ids += 1
    if header_like_sample_ids >= 4:
        hints.append("sample_identifier_like_columns")
    return _dedupe_preserve_order(hints)


def _extract_delimited_row_identifiers(
    path: Path,
    *,
    delimiter: str,
    max_unique: int = _DEFAULT_MAX_LEXICAL_ENTITY_COUNT,
    max_scan_rows: int = _DEFAULT_MAX_ROW_IDENTIFIER_SCAN_ROWS,
) -> Tuple[List[str], str]:
    identifiers: Dict[str, None] = {}
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        for row_index, row in enumerate(reader):
            if row_index == 0:
                continue
            if row_index > max(1, int(max_scan_rows)):
                break
            if not row:
                continue
            candidate = str(row[0]).strip()
            if not candidate:
                continue
            if _is_symbol_like_identifier(candidate) or _is_identifier_like(candidate):
                identifiers.setdefault(candidate, None)
            if len(identifiers) >= max(1, int(max_unique)):
                break
    inventory = list(identifiers.keys())
    return inventory, _classify_row_identifier_kind(inventory)


def _sniff_tabular_text(
    path: Path,
    *,
    max_chars: int = _DEFAULT_TEXT_TABLE_SNIFF_CHARS,
    max_lines: int = _DEFAULT_TEXT_TABLE_SNIFF_LINES,
) -> Dict[str, Any] | None:
    if path.suffix.lower() not in _TEXT_TABLE_SNIFF_SUFFIXES:
        return None
    try:
        lines = _read_line_prefix_sample(
            path,
            max_lines=max_lines,
            max_line_chars=max(max_chars, _DEFAULT_TEXT_TABLE_SNIFF_LINE_CHARS),
        )
    except Exception:
        return None
    lines = [line.strip() for line in lines if line.strip()]
    if len(lines) < 3:
        return None

    best_candidate: Dict[str, Any] | None = None
    best_score: Tuple[int, int, int] | None = None
    for delimiter, delimiter_name in _TEXT_TABLE_DELIMITER_CANDIDATES:
        parsed_rows: List[List[str]] = []
        for line in lines[: max(3, int(max_lines))]:
            if delimiter not in line:
                continue
            row = [cell.strip() for cell in line.split(delimiter)]
            if len(row) >= 2:
                parsed_rows.append(row)
        if len(parsed_rows) < 3:
            continue

        sampled_rows = parsed_rows[: min(5, len(parsed_rows))]
        column_counts = [len(row) for row in sampled_rows]
        if len(set(column_counts)) != 1:
            continue
        column_count_hint = column_counts[0]
        if column_count_hint < 2:
            continue

        header_like = any(any(character.isalpha() for character in cell) for cell in parsed_rows[0])
        if delimiter != "\t" and not header_like:
            continue

        score = (1 if delimiter == "\t" else 0, len(parsed_rows), column_count_hint)
        candidate = {
            "delimiter": delimiter,
            "delimiter_name": delimiter_name,
            "column_count_hint": int(column_count_hint),
            "sample_row_count": int(len(parsed_rows)),
            "header_row": parsed_rows[0][:column_count_hint],
        }
        if best_score is None or score > best_score:
            best_candidate = candidate
            best_score = score
    return best_candidate


def _normalize_name(value: str, *, default: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return normalized or default


def _json_value_kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _is_int_like(value: str) -> bool:
    return bool(re.fullmatch(r"[+-]?\d+", value.strip()))


def _is_float_like(value: str) -> bool:
    raw = value.strip()
    if not raw:
        return False
    if _is_int_like(raw):
        return True
    return bool(re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)", raw))


def _looks_like_date(value: str) -> bool:
    raw = value.strip()
    if not raw:
        return False
    return bool(
        re.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", raw)
        or re.fullmatch(r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", raw)
        or re.fullmatch(r"\d{8}", raw)
    )


def _infer_observed_type(values: Sequence[str]) -> str:
    observed = [str(value).strip() for value in values if str(value).strip()]
    if not observed:
        return "unknown"
    if all(_is_int_like(value) for value in observed):
        return "integer"
    if all(_is_float_like(value) for value in observed):
        return "number"
    if all(_looks_like_date(value) for value in observed):
        return "date_like"
    return "string"


def _header_row_score(row: Sequence[Any]) -> Tuple[int, int, int, int, int]:
    cells = [str(cell).strip() for cell in row]
    non_empty = [cell for cell in cells if cell]
    if not non_empty:
        return (0, 0, 0, 0, 0)
    alpha_like = sum(1 for cell in non_empty if any(character.isalpha() for character in cell))
    long_text = sum(1 for cell in non_empty if len(cell) >= 3)
    distinct_non_empty = len(set(non_empty))
    numeric_like = sum(
        1 for cell in non_empty if _is_int_like(cell) or _is_float_like(cell) or _looks_like_date(cell)
    )
    return (
        alpha_like,
        long_text,
        distinct_non_empty,
        len(non_empty),
        -numeric_like,
    )


def _choose_header_row(preview_rows: Sequence[Sequence[str]]) -> Tuple[List[str], List[List[str]], str]:
    rows = [list(row) for row in preview_rows if any(str(cell).strip() for cell in row)]
    if not rows:
        return [], [], "none"
    candidate_limit = min(3, len(rows))
    best_index = max(range(candidate_limit), key=lambda index: (_header_row_score(rows[index]), -index))
    best_row = [str(cell).strip() for cell in rows[best_index]]
    non_empty = [cell for cell in best_row if cell]
    header_like = bool(non_empty) and any(any(character.isalpha() for character in cell) for cell in non_empty)
    distinct_non_empty = len(set(non_empty))
    if header_like and distinct_non_empty >= max(1, len(non_empty) - 1):
        return best_row, rows[best_index + 1 :], "observed"
    synthetic = [f"column_{index + 1}" for index in range(len(best_row))]
    return synthetic, rows, "synthetic"


def _path_evidence_items(relative_path: str) -> List[Dict[str, str]]:
    tokens = re.split(r"[^A-Za-z0-9]+", relative_path)
    evidence: List[Dict[str, str]] = []
    for token in tokens:
        normalized = token.strip()
        if not normalized:
            continue
        evidence.append({"kind": "path_token", "value": normalized})
        if len(evidence) >= 8:
            break
    return evidence


def _dataset_context_evidence_items(dataset_root: Path) -> List[Dict[str, str]]:
    evidence: List[Dict[str, str]] = []
    tail_parts = [part for part in dataset_root.parts if part][-6:]
    for part in tail_parts:
        for token in re.split(r"[^A-Za-z0-9]+", str(part)):
            normalized = token.strip()
            if not normalized:
                continue
            evidence.append({"kind": "path_token", "value": normalized})
            if len(evidence) >= 8:
                return evidence
    return evidence


def _semantic_tags_for_path(inventory_record: Mapping[str, Any]) -> List[str]:
    tags = {str(inventory_record.get("media_category") or "").strip()}
    combined_suffix = str(inventory_record.get("combined_suffix") or "").strip(".")
    if combined_suffix:
        tags.add(combined_suffix.replace(".", "_"))
    basename = str(inventory_record.get("basename") or "").lower()
    path_parts = [str(item).lower() for item in inventory_record.get("path_parts") or []]
    for part in path_parts:
        mapped = _SEMANTIC_PATH_TAGS.get(part)
        if mapped:
            tags.add(mapped)
    if basename in {"server.json", "summary.json", "classes.json"}:
        tags.add("qupath")
    if basename == "focustable.txt":
        tags.add("focus_table")
    if _is_wsi_inventory_record(inventory_record):
        tags.update({"whole_slide_image", "wsi", "slide", "pathology_image"})
        if bool(inventory_record.get("is_wsi_directory")):
            tags.add("slide_directory")
    return sorted(tag for tag in tags if tag)


def _build_field_descriptor(
    *,
    field_name: str,
    observed_type: str,
    evidence: Sequence[Mapping[str, str]],
) -> Dict[str, Any]:
    safe_field_name = field_name.strip() or "unnamed_field"
    return {
        "field_name": safe_field_name,
        "normalized_name": _normalize_name(safe_field_name, default="field"),
        "observed_type": observed_type,
        "evidence": [dict(item) for item in evidence],
    }


def _dedupe_field_descriptors(field_inventory: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set()
    for item in field_inventory:
        field_name = str(item.get("field_name") or "")
        normalized_name = str(item.get("normalized_name") or "")
        signature = (field_name, normalized_name)
        if signature in seen:
            continue
        deduped.append(dict(item))
        seen.add(signature)
    return deduped


def _extract_field_inventory(
    *,
    inventory_record: Mapping[str, Any],
    bounded_view_record: Mapping[str, Any] | None,
) -> List[Dict[str, Any]]:
    if not bounded_view_record:
        return []
    view = bounded_view_record.get("view")
    if not isinstance(view, Mapping):
        return []
    view_kind = str(bounded_view_record.get("view_kind") or "")
    field_inventory: List[Dict[str, Any]] = []

    if view_kind == "delimited_preview":
        preview_rows = view.get("preview_rows")
        if isinstance(preview_rows, list):
            header_row, data_rows, header_source = _choose_header_row(preview_rows)
            for index, header in enumerate(header_row):
                safe_header = str(header).strip() or f"column_{index + 1}"
                values = [
                    str(row[index]).strip()
                    for row in data_rows
                    if isinstance(row, list) and index < len(row) and str(row[index]).strip()
                ]
                evidence_kind = "header_row" if header_source == "observed" and str(header).strip() else "table_column"
                evidence_value = safe_header
                field_inventory.append(
                    _build_field_descriptor(
                        field_name=safe_header,
                        observed_type=_infer_observed_type(values),
                        evidence=[{"kind": evidence_kind, "value": evidence_value}],
                    )
                )
        return _dedupe_field_descriptors(field_inventory)

    if view_kind == "spreadsheet_preview":
        sheet_previews = view.get("sheet_previews")
        if isinstance(sheet_previews, list):
            for sheet_preview in sheet_previews:
                if not isinstance(sheet_preview, Mapping):
                    continue
                sheet_name = str(sheet_preview.get("sheet_name") or "").strip() or "sheet"
                preview_rows = sheet_preview.get("preview_rows")
                if not isinstance(preview_rows, list):
                    continue
                header_row, data_rows, header_source = _choose_header_row(preview_rows)
                for index, header in enumerate(header_row):
                    safe_header = str(header).strip() or f"column_{index + 1}"
                    values = [
                        str(row[index]).strip()
                        for row in data_rows
                        if isinstance(row, list) and index < len(row) and str(row[index]).strip()
                    ]
                    evidence: List[Dict[str, str]] = [{"kind": "sheet_name", "value": sheet_name}]
                    if header_source == "observed" and str(header).strip():
                        evidence.append({"kind": "header_row", "value": safe_header})
                    else:
                        evidence.append({"kind": "table_column", "value": safe_header})
                    field_inventory.append(
                        _build_field_descriptor(
                            field_name=safe_header,
                            observed_type=_infer_observed_type(values),
                            evidence=evidence,
                        )
                    )
        return _dedupe_field_descriptors(field_inventory)

    if view_kind == "text_preview":
        json_top_level_keys = view.get("json_top_level_keys")
        json_top_level_types = view.get("json_top_level_types")
        if isinstance(json_top_level_keys, list):
            for key in json_top_level_keys:
                key_name = str(key).strip()
                if not key_name:
                    continue
                observed_type = "json_field"
                if isinstance(json_top_level_types, Mapping):
                    observed_type = str(json_top_level_types.get(key_name) or observed_type)
                field_inventory.append(
                    _build_field_descriptor(
                        field_name=key_name,
                        observed_type=observed_type,
                        evidence=[{"kind": "json_key", "value": key_name}],
                    )
                )
        return _dedupe_field_descriptors(field_inventory)

    return []


def _extract_lexical_entities(
    *,
    bounded_view_record: Mapping[str, Any] | None,
) -> List[str]:
    if not bounded_view_record:
        return []
    view = bounded_view_record.get("view")
    if not isinstance(view, Mapping):
        return []
    lexical_entities: List[str] = []
    if isinstance(view.get("row_identifier_inventory"), list):
        lexical_entities.extend(str(item).strip() for item in view["row_identifier_inventory"])
    return _dedupe_preserve_order(lexical_entities)[: max(1, int(_DEFAULT_MAX_LEXICAL_ENTITY_COUNT))]


def _extract_structure_hints(
    *,
    bounded_view_record: Mapping[str, Any] | None,
) -> List[str]:
    if not bounded_view_record:
        return []
    view = bounded_view_record.get("view")
    if not isinstance(view, Mapping):
        return []
    hints = view.get("structure_hints")
    if not isinstance(hints, list):
        return []
    return _dedupe_preserve_order(str(item).strip() for item in hints)


def _extract_key_candidates(field_inventory: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    key_candidates: List[Dict[str, Any]] = []
    for field in field_inventory:
        field_name = str(field.get("field_name") or "").strip()
        normalized_name = str(field.get("normalized_name") or "").strip()
        if not field_name or not normalized_name:
            continue
        if (
            normalized_name == "id"
            or normalized_name.endswith("_id")
            or "barcode" in normalized_name
            or normalized_name in {"sequence_no", "sequence_number", "subject_id"}
        ):
            key_candidates.append(
                {
                    "field_name": field_name,
                    "key_type": "identifier_like",
                    "confidence": 0.6,
                    "evidence": list(field.get("evidence") or []),
                }
            )
    return key_candidates


def _extract_time_fields(field_inventory: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    time_fields: List[Dict[str, Any]] = []
    for field in field_inventory:
        field_name = str(field.get("field_name") or "").strip()
        normalized_name = str(field.get("normalized_name") or "").strip()
        observed_type = str(field.get("observed_type") or "").strip()
        if not field_name or not normalized_name:
            continue
        if "timestamp" in normalized_name:
            time_kind = "datetime"
        elif "date" in normalized_name:
            time_kind = "date"
        elif "time" in normalized_name:
            time_kind = "timepoint"
        elif observed_type == "date_like":
            time_kind = "date"
        else:
            continue
        time_fields.append(
            {
                "field_name": field_name,
                "time_kind": time_kind,
                "evidence": list(field.get("evidence") or []),
            }
        )
    return time_fields


def _extract_linkage_candidates(field_inventory: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    linkage_candidates: List[Dict[str, Any]] = []
    patterns: Tuple[Tuple[str, str, str], ...] = (
        ("patient", "patient", "patient_id"),
        ("sample", "sample", "sample_id"),
        ("specimen", "specimen", "specimen_id"),
        ("slide", "slide", "slide_id"),
        ("episode", "episode", "episode_id"),
        ("encounter", "encounter", "encounter_id"),
        ("sequence_no", "patient", "patient_id"),
        ("sequence_number", "patient", "patient_id"),
        ("subject_id", "patient", "patient_id"),
        ("barcode", "specimen", "other"),
    )
    for field in field_inventory:
        field_name = str(field.get("field_name") or "").strip()
        normalized_name = str(field.get("normalized_name") or "").strip()
        if not field_name or not normalized_name:
            continue
        if normalized_name == "whole_slide_image":
            continue
        for token, entity_type, link_type in patterns:
            if token in normalized_name:
                linkage_candidates.append(
                    {
                        "field_name": field_name,
                        "entity_type": entity_type,
                        "link_type": link_type,
                        "evidence": list(field.get("evidence") or []),
                    }
                )
                break
    return linkage_candidates


def _extract_path_linkage_candidates(inventory_record: Mapping[str, Any]) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for item in _slide_identifier_candidates_for_record(inventory_record):
        value = str(item.get("value") or "").strip()
        if not value:
            continue
        candidates.append(
            {
                "field_name": value,
                "entity_type": "slide",
                "link_type": "slide_id",
                "evidence": list(item.get("evidence") or []),
            }
        )
    return candidates


def _extract_wsi_field_inventory(inventory_record: Mapping[str, Any]) -> List[Dict[str, Any]]:
    fields: List[Dict[str, Any]] = []
    if not _is_wsi_inventory_record(inventory_record):
        return fields
    fields.append(
        _build_field_descriptor(
            field_name="whole_slide_image",
            observed_type="image_asset",
            evidence=[{"kind": "image_metadata", "value": "whole_slide_image"}],
        )
    )
    for item in _slide_identifier_candidates_for_record(inventory_record):
        value = str(item.get("value") or "").strip()
        if not value:
            continue
        fields.append(
            _build_field_descriptor(
                field_name=value,
                observed_type="slide_identifier_candidate",
                evidence=list(item.get("evidence") or []),
            )
        )
    return _dedupe_field_descriptors(fields)


def _dedupe_linkage_candidates(linkage_candidates: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str, str]] = set()
    for item in linkage_candidates:
        field_name = str(item.get("field_name") or "").strip()
        entity_type = str(item.get("entity_type") or "").strip()
        link_type = str(item.get("link_type") or "").strip()
        if not field_name or not entity_type or not link_type:
            continue
        signature = (field_name, entity_type, link_type)
        if signature in seen:
            continue
        deduped.append(
            {
                "field_name": field_name,
                "entity_type": entity_type,
                "link_type": link_type,
                "evidence": [dict(evidence) for evidence in list(item.get("evidence") or [])],
            }
        )
        seen.add(signature)
    return deduped


def _modality_profile_for_record(
    *,
    inventory_record: Mapping[str, Any],
    artifact_kind: str,
    slide_identifier_candidates: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    if not _is_wsi_inventory_record(inventory_record):
        return []
    profile: Dict[str, Any] = {
        "modality": "whole_slide_image",
        "artifact_role": "slide_directory" if bool(inventory_record.get("is_wsi_directory")) else "single_slide",
        "artifact_kind": str(artifact_kind or ""),
        "identifier_types": ["slide_id"],
        "evidence": [
            {
                "kind": "image_metadata",
                "value": "wsi_suffix_or_directory",
            }
        ],
    }
    if slide_identifier_candidates:
        profile["identifier_values_sample"] = [
            str(item.get("value") or "")
            for item in list(slide_identifier_candidates)[:_MAX_SLIDE_IDENTIFIER_CANDIDATES]
            if str(item.get("value") or "")
        ]
    if bool(inventory_record.get("is_wsi_directory")):
        profile["slide_count"] = int(inventory_record.get("wsi_child_count") or 0)
    return [profile]


def _artifact_kind(
    *,
    inventory_record: Mapping[str, Any],
    bounded_view_record: Mapping[str, Any] | None,
) -> str:
    basename = str(inventory_record.get("basename") or "").lower()
    media_category = str(inventory_record.get("media_category") or "")
    suffix = str(inventory_record.get("suffix") or "").lower()
    path_parts = {str(item).lower() for item in inventory_record.get("path_parts") or []}
    view = bounded_view_record.get("view") if isinstance(bounded_view_record, Mapping) else None
    json_keys = sorted(str(key) for key in (view.get("json_top_level_keys") or [])) if isinstance(view, Mapping) else []
    xml_root_tag = str(view.get("xml_root_tag") or "") if isinstance(view, Mapping) else ""

    if bool(inventory_record.get("is_wsi_directory")):
        return "whole_slide_image_directory"
    if basename == "focustable.txt":
        return "focus_measurement_table"
    if basename == "server.json" and json_keys == ["args", "metadata", "providerClassName", "uri"]:
        return "qupath_server_metadata"
    if basename == "summary.json" and json_keys == ["hierarchy", "imageType", "server", "timestamp"]:
        return "qupath_summary_metadata"
    if basename == "classes.json" and json_keys == ["pathClasses"]:
        return "qupath_class_definitions"
    if suffix == ".xml" and xml_root_tag == "Annotations":
        return "annotation_xml"
    if media_category == "spreadsheet" and {"clinical", "clinical_data"} & path_parts:
        return "clinical_workbook"
    if media_category == "spreadsheet":
        return "spreadsheet_workbook"
    if media_category == "delimited_text":
        return "delimited_table"
    if _is_wsi_inventory_record(inventory_record):
        return "whole_slide_image"
    if media_category == "image":
        return "raster_image"
    if media_category == "archive":
        return "archive_container"
    if media_category == "pdf":
        return "pdf_document"
    if basename.startswith("readme"):
        return "readme_text"
    if suffix == ".json":
        return "json_document"
    if suffix == ".xml":
        return "xml_document"
    if media_category == "binary_other":
        return "binary_asset"
    if media_category == "text":
        return "text_document"
    if media_category == "inventory_error":
        return "inventory_error_artifact"
    return f"{media_category}_artifact"


def _observed_entities_for_artifact_kind(artifact_kind: str) -> List[str]:
    mapping: Mapping[str, List[str]] = {
        "annotation_xml": ["annotation_geometry"],
        "archive_container": ["archive_member"],
        "binary_asset": ["binary_asset"],
        "clinical_workbook": ["tabular_record"],
        "delimited_table": ["tabular_record"],
        "focus_measurement_table": ["focus_measurement", "tabular_record"],
        "json_document": ["json_document"],
        "pdf_document": ["pdf_document"],
        "qupath_class_definitions": ["annotation_class_definition"],
        "qupath_server_metadata": ["image_server_metadata"],
        "qupath_summary_metadata": ["annotation_summary"],
        "raster_image": ["image_asset"],
        "readme_text": ["text_document"],
        "spreadsheet_workbook": ["tabular_record"],
        "text_document": ["text_document"],
        "whole_slide_image": ["image_asset"],
        "whole_slide_image_directory": ["image_asset", "image_collection"],
        "xml_document": ["xml_document"],
    }
    return list(mapping.get(artifact_kind, [artifact_kind]))


def _build_manifest_evidence(
    *,
    dataset_root: Path,
    inventory_record: Mapping[str, Any],
    bounded_view_record: Mapping[str, Any] | None,
) -> List[Dict[str, str]]:
    evidence: List[Dict[str, str]] = []
    evidence.extend(_dataset_context_evidence_items(dataset_root))
    evidence.extend(_path_evidence_items(str(inventory_record.get("relative_path") or "")))
    if _is_wsi_inventory_record(inventory_record):
        evidence.append({"kind": "image_metadata", "value": "whole_slide_image"})
        evidence.append({"kind": "image_metadata", "value": "wsi"})
        if bool(inventory_record.get("is_wsi_directory")):
            evidence.append({"kind": "image_metadata", "value": "slide_directory"})
        for item in _slide_identifier_candidates_for_record(inventory_record)[:6]:
            value = str(item.get("value") or "").strip()
            if value:
                evidence.append({"kind": "image_metadata", "value": f"slide_id:{value}"})
    if bounded_view_record and isinstance(bounded_view_record.get("view"), Mapping):
        view = bounded_view_record["view"]
        if isinstance(view.get("header_row"), list):
            for value in view["header_row"][:6]:
                raw = str(value).strip()
                if raw:
                    evidence.append({"kind": "header_row", "value": raw})
        if isinstance(view.get("sheet_previews"), list):
            for sheet_preview in view["sheet_previews"][:4]:
                if not isinstance(sheet_preview, Mapping):
                    continue
                sheet_name = str(sheet_preview.get("sheet_name") or "").strip()
                if sheet_name:
                    evidence.append({"kind": "sheet_name", "value": sheet_name})
                preview_rows = sheet_preview.get("preview_rows")
                if isinstance(preview_rows, list):
                    emitted = 0
                    for row in preview_rows[:5]:
                        if not isinstance(row, list):
                            continue
                        for value in row[:12]:
                            raw = str(value).strip()
                            if not raw:
                                continue
                            if len(raw) > 48:
                                continue
                            if _looks_like_date(raw) or _is_int_like(raw) or _is_float_like(raw):
                                continue
                            if not any(character.isalpha() for character in raw) and not re.fullmatch(r"[A-Z]\d", raw):
                                continue
                            evidence.append({"kind": "text_snippet", "value": raw})
                            emitted += 1
                            if emitted >= 6:
                                break
                        if emitted >= 6:
                            break
        if isinstance(view.get("json_top_level_keys"), list):
            for key in view["json_top_level_keys"][:6]:
                raw = str(key).strip()
                if raw:
                    evidence.append({"kind": "json_key", "value": raw})
        if isinstance(view.get("row_identifier_inventory"), list):
            for raw_value in view["row_identifier_inventory"][: _DEFAULT_MAX_EVIDENCE_ROW_IDENTIFIERS]:
                raw = str(raw_value).strip()
                if raw:
                    evidence.append({"kind": "row_identifier", "value": raw})
        if isinstance(view.get("structure_hints"), list):
            for raw_value in view["structure_hints"][:8]:
                raw = str(raw_value).strip()
                if raw:
                    evidence.append({"kind": "structure_hint", "value": raw})
        xml_root_tag = str(view.get("xml_root_tag") or "").strip()
        if xml_root_tag:
            evidence.append({"kind": "xml_tag", "value": xml_root_tag})
        if not evidence and isinstance(view.get("line_sample"), list) and view["line_sample"]:
            raw = str(view["line_sample"][0]).strip()
            if raw:
                evidence.append({"kind": "text_snippet", "value": _trim_text(raw, max_chars=120)})
    deduped: List[Dict[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for item in evidence:
        signature = (str(item.get("kind") or ""), str(item.get("value") or ""))
        if signature in seen or not all(signature):
            continue
        deduped.append(item)
        seen.add(signature)
    return deduped[:20]


def _artifact_extraction_status(
    *,
    inventory_record: Mapping[str, Any],
    bounded_view_record: Mapping[str, Any] | None,
) -> str:
    media_category = str(inventory_record.get("media_category") or "")
    if media_category in {"image", "pdf", "binary_other"}:
        return "limited"
    if not bounded_view_record:
        return "limited"
    extractor_status = str(bounded_view_record.get("extractor_status") or "")
    if extractor_status == "error":
        return "error"
    if extractor_status == "unsupported":
        return "unsupported"
    if extractor_status.startswith("limited"):
        return "limited"
    return "ok"


def _repository_id(dataset_root: Path) -> str:
    basename = _normalize_name(dataset_root.name or "dataset", default="dataset")
    return f"{basename}_{sha256_text(str(dataset_root))[:12]}"


def _build_artifact_manifest_record(
    *,
    dataset_root: Path,
    inventory_record: Mapping[str, Any],
    bounded_view_record: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    relative_path = str(inventory_record.get("relative_path") or "")
    artifact_kind = _artifact_kind(inventory_record=inventory_record, bounded_view_record=bounded_view_record)
    field_inventory = _dedupe_field_descriptors(
        [
            *_extract_field_inventory(
                inventory_record=inventory_record,
                bounded_view_record=bounded_view_record,
            ),
            *_extract_wsi_field_inventory(inventory_record),
        ]
    )
    evidence = _build_manifest_evidence(
        dataset_root=dataset_root,
        inventory_record=inventory_record,
        bounded_view_record=bounded_view_record,
    )
    slide_identifier_candidates = _slide_identifier_candidates_for_record(inventory_record)
    linkage_candidates = _dedupe_linkage_candidates(
        [
            *_extract_linkage_candidates(field_inventory),
            *_extract_path_linkage_candidates(inventory_record),
        ]
    )
    modality_profile = _modality_profile_for_record(
        inventory_record=inventory_record,
        artifact_kind=artifact_kind,
        slide_identifier_candidates=slide_identifier_candidates,
    )
    manifest: Dict[str, Any] = {
        "schema_version": "artifact_manifest_v1",
        "artifact_id": sha256_text(relative_path),
        "artifact_id_algorithm": "sha256_relative_path",
        "repository_id": _repository_id(dataset_root),
        "relative_path": relative_path,
        "media_category": str(inventory_record.get("media_category") or ""),
        "artifact_kind": artifact_kind,
        "size_bytes": int(inventory_record.get("size_bytes") or 0),
        "suffix": str(inventory_record.get("suffix") or ""),
        "mime_type": str(inventory_record.get("mime_type") or ""),
        "extraction_status": _artifact_extraction_status(
            inventory_record=inventory_record,
            bounded_view_record=bounded_view_record,
        ),
        "observed_entities": sorted(set(_observed_entities_for_artifact_kind(artifact_kind))),
        "semantic_tags": _semantic_tags_for_path(inventory_record),
        "lexical_entities": _extract_lexical_entities(bounded_view_record=bounded_view_record),
        "structure_hints": _extract_structure_hints(bounded_view_record=bounded_view_record),
        "field_inventory": field_inventory,
        "key_candidates": _extract_key_candidates(field_inventory),
        "time_fields": _extract_time_fields(field_inventory),
        "linkage_candidates": linkage_candidates,
        "evidence": evidence or [{"kind": "other", "value": "no_preview_evidence"}],
        "provenance": {
            "source_relative_path": relative_path,
            "source_inventory_schema_version": str(inventory_record.get("schema_version") or ""),
            "manifest_builder_name": "artifact_manifest_builder",
            "manifest_builder_version": "artifact_manifest_v1",
        },
    }
    if bounded_view_record:
        manifest["provenance"]["source_bounded_view_schema_version"] = str(
            bounded_view_record.get("schema_version") or ""
        )
    if bool(inventory_record.get("is_directory")):
        manifest["is_directory"] = True
    if slide_identifier_candidates:
        manifest["slide_identifier_candidates"] = slide_identifier_candidates
    if modality_profile:
        manifest["modality_profile"] = modality_profile
    if isinstance(inventory_record.get("directory_profile"), Mapping):
        manifest["directory_profile"] = dict(inventory_record["directory_profile"])
    return manifest


def _build_error_manifest_record(
    *,
    dataset_root: Path,
    inventory_record: Mapping[str, Any],
    error: Exception,
) -> Dict[str, Any]:
    relative_path = str(inventory_record.get("relative_path") or "")
    return {
        "schema_version": "artifact_manifest_v1",
        "artifact_id": sha256_text(relative_path),
        "artifact_id_algorithm": "sha256_relative_path",
        "repository_id": _repository_id(dataset_root),
        "relative_path": relative_path,
        "media_category": str(inventory_record.get("media_category") or ""),
        "artifact_kind": "artifact_manifest_error",
        "size_bytes": int(inventory_record.get("size_bytes") or 0),
        "suffix": str(inventory_record.get("suffix") or ""),
        "mime_type": str(inventory_record.get("mime_type") or ""),
        "extraction_status": "error",
        "observed_entities": ["artifact_manifest_error"],
        "semantic_tags": ["manifest_error"],
        "lexical_entities": [],
        "structure_hints": [],
        "field_inventory": [],
        "key_candidates": [],
        "time_fields": [],
        "linkage_candidates": [],
        "evidence": [{"kind": "other", "value": _trim_text(str(error), max_chars=160)}],
        "provenance": {
            "source_relative_path": relative_path,
            "source_inventory_schema_version": str(inventory_record.get("schema_version") or ""),
            "manifest_builder_name": "artifact_manifest_builder",
            "manifest_builder_version": "artifact_manifest_v1",
        },
    }


def _manifest_parent(relative_path: str) -> str:
    parent = Path(str(relative_path or "")).parent
    return "" if str(parent) == "." else parent.as_posix()


def _directory_distance(left_parent: str, right_parent: str) -> int | None:
    left_parts = tuple(Path(left_parent).parts) if left_parent else tuple()
    right_parts = tuple(Path(right_parent).parts) if right_parent else tuple()
    if left_parts == right_parts:
        return 0
    if left_parts and right_parts[: len(left_parts)] == left_parts:
        return len(right_parts) - len(left_parts)
    if right_parts and left_parts[: len(right_parts)] == right_parts:
        return len(left_parts) - len(right_parts)
    return None


def _manifest_linkage_types(manifest_record: Mapping[str, Any]) -> List[str]:
    return sorted(
        {
            str(item.get("link_type") or "")
            for item in list(manifest_record.get("linkage_candidates") or [])
            if isinstance(item, Mapping) and str(item.get("link_type") or "")
        }
    )


def _manifest_field_name_sample(manifest_record: Mapping[str, Any]) -> List[str]:
    names = [
        str(item.get("normalized_name") or item.get("field_name") or "")
        for item in list(manifest_record.get("field_inventory") or [])
        if isinstance(item, Mapping) and str(item.get("normalized_name") or item.get("field_name") or "")
    ]
    return sorted(dict.fromkeys(names))[:12]


def _metadata_linkage_role(linkage_types: Sequence[str]) -> str:
    links = {str(item) for item in linkage_types}
    if "patient_id" in links and ("slide_id" in links or "specimen_id" in links or "sample_id" in links):
        return "patient_slide_join_candidate"
    if "patient_id" in links:
        return "patient_metadata_candidate"
    if "slide_id" in links or "specimen_id" in links or "sample_id" in links:
        return "slide_metadata_candidate"
    return "nearby_metadata_candidate"


def _normalize_config_relative_path(value: Any, *, field_name: str) -> str:
    relative_path = str(value or "").strip()
    if not relative_path:
        raise ValueError(f"{field_name} must be a non-empty relative path")
    path = Path(relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field_name} must be repository-relative and cannot contain '..': {relative_path!r}")
    return path.as_posix()


def _normalize_config_string_list(raw_values: Any, *, field_name: str) -> List[str]:
    if raw_values is None:
        return []
    if not isinstance(raw_values, list):
        raise ValueError(f"{field_name} must be a list of strings")
    values: List[str] = []
    for raw_value in raw_values:
        value = str(raw_value or "").strip()
        if value:
            values.append(value)
    return sorted(dict.fromkeys(values))


def _normalize_override_evidence(raw_evidence: Any, *, override_id: str) -> List[Dict[str, str]]:
    if raw_evidence is None:
        return [{"kind": "other", "value": f"repository_linkage_override:{override_id}"}]
    if not isinstance(raw_evidence, list) or not raw_evidence:
        raise ValueError(f"Override {override_id!r} evidence must be a non-empty list")
    evidence: List[Dict[str, str]] = []
    for item in raw_evidence:
        if not isinstance(item, Mapping):
            raise ValueError(f"Override {override_id!r} evidence entries must be objects")
        kind = str(item.get("kind") or "").strip()
        value = str(item.get("value") or "").strip()
        if kind not in {"header_row", "sheet_name", "json_key", "xml_tag", "path_token", "text_snippet", "table_column", "row_identifier", "structure_hint", "image_metadata", "other"}:
            raise ValueError(f"Override {override_id!r} evidence kind is not supported: {kind!r}")
        if not value:
            raise ValueError(f"Override {override_id!r} evidence value must be non-empty")
        evidence.append({"kind": kind, "value": value})
    return evidence


def _load_wsi_linkage_overrides(linkage_overrides_path: str | Path | None) -> List[Dict[str, Any]]:
    if linkage_overrides_path is None:
        return []
    config_path = Path(linkage_overrides_path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"WSI linkage override config not found: {config_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"WSI linkage override config must be a JSON object: {config_path}")
    schema_version = str(payload.get("schema_version") or "")
    if schema_version != _WSI_LINKAGE_OVERRIDE_SCHEMA_VERSION:
        raise ValueError(
            f"WSI linkage override config must use schema_version={_WSI_LINKAGE_OVERRIDE_SCHEMA_VERSION!r}; "
            f"observed={schema_version!r}"
        )
    raw_overrides = payload.get("overrides")
    if not isinstance(raw_overrides, list):
        raise ValueError("WSI linkage override config must include an 'overrides' list")
    overrides: List[Dict[str, Any]] = []
    for index, raw_override in enumerate(raw_overrides):
        if not isinstance(raw_override, Mapping):
            raise ValueError(f"WSI linkage override at index {index} must be an object")
        override_id = str(raw_override.get("override_id") or "").strip()
        if not override_id:
            raise ValueError(f"WSI linkage override at index {index} must include override_id")
        linkage_role = str(raw_override.get("linkage_role") or "configured_patient_slide_join_candidate").strip()
        if linkage_role not in _METADATA_LINKAGE_ROLES:
            raise ValueError(f"Override {override_id!r} has unsupported linkage_role: {linkage_role!r}")
        relative_path = _normalize_config_relative_path(raw_override.get("relative_path"), field_name="relative_path")
        patient_id_fields = _normalize_config_string_list(
            raw_override.get("patient_id_fields"),
            field_name=f"override {override_id!r} patient_id_fields",
        )
        wsi_match_fields = _normalize_config_string_list(
            raw_override.get("wsi_match_fields"),
            field_name=f"override {override_id!r} wsi_match_fields",
        )
        if not patient_id_fields:
            raise ValueError(f"Override {override_id!r} must declare patient_id_fields")
        if not wsi_match_fields:
            raise ValueError(f"Override {override_id!r} must declare wsi_match_fields")
        applies_to_path_prefixes = [
            _normalize_config_relative_path(value, field_name="applies_to_path_prefixes[]")
            for value in _normalize_config_string_list(
                raw_override.get("applies_to_path_prefixes"),
                field_name=f"override {override_id!r} applies_to_path_prefixes",
            )
        ]
        overrides.append(
            {
                "override_id": override_id,
                "relative_path": relative_path,
                "linkage_role": linkage_role,
                "patient_id_fields": patient_id_fields,
                "wsi_match_fields": wsi_match_fields,
                "slide_id_fields": _normalize_config_string_list(
                    raw_override.get("slide_id_fields"),
                    field_name=f"override {override_id!r} slide_id_fields",
                ),
                "sample_id_fields": _normalize_config_string_list(
                    raw_override.get("sample_id_fields"),
                    field_name=f"override {override_id!r} sample_id_fields",
                ),
                "excluded_wsi_match_values": _normalize_config_string_list(
                    raw_override.get("excluded_wsi_match_values"),
                    field_name=f"override {override_id!r} excluded_wsi_match_values",
                ),
                "declared_linkage_types": _normalize_config_string_list(
                    raw_override.get("declared_linkage_types"),
                    field_name=f"override {override_id!r} declared_linkage_types",
                ),
                "field_name_hints": _normalize_config_string_list(
                    raw_override.get("field_name_hints"),
                    field_name=f"override {override_id!r} field_name_hints",
                ),
                "applies_to_path_prefixes": sorted(dict.fromkeys(applies_to_path_prefixes)),
                "evidence": _normalize_override_evidence(raw_override.get("evidence"), override_id=override_id),
            }
        )
    override_ids = [str(item["override_id"]) for item in overrides]
    if len(override_ids) != len(set(override_ids)):
        raise ValueError("WSI linkage override IDs must be unique")
    return sorted(overrides, key=lambda item: (str(item["override_id"]), str(item["relative_path"])))


def _relative_path_matches_prefix(relative_path: str, prefix: str) -> bool:
    normalized_path = str(relative_path or "").strip("/")
    normalized_prefix = str(prefix or "").strip("/")
    return normalized_path == normalized_prefix or normalized_path.startswith(f"{normalized_prefix}/")


def _linkage_override_applies_to_record(override: Mapping[str, Any], manifest_record: Mapping[str, Any]) -> bool:
    prefixes = [str(item) for item in list(override.get("applies_to_path_prefixes") or []) if str(item)]
    if not prefixes:
        return True
    relative_path = str(manifest_record.get("relative_path") or "")
    return any(_relative_path_matches_prefix(relative_path, prefix) for prefix in prefixes)


def _metadata_candidate_sort_key(row: Mapping[str, Any]) -> Tuple[int, int, int, str]:
    role = str(row.get("linkage_role") or "")
    role_rank = {
        "configured_patient_slide_join_candidate": 0,
        "patient_slide_join_candidate": 1,
        "patient_metadata_candidate": 2,
        "slide_metadata_candidate": 3,
        "nearby_metadata_candidate": 4,
    }.get(role, 9)
    source_rank = 0 if str(row.get("candidate_source") or "") == "repository_linkage_override" else 1
    return (
        source_rank,
        role_rank,
        int(row.get("directory_distance") or _CONFIGURED_METADATA_DISTANCE),
        str(row.get("relative_path") or ""),
    )


def _dedupe_metadata_candidates(candidates: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    best_by_path: Dict[str, Dict[str, Any]] = {}
    for candidate in candidates:
        relative_path = str(candidate.get("relative_path") or "")
        if not relative_path:
            continue
        candidate_row = dict(candidate)
        existing = best_by_path.get(relative_path)
        if existing is None or _metadata_candidate_sort_key(candidate_row) < _metadata_candidate_sort_key(existing):
            best_by_path[relative_path] = candidate_row
    return sorted(best_by_path.values(), key=_metadata_candidate_sort_key)


def _configured_metadata_candidate(
    *,
    wsi_record: Mapping[str, Any],
    metadata_record: Mapping[str, Any],
    override: Mapping[str, Any],
) -> Dict[str, Any]:
    relative_path = str(metadata_record.get("relative_path") or "")
    parent = str(wsi_record.get("relative_path") or "") if bool(wsi_record.get("is_directory")) else _manifest_parent(
        str(wsi_record.get("relative_path") or "")
    )
    distance = _directory_distance(parent, _manifest_parent(relative_path))
    linkage_types = sorted(
        dict.fromkeys(
            list(_manifest_linkage_types(metadata_record))
            + [str(item) for item in list(override.get("declared_linkage_types") or []) if str(item)]
        )
    )
    field_name_sample = list(
        dict.fromkeys(
            [_normalize_name(str(item), default=str(item)) for item in list(override.get("field_name_hints") or [])]
            + list(_manifest_field_name_sample(metadata_record))
        )
    )[:12]
    evidence = list(override.get("evidence") or [])
    evidence.append({"kind": "other", "value": f"override_id:{override.get('override_id')}"})
    return {
        "relative_path": relative_path,
        "artifact_kind": str(metadata_record.get("artifact_kind") or ""),
        "media_category": str(metadata_record.get("media_category") or ""),
        "directory_distance": int(distance) if distance is not None else _CONFIGURED_METADATA_DISTANCE,
        "linkage_types": linkage_types,
        "linkage_role": str(override.get("linkage_role") or "configured_patient_slide_join_candidate"),
        "field_name_sample": field_name_sample,
        "candidate_source": "repository_linkage_override",
        "evidence": evidence,
    }


def _cell_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return _trim_text(str(value).strip(), max_chars=512)


def _strip_known_wsi_suffix(value: str) -> str:
    candidate = str(value or "").strip()
    lower_candidate = candidate.lower()
    for suffix in sorted(_WSI_SUFFIXES, key=len, reverse=True):
        if lower_candidate.endswith(suffix):
            return candidate[: -len(suffix)]
    return Path(candidate).stem if Path(candidate).suffix else candidate


def _identifier_match_tokens(value: Any) -> List[str]:
    raw_value = _cell_to_text(value)
    if not raw_value:
        return []
    basename = Path(raw_value).name
    stripped_basename = _strip_known_wsi_suffix(basename)
    stripped_raw = _strip_known_wsi_suffix(raw_value)
    candidates = [
        raw_value,
        raw_value.lower(),
        basename,
        basename.lower(),
        stripped_raw,
        stripped_basename,
        _normalize_name(raw_value, default=""),
        _normalize_name(basename, default=""),
        _normalize_name(stripped_raw, default=""),
        _normalize_name(stripped_basename, default=""),
    ]
    for candidate in list(candidates):
        normalized = _normalize_name(candidate, default="")
        if normalized:
            candidates.append(re.sub(r"(_|-)?scan[0-9]+$", "", normalized))
            candidates.append(re.sub(r"(_|-)?scan_[0-9]+$", "", normalized))
    return sorted({str(candidate).strip().lower() for candidate in candidates if str(candidate).strip()})


def _configured_fields_for_header_detection(override: Mapping[str, Any]) -> List[str]:
    return sorted(
        dict.fromkeys(
            [
                str(item)
                for item in list(override.get("patient_id_fields") or [])
                + list(override.get("wsi_match_fields") or [])
                + list(override.get("slide_id_fields") or [])
                + list(override.get("sample_id_fields") or [])
                + list(override.get("field_name_hints") or [])
                if str(item)
            ]
        )
    )


def _row_value_from_fields(row: Mapping[str, str], field_names: Sequence[str]) -> str:
    for field_name in field_names:
        normalized_field_name = _normalize_name(str(field_name), default="")
        value = str(row.get(normalized_field_name) or "").strip()
        if value:
            return value
    return ""


def _record_from_header_and_values(
    *,
    header: Sequence[Any],
    values: Sequence[Any],
    source_table_name: str,
    source_row_number: int,
) -> Dict[str, Any] | None:
    normalized_row: Dict[str, str] = {}
    raw_row: Dict[str, str] = {}
    for index, raw_field_name in enumerate(header):
        field_name = _cell_to_text(raw_field_name)
        if not field_name:
            continue
        normalized_field_name = _normalize_name(field_name, default="")
        if not normalized_field_name or normalized_field_name in normalized_row:
            continue
        value = _cell_to_text(values[index] if index < len(values) else None)
        normalized_row[normalized_field_name] = value
        raw_row[field_name] = value
    if not any(str(value).strip() for value in normalized_row.values()):
        return None
    return {
        "source_table_name": source_table_name,
        "source_row_number": int(source_row_number),
        "normalized_row": normalized_row,
        "raw_row": raw_row,
    }


def _load_delimited_linkage_records(path: Path, *, override: Mapping[str, Any]) -> List[Dict[str, Any]]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        try:
            header = next(reader)
        except StopIteration:
            return []
        for row_number, values in enumerate(reader, start=2):
            record = _record_from_header_and_values(
                header=header,
                values=values,
                source_table_name=path.name,
                source_row_number=row_number,
            )
            if record:
                records.append(record)
    return records


def _load_spreadsheet_linkage_records(path: Path, *, override: Mapping[str, Any]) -> List[Dict[str, Any]]:
    from openpyxl import load_workbook  # type: ignore

    required_field_names = {
        _normalize_name(value, default="") for value in _configured_fields_for_header_detection(override)
    }
    records: List[Dict[str, Any]] = []
    workbook = load_workbook(path, read_only=True, data_only=True)
    for worksheet in workbook.worksheets:
        header: List[Any] | None = None
        header_row_number = 0
        for row_number, values in enumerate(worksheet.iter_rows(values_only=True), start=1):
            value_list = list(values or [])
            if header is None:
                normalized_values = {_normalize_name(_cell_to_text(value), default="") for value in value_list}
                if required_field_names & normalized_values:
                    header = value_list
                    header_row_number = row_number
                continue
            record = _record_from_header_and_values(
                header=header,
                values=value_list,
                source_table_name=str(worksheet.title),
                source_row_number=row_number,
            )
            if record:
                record["source_header_row_number"] = int(header_row_number)
                records.append(record)
    return records


def _load_linkage_records(dataset_root: Path, override: Mapping[str, Any]) -> List[Dict[str, Any]]:
    relative_path = str(override.get("relative_path") or "")
    path = dataset_root / relative_path
    suffix = path.suffix.lower()
    if suffix in _DELIMITED_SUFFIXES:
        return _load_delimited_linkage_records(path, override=override)
    if suffix in _SPREADSHEET_SUFFIXES:
        return _load_spreadsheet_linkage_records(path, override=override)
    raise ValueError(f"Unsupported WSI linkage override file type: {relative_path}")


def _wsi_record_match_tokens(wsi_record: Mapping[str, Any]) -> List[str]:
    tokens: List[str] = []
    relative_path = str(wsi_record.get("relative_path") or "")
    tokens.extend(_identifier_match_tokens(relative_path))
    tokens.extend(_identifier_match_tokens(Path(relative_path).name))
    for item in wsi_record.get("slide_identifier_candidates", []):
        if isinstance(item, Mapping):
            tokens.extend(_identifier_match_tokens(item.get("value")))
    return sorted(dict.fromkeys(tokens))


def _linkage_row_match_tokens(row: Mapping[str, str], override: Mapping[str, Any]) -> List[Tuple[str, str]]:
    tokens: List[Tuple[str, str]] = []
    for field_name in list(override.get("wsi_match_fields") or []):
        normalized_field_name = _normalize_name(str(field_name), default="")
        value = str(row.get(normalized_field_name) or "").strip()
        if not value:
            continue
        for token in _identifier_match_tokens(value):
            tokens.append((token, str(field_name)))
    return sorted(dict.fromkeys(tokens))


def _derive_wsi_patient_linkage_rows(
    *,
    dataset_root: Path,
    manifest_records: Sequence[Mapping[str, Any]],
    linkage_overrides: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    manifest_records_by_path = {str(record.get("relative_path") or ""): record for record in manifest_records}
    rows: List[Dict[str, Any]] = []
    for override in linkage_overrides:
        override_id = str(override.get("override_id") or "")
        metadata_relative_path = str(override.get("relative_path") or "")
        metadata_record = manifest_records_by_path.get(metadata_relative_path)
        if not metadata_record:
            raise ValueError(f"WSI linkage override metadata manifest not found: {metadata_relative_path}")
        wsi_records = [
            record
            for record in manifest_records
            if str(record.get("artifact_kind") or "") == "whole_slide_image"
            and _linkage_override_applies_to_record(override, record)
        ]
        token_to_wsi_records: Dict[str, List[Mapping[str, Any]]] = {}
        for wsi_record in wsi_records:
            for token in _wsi_record_match_tokens(wsi_record):
                token_to_wsi_records.setdefault(token, []).append(wsi_record)

        linkage_records = _load_linkage_records(dataset_root, override)
        excluded_tokens = {
            token
            for value in list(override.get("excluded_wsi_match_values") or [])
            for token in _identifier_match_tokens(value)
        }
        for linkage_record in linkage_records:
            normalized_row = dict(linkage_record.get("normalized_row") or {})
            patient_identifier = _row_value_from_fields(normalized_row, list(override.get("patient_id_fields") or []))
            if not patient_identifier:
                continue
            slide_identifier = _row_value_from_fields(normalized_row, list(override.get("slide_id_fields") or []))
            sample_identifier = _row_value_from_fields(normalized_row, list(override.get("sample_id_fields") or []))
            matched_records: Dict[str, Tuple[Mapping[str, Any], str, str]] = {}
            for token, match_field_name in _linkage_row_match_tokens(normalized_row, override):
                if token in excluded_tokens:
                    continue
                for wsi_record in token_to_wsi_records.get(token, []):
                    wsi_relative_path = str(wsi_record.get("relative_path") or "")
                    matched_records.setdefault(wsi_relative_path, (wsi_record, token, match_field_name))
            for wsi_relative_path, (wsi_record, matched_token, match_field_name) in sorted(matched_records.items()):
                linkage_id = sha256_text(
                    "|".join(
                        [
                            _WSI_PATIENT_LINKAGE_SCHEMA_VERSION,
                            override_id,
                            wsi_relative_path,
                            metadata_relative_path,
                            patient_identifier,
                            slide_identifier,
                            sample_identifier,
                        ]
                    )
                )
                rows.append(
                    {
                        "schema_version": _WSI_PATIENT_LINKAGE_SCHEMA_VERSION,
                        "linkage_id": linkage_id,
                        "linkage_id_algorithm": "sha256_schema_override_wsi_metadata_patient_slide_sample",
                        "repository_id": str(wsi_record.get("repository_id") or ""),
                        "override_id": override_id,
                        "wsi_artifact_id": str(wsi_record.get("artifact_id") or ""),
                        "wsi_relative_path": wsi_relative_path,
                        "wsi_artifact_kind": str(wsi_record.get("artifact_kind") or ""),
                        "metadata_artifact_id": str(metadata_record.get("artifact_id") or ""),
                        "metadata_relative_path": metadata_relative_path,
                        "metadata_artifact_kind": str(metadata_record.get("artifact_kind") or ""),
                        "patient_identifier": patient_identifier,
                        "slide_identifier": slide_identifier or matched_token,
                        "sample_identifier": sample_identifier,
                        "match_field_name": match_field_name,
                        "matched_token": matched_token,
                        "match_rule": "configured_field_normalized_token_overlap",
                        "confidence": "configured_exact_or_normalized_identifier_match",
                        "evidence": [
                            {"kind": "table_column", "value": match_field_name},
                            {"kind": "image_metadata", "value": Path(wsi_relative_path).name},
                            {"kind": "other", "value": f"override_id:{override_id}"},
                        ],
                        "provenance": {
                            "source_metadata_relative_path": metadata_relative_path,
                            "source_table_name": str(linkage_record.get("source_table_name") or ""),
                            "source_header_row_number": int(linkage_record.get("source_header_row_number") or 1),
                            "source_row_number": int(linkage_record.get("source_row_number") or 0),
                            "configured_patient_id_fields": list(override.get("patient_id_fields") or []),
                            "configured_wsi_match_fields": list(override.get("wsi_match_fields") or []),
                            "configured_slide_id_fields": list(override.get("slide_id_fields") or []),
                            "configured_sample_id_fields": list(override.get("sample_id_fields") or []),
                        },
                    }
                )
    deduped_rows: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        linkage_id = str(row.get("linkage_id") or "")
        existing = deduped_rows.get(linkage_id)
        if existing is None or (
            str(row.get("metadata_relative_path") or ""),
            int(row.get("provenance", {}).get("source_row_number") or 0),
            str(row.get("match_field_name") or ""),
        ) < (
            str(existing.get("metadata_relative_path") or ""),
            int(existing.get("provenance", {}).get("source_row_number") or 0),
            str(existing.get("match_field_name") or ""),
        ):
            deduped_rows[linkage_id] = row
    return sorted(
        deduped_rows.values(),
        key=lambda row: (str(row["wsi_relative_path"]), str(row["override_id"]), str(row["linkage_id"])),
    )


def _tcga_wsi_barcode_fields(relative_path: str) -> Dict[str, str]:
    basename = Path(str(relative_path or "")).name
    stem = basename
    for suffix in sorted(_WSI_SUFFIXES, key=len, reverse=True):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    search_text = stem.replace("_", "-")
    patient_match = _TCGA_PATIENT_BARCODE_PATTERN.search(search_text)
    if not patient_match:
        return {}
    slide_matches = [match.group(1).upper() for match in _TCGA_WSI_BARCODE_PATTERN.finditer(search_text)]
    patient_identifier = patient_match.group(1).upper()
    slide_identifier = max(slide_matches, key=len) if slide_matches else patient_identifier
    slide_parts = slide_identifier.split("-")
    sample_identifier = "-".join(slide_parts[:4]) if len(slide_parts) >= 4 else ""
    return {
        "patient_identifier": patient_identifier,
        "slide_identifier": slide_identifier,
        "sample_identifier": sample_identifier,
    }


def _derive_tcga_wsi_filename_linkage_rows(
    *,
    manifest_records: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for wsi_record in sorted(
        (
            record
            for record in manifest_records
            if str(record.get("artifact_kind") or "") == "whole_slide_image"
        ),
        key=lambda record: str(record.get("relative_path") or ""),
    ):
        wsi_relative_path = str(wsi_record.get("relative_path") or "")
        barcode_fields = _tcga_wsi_barcode_fields(wsi_relative_path)
        if not barcode_fields:
            continue
        patient_identifier = barcode_fields["patient_identifier"]
        slide_identifier = barcode_fields["slide_identifier"]
        sample_identifier = barcode_fields["sample_identifier"]
        linkage_id = sha256_text(
            "|".join(
                [
                    _WSI_PATIENT_LINKAGE_SCHEMA_VERSION,
                    _TCGA_FILENAME_LINKAGE_RULE_ID,
                    wsi_relative_path,
                    patient_identifier,
                    slide_identifier,
                    sample_identifier,
                ]
            )
        )
        rows.append(
            {
                "schema_version": _WSI_PATIENT_LINKAGE_SCHEMA_VERSION,
                "linkage_id": linkage_id,
                "linkage_id_algorithm": "sha256_schema_tcga_wsi_filename_patient_slide_sample",
                "repository_id": str(wsi_record.get("repository_id") or ""),
                "override_id": _TCGA_FILENAME_LINKAGE_RULE_ID,
                "wsi_artifact_id": str(wsi_record.get("artifact_id") or ""),
                "wsi_relative_path": wsi_relative_path,
                "wsi_artifact_kind": str(wsi_record.get("artifact_kind") or ""),
                "metadata_artifact_id": sha256_text(_TCGA_FILENAME_LINKAGE_SOURCE),
                "metadata_relative_path": _TCGA_FILENAME_LINKAGE_SOURCE,
                "metadata_artifact_kind": "filename_derived_identifier",
                "patient_identifier": patient_identifier,
                "slide_identifier": slide_identifier,
                "sample_identifier": sample_identifier,
                "match_field_name": "wsi_filename",
                "matched_token": slide_identifier,
                "match_rule": "tcga_wsi_filename_barcode_parse",
                "confidence": "tcga_barcode_convention",
                "evidence": [
                    {"kind": "image_metadata", "value": Path(wsi_relative_path).name},
                    {"kind": "other", "value": _TCGA_FILENAME_LINKAGE_SOURCE},
                ],
                "provenance": {
                    "source_metadata_relative_path": _TCGA_FILENAME_LINKAGE_SOURCE,
                    "source_table_name": "",
                    "source_header_row_number": 0,
                    "source_row_number": 0,
                    "filename_barcode_parser": _TCGA_FILENAME_LINKAGE_RULE_ID,
                    "parsed_patient_barcode": patient_identifier,
                    "parsed_slide_barcode": slide_identifier,
                    "parsed_sample_barcode": sample_identifier,
                },
            }
        )
    return rows


def _dedupe_wsi_patient_linkage_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    deduped_rows: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        linkage_id = str(row.get("linkage_id") or "")
        if not linkage_id:
            continue
        existing = deduped_rows.get(linkage_id)
        if existing is None or (
            str(row.get("metadata_relative_path") or ""),
            int(row.get("provenance", {}).get("source_row_number") or 0),
            str(row.get("match_field_name") or ""),
        ) < (
            str(existing.get("metadata_relative_path") or ""),
            int(existing.get("provenance", {}).get("source_row_number") or 0),
            str(existing.get("match_field_name") or ""),
        ):
            deduped_rows[linkage_id] = dict(row)
    return sorted(
        deduped_rows.values(),
        key=lambda row: (str(row["wsi_relative_path"]), str(row["override_id"]), str(row["linkage_id"])),
    )


def _summarize_wsi_patient_linkage_rows(
    *,
    rows: Sequence[Mapping[str, Any]],
    linkage_overrides: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    rows_by_override: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        rows_by_override.setdefault(str(row.get("override_id") or ""), []).append(row)
    override_summaries: List[Dict[str, Any]] = []
    for override in linkage_overrides:
        override_id = str(override.get("override_id") or "")
        override_rows = rows_by_override.get(override_id, [])
        override_summaries.append(
            {
                "override_id": override_id,
                "metadata_relative_path": str(override.get("relative_path") or ""),
                "linkage_row_count": int(len(override_rows)),
                "mapped_wsi_count": len({str(row.get("wsi_relative_path") or "") for row in override_rows}),
                "mapped_patient_count": len({str(row.get("patient_identifier") or "") for row in override_rows}),
                "mapped_sample_count": len(
                    {str(row.get("sample_identifier") or "") for row in override_rows if str(row.get("sample_identifier") or "")}
                ),
            }
        )
    derived_rule_summaries: List[Dict[str, Any]] = []
    configured_override_ids = {str(override.get("override_id") or "") for override in linkage_overrides}
    for rule_id in sorted(
        {
            str(row.get("override_id") or "")
            for row in rows
            if str(row.get("override_id") or "") and str(row.get("override_id") or "") not in configured_override_ids
        }
    ):
        rule_rows = rows_by_override.get(rule_id, [])
        derived_rule_summaries.append(
            {
                "rule_id": rule_id,
                "linkage_row_count": int(len(rule_rows)),
                "mapped_wsi_count": len({str(row.get("wsi_relative_path") or "") for row in rule_rows}),
                "mapped_patient_count": len({str(row.get("patient_identifier") or "") for row in rule_rows}),
                "mapped_sample_count": len(
                    {str(row.get("sample_identifier") or "") for row in rule_rows if str(row.get("sample_identifier") or "")}
                ),
            }
        )
    return {
        "schema_version": _WSI_PATIENT_LINKAGE_SUMMARY_SCHEMA_VERSION,
        "linkage_row_count": int(len(rows)),
        "mapped_wsi_count": len({str(row.get("wsi_relative_path") or "") for row in rows}),
        "mapped_patient_count": len({str(row.get("patient_identifier") or "") for row in rows}),
        "mapped_metadata_artifact_count": len({str(row.get("metadata_relative_path") or "") for row in rows}),
        "override_summaries": sorted(override_summaries, key=lambda row: str(row.get("override_id") or "")),
        "derived_rule_summaries": derived_rule_summaries,
    }


def _enrich_wsi_records_with_patient_linkage_summary(
    manifest_records: Sequence[Mapping[str, Any]],
    *,
    linkage_rows: Sequence[Mapping[str, Any]],
    linkage_artifact_relative_path: str,
) -> List[Dict[str, Any]]:
    rows_by_wsi_path: Dict[str, List[Mapping[str, Any]]] = {}
    for row in linkage_rows:
        wsi_relative_path = str(row.get("wsi_relative_path") or "")
        if wsi_relative_path:
            rows_by_wsi_path.setdefault(wsi_relative_path, []).append(row)
    records: List[Dict[str, Any]] = []
    for record in manifest_records:
        row = dict(record)
        artifact_kind = str(row.get("artifact_kind") or "")
        relative_path = str(row.get("relative_path") or "")
        if artifact_kind == "whole_slide_image":
            matching_rows = rows_by_wsi_path.get(relative_path, [])
        elif artifact_kind == "whole_slide_image_directory":
            prefix = relative_path.rstrip("/") + "/"
            matching_rows = [
                linkage_row
                for wsi_relative_path, linkage_rows_for_wsi in rows_by_wsi_path.items()
                if wsi_relative_path.startswith(prefix)
                for linkage_row in linkage_rows_for_wsi
            ]
        else:
            records.append(row)
            continue
        if matching_rows:
            row["wsi_patient_linkage"] = {
                "schema_version": _WSI_PATIENT_LINKAGE_MANIFEST_SCHEMA_VERSION,
                "linkage_artifact_relative_path": linkage_artifact_relative_path,
                "linkage_row_count": int(len(matching_rows)),
                "mapped_patient_count": len({str(item.get("patient_identifier") or "") for item in matching_rows}),
                "patient_identifier_sample": sorted(
                    {str(item.get("patient_identifier") or "") for item in matching_rows if str(item.get("patient_identifier") or "")}
                )[:5],
                "metadata_relative_path_sample": sorted(
                    {str(item.get("metadata_relative_path") or "") for item in matching_rows if str(item.get("metadata_relative_path") or "")}
                )[:5],
                "evidence": [{"kind": "other", "value": "derived_wsi_patient_linkage"}],
            }
        records.append(row)
    return records


def _enrich_wsi_manifest_metadata_context(
    manifest_records: Sequence[Mapping[str, Any]],
    *,
    linkage_overrides: Sequence[Mapping[str, Any]] = (),
) -> List[Dict[str, Any]]:
    records = [dict(record) for record in manifest_records]
    metadata_records = [
        record
        for record in records
        if str(record.get("media_category") or "") in _METADATA_MEDIA_CATEGORIES
        and str(record.get("artifact_kind") or "") != "whole_slide_image_directory"
    ]
    metadata_records_by_path = {str(record.get("relative_path") or ""): record for record in metadata_records}
    missing_override_paths = sorted(
        {
            str(override.get("relative_path") or "")
            for override in linkage_overrides
            if str(override.get("relative_path") or "") not in metadata_records_by_path
        }
    )
    if missing_override_paths:
        raise ValueError(
            "WSI linkage override metadata files were not found in the built manifest index: "
            + ", ".join(missing_override_paths)
        )
    for record in records:
        artifact_kind = str(record.get("artifact_kind") or "")
        if artifact_kind not in {"whole_slide_image", "whole_slide_image_directory"}:
            continue
        relative_path = str(record.get("relative_path") or "")
        parent = relative_path if bool(record.get("is_directory")) else _manifest_parent(relative_path)
        candidates: List[Dict[str, Any]] = []
        for metadata_record in metadata_records:
            metadata_path = str(metadata_record.get("relative_path") or "")
            if not metadata_path or metadata_path == str(record.get("relative_path") or ""):
                continue
            distance = _directory_distance(parent, _manifest_parent(metadata_path))
            if distance is None or distance > 2:
                continue
            linkage_types = _manifest_linkage_types(metadata_record)
            field_sample = _manifest_field_name_sample(metadata_record)
            if not linkage_types and not field_sample:
                continue
            candidates.append(
                {
                    "relative_path": metadata_path,
                    "artifact_kind": str(metadata_record.get("artifact_kind") or ""),
                    "media_category": str(metadata_record.get("media_category") or ""),
                    "directory_distance": int(distance),
                    "linkage_types": linkage_types,
                    "linkage_role": _metadata_linkage_role(linkage_types),
                    "field_name_sample": field_sample,
                    "candidate_source": "directory_proximity",
                    "evidence": [{"kind": "path_token", "value": _manifest_parent(metadata_path) or "."}],
                }
            )
        for override in linkage_overrides:
            if not _linkage_override_applies_to_record(override, record):
                continue
            metadata_record = metadata_records_by_path[str(override.get("relative_path") or "")]
            candidates.append(
                _configured_metadata_candidate(
                    wsi_record=record,
                    metadata_record=metadata_record,
                    override=override,
                )
            )
        candidates = _dedupe_metadata_candidates(candidates)
        if candidates:
            record["nearby_metadata_candidates"] = candidates[:_MAX_NEARBY_METADATA_CANDIDATES]
    return records


def _artifact_family_key(
    *,
    inventory_record: Mapping[str, Any],
    bounded_view_record: Mapping[str, Any] | None,
    manifest_record: Mapping[str, Any],
) -> str:
    parts = [
        f"artifact_kind={manifest_record.get('artifact_kind')}",
        f"media_category={inventory_record.get('media_category')}",
        f"basename={inventory_record.get('basename')}",
    ]
    if bounded_view_record and isinstance(bounded_view_record.get("view"), Mapping):
        view = bounded_view_record["view"]
        header_row = view.get("header_row")
        if isinstance(header_row, list) and header_row:
            header_signature = ",".join(
                _normalize_name(str(item), default=f"column_{index + 1}")
                for index, item in enumerate(header_row[:8])
            )
            parts.append(f"header={header_signature}")
        sheet_previews = view.get("sheet_previews")
        if isinstance(sheet_previews, list) and sheet_previews:
            first_sheet = sheet_previews[0]
            if isinstance(first_sheet, Mapping):
                sheet_name = str(first_sheet.get("sheet_name") or "").strip()
                if sheet_name:
                    parts.append(f"sheet={sheet_name}")
                preview_rows = first_sheet.get("preview_rows")
                if isinstance(preview_rows, list) and preview_rows:
                    spreadsheet_header, _, _ = _choose_header_row(preview_rows)
                    if spreadsheet_header:
                        header_signature = ",".join(
                            _normalize_name(str(item), default=f"column_{index + 1}")
                            for index, item in enumerate(spreadsheet_header[:8])
                        )
                        parts.append(f"sheet_header={header_signature}")
        json_keys = view.get("json_top_level_keys")
        if isinstance(json_keys, list) and json_keys:
            parts.append(f"json_keys={','.join(str(key) for key in json_keys[:8])}")
        xml_root_tag = str(view.get("xml_root_tag") or "").strip()
        if xml_root_tag:
            parts.append(f"xml_root={xml_root_tag}")
    return "|".join(parts)


def _build_artifact_family_summary(
    *,
    dataset_root: Path,
    family_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for row in family_rows:
        family_key = str(row.get("family_key") or "")
        if not family_key:
            continue
        bucket = grouped.setdefault(
            family_key,
            {
                "family_key": family_key,
                "artifact_count": 0,
                "artifact_kinds": set(),
                "media_categories": set(),
                "example_relative_paths": [],
            },
        )
        bucket["artifact_count"] += 1
        bucket["artifact_kinds"].add(str(row.get("artifact_kind") or ""))
        bucket["media_categories"].add(str(row.get("media_category") or ""))
        example_paths: List[str] = bucket["example_relative_paths"]
        relative_path = str(row.get("relative_path") or "")
        if relative_path and len(example_paths) < 3:
            example_paths.append(relative_path)

    families: List[Dict[str, Any]] = []
    for family_key, payload in sorted(grouped.items(), key=lambda item: (-int(item[1]["artifact_count"]), item[0])):
        families.append(
            {
                "family_key": family_key,
                "artifact_count": int(payload["artifact_count"]),
                "artifact_kinds": sorted(str(item) for item in payload["artifact_kinds"] if str(item)),
                "media_categories": sorted(str(item) for item in payload["media_categories"] if str(item)),
                "example_relative_paths": list(payload["example_relative_paths"]),
            }
        )
    return {
        "schema_version": "artifact_family_summary_v1",
        "dataset_root": str(dataset_root),
        "repository_id": _repository_id(dataset_root),
        "family_count": len(families),
        "artifact_count": len(family_rows),
        "families": families,
        "provenance": {
            "builder_name": "artifact_family_summary_builder",
            "builder_module": "data_discovery.dataset_index",
            "builder_version": "artifact_family_summary_v1",
        },
    }


def _family_size_bucket(size: int) -> str:
    if size <= 0:
        return "0"
    if size == 1:
        return "1"
    if size <= 4:
        return "2-4"
    if size <= 9:
        return "5-9"
    if size <= 24:
        return "10-24"
    if size <= 49:
        return "25-49"
    if size <= 99:
        return "50-99"
    return "100+"


def _build_dataset_profile(
    *,
    inventory_records: Sequence[Mapping[str, Any]],
    bounded_view_records: Sequence[Mapping[str, Any]],
    manifest_records: Sequence[Mapping[str, Any]],
    artifact_family_summary: Mapping[str, Any],
) -> Dict[str, Any]:
    artifact_kind_counts: Counter[str] = Counter()
    observed_entity_counts: Counter[str] = Counter()
    linkage_entity_type_counts: Counter[str] = Counter()
    linkage_link_type_counts: Counter[str] = Counter()
    family_size_distribution: Counter[str] = Counter()
    manifests_with_fields = 0
    manifests_with_key_candidates = 0
    manifests_with_linkage_candidates = 0
    manifests_with_time_fields = 0

    for manifest_record in manifest_records:
        artifact_kind_counts[str(manifest_record.get("artifact_kind") or "unknown")] += 1
        if list(manifest_record.get("field_inventory") or []):
            manifests_with_fields += 1
        if list(manifest_record.get("key_candidates") or []):
            manifests_with_key_candidates += 1
        linkage_candidates = list(manifest_record.get("linkage_candidates") or [])
        if linkage_candidates:
            manifests_with_linkage_candidates += 1
            for linkage_candidate in linkage_candidates:
                if not isinstance(linkage_candidate, Mapping):
                    continue
                linkage_entity_type_counts[str(linkage_candidate.get("entity_type") or "unknown")] += 1
                linkage_link_type_counts[str(linkage_candidate.get("link_type") or "unknown")] += 1
        if list(manifest_record.get("time_fields") or []):
            manifests_with_time_fields += 1
        for observed_entity in list(manifest_record.get("observed_entities") or []):
            observed_entity_counts[str(observed_entity)] += 1

    inventory_media_counts = Counter(str(record.get("media_category") or "unknown") for record in inventory_records)
    bounded_view_media_counts = Counter(str(record.get("media_category") or "unknown") for record in bounded_view_records)
    manifest_media_counts = Counter(str(record.get("media_category") or "unknown") for record in manifest_records)

    parser_yield_summary: Dict[str, Dict[str, int]] = {}
    media_categories = sorted(
        set(inventory_media_counts.keys()) | set(bounded_view_media_counts.keys()) | set(manifest_media_counts.keys())
    )
    for media_category in media_categories:
        parser_yield_summary[media_category] = {
            "inventory_count": int(inventory_media_counts.get(media_category, 0)),
            "bounded_view_count": int(bounded_view_media_counts.get(media_category, 0)),
            "artifact_manifest_count": int(manifest_media_counts.get(media_category, 0)),
        }

    family_rows = artifact_family_summary.get("families")
    top_families: List[Dict[str, Any]] = []
    if isinstance(family_rows, list):
        for family_row in family_rows:
            if not isinstance(family_row, Mapping):
                continue
            artifact_count = int(family_row.get("artifact_count") or 0)
            family_size_distribution[_family_size_bucket(artifact_count)] += 1
            if len(top_families) < 10:
                top_families.append(
                    {
                        "family_key": str(family_row.get("family_key") or ""),
                        "artifact_count": artifact_count,
                        "artifact_kinds": list(family_row.get("artifact_kinds") or []),
                        "example_relative_paths": list(family_row.get("example_relative_paths") or []),
                    }
                )

    return {
        "artifact_kind_counts": dict(sorted(artifact_kind_counts.items())),
        "entity_coverage_summary": {
            "observed_entity_counts": dict(sorted(observed_entity_counts.items())),
            "linkage_entity_type_counts": dict(sorted(linkage_entity_type_counts.items())),
            "linkage_link_type_counts": dict(sorted(linkage_link_type_counts.items())),
        },
        "family_size_distribution": dict(sorted(family_size_distribution.items())),
        "field_coverage_summary": {
            "artifacts_with_field_inventory_count": int(manifests_with_fields),
            "artifacts_with_key_candidates_count": int(manifests_with_key_candidates),
            "artifacts_with_linkage_candidates_count": int(manifests_with_linkage_candidates),
            "artifacts_with_time_fields_count": int(manifests_with_time_fields),
        },
        "parser_yield_summary": parser_yield_summary,
        "top_families": top_families,
    }


def _build_qa_check(
    status: str,
    *,
    checked_count: int | None = None,
    message: str | None = None,
    sample_values: Sequence[str] | None = None,
    details: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"status": status}
    if checked_count is not None:
        payload["checked_count"] = int(checked_count)
    if message:
        payload["message"] = message
    if sample_values:
        payload["sample_values"] = list(sample_values)
    if details:
        payload.update({str(key): value for key, value in details.items()})
    return payload


def _check_sequence_match(
    *,
    expected_values: Sequence[str],
    actual_values: Sequence[str],
    message: str,
) -> Dict[str, Any]:
    if list(actual_values) != list(expected_values):
        max_checked = min(len(actual_values), len(expected_values))
        mismatch_index = 0
        while mismatch_index < max_checked and actual_values[mismatch_index] == expected_values[mismatch_index]:
            mismatch_index += 1
        return _build_qa_check(
            "error",
            checked_count=max_checked,
            message=message,
            details={
                "mismatch_index": mismatch_index,
                "expected_value": expected_values[mismatch_index] if mismatch_index < len(expected_values) else "",
                "actual_value": actual_values[mismatch_index] if mismatch_index < len(actual_values) else "",
                "expected_count": len(expected_values),
                "actual_count": len(actual_values),
            },
        )
    return _build_qa_check("ok", checked_count=len(actual_values))


def _check_unique_values(values: Sequence[str], *, message: str) -> Dict[str, Any]:
    duplicates = [value for value, count in Counter(values).items() if count > 1]
    if duplicates:
        return _build_qa_check(
            "error",
            checked_count=len(values),
            message=message,
            sample_values=sorted(duplicates)[:5],
            details={"duplicate_count": len(duplicates)},
        )
    return _build_qa_check("ok", checked_count=len(values))


def _check_manifest_ids(manifest_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    for index, manifest_record in enumerate(manifest_records):
        relative_path = str(manifest_record.get("relative_path") or "")
        expected_artifact_id = sha256_text(relative_path)
        actual_artifact_id = str(manifest_record.get("artifact_id") or "")
        if actual_artifact_id != expected_artifact_id:
            return _build_qa_check(
                "error",
                checked_count=index + 1,
                message="artifact_id does not match sha256(relative_path)",
                details={
                    "relative_path": relative_path,
                    "expected_artifact_id": expected_artifact_id,
                    "actual_artifact_id": actual_artifact_id,
                },
            )
    return _build_qa_check("ok", checked_count=len(manifest_records))


def _check_manifest_provenance(
    *,
    manifest_records: Sequence[Mapping[str, Any]],
    bounded_view_records_by_relative_path: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    required_keys = (
        "source_relative_path",
        "source_inventory_schema_version",
        "manifest_builder_name",
        "manifest_builder_version",
    )
    for index, manifest_record in enumerate(manifest_records):
        relative_path = str(manifest_record.get("relative_path") or "")
        provenance = manifest_record.get("provenance")
        if not isinstance(provenance, Mapping):
            return _build_qa_check(
                "error",
                checked_count=index + 1,
                message="manifest provenance is missing or invalid",
                details={"relative_path": relative_path},
            )
        for key in required_keys:
            if not str(provenance.get(key) or "").strip():
                return _build_qa_check(
                    "error",
                    checked_count=index + 1,
                    message="manifest provenance is incomplete",
                    details={"relative_path": relative_path, "missing_key": key},
                )
        if relative_path in bounded_view_records_by_relative_path and not str(
            provenance.get("source_bounded_view_schema_version") or ""
        ).strip():
            return _build_qa_check(
                "error",
                checked_count=index + 1,
                message="manifest is missing bounded-view provenance for a previewed artifact",
                details={"relative_path": relative_path},
            )
    return _build_qa_check("ok", checked_count=len(manifest_records))


def _check_family_summary_consistency(
    *,
    manifest_count: int,
    family_rows: Sequence[Mapping[str, Any]],
    artifact_family_summary: Mapping[str, Any],
) -> Dict[str, Any]:
    family_count = int(artifact_family_summary.get("family_count") or 0)
    recorded_artifact_count = int(artifact_family_summary.get("artifact_count") or 0)
    summed_artifact_count = sum(int(row.get("artifact_count") or 0) for row in family_rows)
    if family_count != len(family_rows):
        return _build_qa_check(
            "error",
            checked_count=len(family_rows),
            message="artifact family summary family_count does not match family rows",
            details={"recorded_family_count": family_count, "actual_family_count": len(family_rows)},
        )
    if recorded_artifact_count != manifest_count or summed_artifact_count != manifest_count:
        return _build_qa_check(
            "error",
            checked_count=len(family_rows),
            message="artifact family summary artifact counts do not match manifest count",
            details={
                "recorded_artifact_count": recorded_artifact_count,
                "summed_family_artifact_count": summed_artifact_count,
                "manifest_count": manifest_count,
            },
        )
    return _build_qa_check("ok", checked_count=len(family_rows))


def _validate_manifest_schema(
    manifest_records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    schema_path = Path(__file__).resolve().parent / "schemas" / "artifact_manifest.schema.json"
    try:
        import jsonschema  # type: ignore
    except Exception as exc:
        return _build_qa_check(
            "skipped",
            checked_count=0,
            message="jsonschema is unavailable",
            details={"reason": f"{exc.__class__.__name__}: {exc}"},
        )

    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return _build_qa_check(
            "error",
            checked_count=0,
            message="artifact manifest schema could not be loaded",
            details={"reason": f"{exc.__class__.__name__}: {exc}", "schema_path": str(schema_path)},
        )

    for index, manifest_record in enumerate(manifest_records):
        try:
            jsonschema.validate(dict(manifest_record), schema)
        except Exception as exc:
            return _build_qa_check(
                "error",
                checked_count=index + 1,
                message="artifact manifest schema validation failed",
                details={
                    "relative_path": str(manifest_record.get("relative_path") or ""),
                    "schema_path": str(schema_path),
                    "error": _trim_text(str(exc), max_chars=400),
                },
            )
    return _build_qa_check(
        "ok",
        checked_count=len(manifest_records),
        details={"schema_path": str(schema_path)},
    )


def _build_dataset_index_qa(
    *,
    inventory_records: Sequence[Mapping[str, Any]],
    bounded_view_records: Sequence[Mapping[str, Any]],
    manifest_records: Sequence[Mapping[str, Any]],
    bounded_view_records_by_relative_path: Mapping[str, Mapping[str, Any]],
    manifest_failure_count: int,
    artifact_family_summary: Mapping[str, Any],
    manifest_failures_path: Path,
) -> Dict[str, Any]:
    inventory_relative_paths = [str(record.get("relative_path") or "") for record in inventory_records]
    bounded_view_relative_paths = [str(record.get("relative_path") or "") for record in bounded_view_records]
    manifest_relative_paths = [str(record.get("relative_path") or "") for record in manifest_records]
    candidate_bounded_view_count = sum(1 for record in inventory_records if bool(record.get("bounded_view_candidate")))
    expected_bounded_view_relative_paths = [
        str(record.get("relative_path") or "") for record in inventory_records if bool(record.get("bounded_view_candidate"))
    ]
    family_rows = list(artifact_family_summary.get("families") or [])

    checks = {
        "inventory_relative_paths_unique": _check_unique_values(
            inventory_relative_paths,
            message="duplicate relative_path values detected in inventory records",
        ),
        "bounded_view_relative_paths_unique": _check_unique_values(
            bounded_view_relative_paths,
            message="duplicate relative_path values detected in bounded view records",
        ),
        "manifest_relative_paths_unique": _check_unique_values(
            manifest_relative_paths,
            message="duplicate relative_path values detected in artifact manifests",
        ),
        "manifest_artifact_ids_unique": _check_unique_values(
            [str(record.get("artifact_id") or "") for record in manifest_records],
            message="duplicate artifact_id values detected in artifact manifests",
        ),
        "manifest_sequence_matches_inventory": _check_sequence_match(
            expected_values=inventory_relative_paths,
            actual_values=manifest_relative_paths,
            message="artifact manifests must preserve inventory traversal order",
        ),
        "bounded_view_sequence_matches_inventory_subset": _check_sequence_match(
            expected_values=expected_bounded_view_relative_paths,
            actual_values=bounded_view_relative_paths,
            message="bounded views must preserve inventory traversal order over previewable artifacts",
        ),
        "manifest_artifact_ids_match_relative_paths": _check_manifest_ids(manifest_records),
        "manifest_count_matches_inventory_count": _build_qa_check(
            "ok" if len(manifest_records) == len(inventory_records) else "error",
            checked_count=len(manifest_records),
            details={
                "manifest_count": len(manifest_records),
                "inventory_count": len(inventory_records),
            },
        ),
        "bounded_view_count_matches_candidates": _build_qa_check(
            "ok" if len(bounded_view_records) == candidate_bounded_view_count else "error",
            checked_count=len(bounded_view_records),
            details={
                "bounded_view_count": len(bounded_view_records),
                "bounded_view_candidate_count": candidate_bounded_view_count,
            },
        ),
        "bounded_views_have_inventory_records": _build_qa_check(
            "ok" if set(bounded_view_relative_paths).issubset(set(inventory_relative_paths)) else "error",
            checked_count=len(bounded_view_records),
            message="bounded view records must map to inventory records",
        ),
        "manifests_have_inventory_records": _build_qa_check(
            "ok" if set(manifest_relative_paths).issubset(set(inventory_relative_paths)) else "error",
            checked_count=len(manifest_records),
            message="artifact manifests must map to inventory records",
        ),
        "manifest_provenance_complete": _check_manifest_provenance(
            manifest_records=manifest_records,
            bounded_view_records_by_relative_path=bounded_view_records_by_relative_path,
        ),
        "artifact_family_summary_consistent": _check_family_summary_consistency(
            manifest_count=len(manifest_records),
            family_rows=[row for row in family_rows if isinstance(row, Mapping)],
            artifact_family_summary=artifact_family_summary,
        ),
        "manifest_failure_artifact_exists": _build_qa_check(
            "ok" if manifest_failures_path.exists() else "error",
            checked_count=1,
            details={"path": str(manifest_failures_path)},
        ),
        "manifest_failure_count_consistent": _build_qa_check(
            "ok" if manifest_failure_count >= 0 else "error",
            checked_count=1,
            details={"manifest_failure_count": int(manifest_failure_count)},
        ),
        "manifest_schema_validation": _validate_manifest_schema(manifest_records),
    }

    error_count = sum(1 for result in checks.values() if str(result.get("status") or "") == "error")
    skipped_count = sum(1 for result in checks.values() if str(result.get("status") or "") == "skipped")
    qa_summary = {
        "status": "error" if error_count else "ok",
        "error_count": int(error_count),
        "skipped_count": int(skipped_count),
        "checks": checks,
    }
    return qa_summary


def _build_inventory_record(path: Path, *, dataset_root: Path) -> Dict[str, Any]:
    relative_path = path.relative_to(dataset_root).as_posix()
    suffixes = _normalized_suffixes(path)
    mime_type, encoding = mimetypes.guess_type(str(path))
    media_category = _media_category(path)
    sniffed_tabular_text = _sniff_tabular_text(path)
    if sniffed_tabular_text:
        media_category = "delimited_text"
    record = {
        "schema_version": "dataset_index_raw_file_record_v1",
        "relative_path": relative_path,
        "basename": path.name,
        "parent_directory": path.parent.relative_to(dataset_root).as_posix() if path.parent != dataset_root else "",
        "path_parts": list(Path(relative_path).parts),
        "path_depth": len(Path(relative_path).parts),
        "suffix": path.suffix.lower(),
        "suffixes": suffixes,
        "combined_suffix": _combined_suffix(path),
        "mime_type": mime_type or "",
        "mime_encoding": encoding or "",
        "media_category": media_category,
        "size_bytes": int(path.stat().st_size),
        "bounded_view_candidate": _bounded_view_candidate(media_category),
    }
    if sniffed_tabular_text:
        record["detected_delimiter"] = str(sniffed_tabular_text.get("delimiter") or "")
        record["detected_delimiter_name"] = str(sniffed_tabular_text.get("delimiter_name") or "")
        record["tabular_text_column_count_hint"] = int(sniffed_tabular_text.get("column_count_hint") or 0)
        record["tabular_text_sample_row_count"] = int(sniffed_tabular_text.get("sample_row_count") or 0)
    return record


def _build_wsi_directory_inventory_records(inventory_records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    wsi_records = [dict(record) for record in inventory_records if _is_wsi_inventory_record(record)]
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for record in wsi_records:
        parent_directory = str(record.get("parent_directory") or "")
        if not parent_directory:
            continue
        grouped.setdefault(parent_directory, []).append(record)

    directory_records: List[Dict[str, Any]] = []
    for parent_directory in sorted(grouped):
        children = sorted(grouped[parent_directory], key=lambda row: str(row.get("relative_path") or ""))
        if not children:
            continue
        directory_path = Path(parent_directory)
        slide_ids = [
            _slide_identifier_from_path(str(child.get("relative_path") or ""))
            for child in children
            if str(child.get("relative_path") or "")
        ]
        slide_ids = [item for item in dict.fromkeys(slide_ids) if item]
        directory_records.append(
            {
                "schema_version": "dataset_index_raw_file_record_v1",
                "relative_path": parent_directory,
                "basename": directory_path.name,
                "parent_directory": directory_path.parent.as_posix() if str(directory_path.parent) != "." else "",
                "path_parts": list(directory_path.parts),
                "path_depth": len(directory_path.parts),
                "suffix": "",
                "suffixes": [],
                "combined_suffix": "",
                "mime_type": "",
                "mime_encoding": "",
                "media_category": "image",
                "size_bytes": int(sum(int(child.get("size_bytes") or 0) for child in children)),
                "bounded_view_candidate": False,
                "is_directory": True,
                "is_wsi_directory": True,
                "wsi_child_count": len(children),
                "wsi_child_suffixes": sorted({str(child.get("combined_suffix") or child.get("suffix") or "") for child in children}),
                "slide_identifier_values": slide_ids[:_MAX_SLIDE_IDENTIFIER_CANDIDATES],
                "directory_profile": {
                    "profile_kind": "whole_slide_image_directory",
                    "child_artifact_kind": "whole_slide_image",
                    "child_count": len(children),
                    "child_relative_paths_sample": [
                        str(child.get("relative_path") or "") for child in children[:_MAX_SLIDE_IDENTIFIER_CANDIDATES]
                    ],
                },
            }
        )
    return directory_records


def _read_text_lines(path: Path, *, max_chars: int, max_lines: int) -> Tuple[str, List[str], bool]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        snippet_plus_one = handle.read(max(1, int(max_chars)) + 1)
    snippet = snippet_plus_one[: max(1, int(max_chars))]
    lines = snippet.splitlines()
    sample = [_trim_text(line, max_chars=max_chars) for line in lines[: max(1, int(max_lines))]]
    truncated = len(snippet_plus_one) > len(snippet)
    return snippet, sample, truncated


def _build_text_view(
    path: Path,
    *,
    max_chars: int,
    max_lines: int,
) -> Dict[str, Any]:
    snippet, line_sample, truncated = _read_text_lines(path, max_chars=max_chars, max_lines=max_lines)
    view: Dict[str, Any] = {
        "snippet": snippet,
        "line_sample": line_sample,
        "truncated": bool(truncated),
    }
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(payload, Mapping):
                view["json_top_level_keys"] = sorted(str(key) for key in payload.keys())
                view["json_top_level_types"] = {
                    str(key): _json_value_kind(value)
                    for key, value in sorted(payload.items(), key=lambda row: str(row[0]))
                }
            elif isinstance(payload, list):
                view["json_top_level_kind"] = "array"
                view["json_array_length_hint"] = len(payload)
            else:
                view["json_top_level_kind"] = type(payload).__name__
        except Exception as exc:
            view["json_parse_error"] = str(exc)
    if suffix == ".xml":
        try:
            root = ElementTree.fromstring(path.read_text(encoding="utf-8", errors="replace"))
            view["xml_root_tag"] = str(root.tag)
        except Exception as exc:
            view["xml_parse_error"] = str(exc)
    return {
        "view_kind": "text_preview",
        "extractor_name": "text_preview_v2",
        "extractor_status": "ok",
        "view": view,
    }


def _build_delimited_view(
    path: Path,
    *,
    delimiter: str | None,
    max_rows: int,
    max_columns: int,
    max_cell_chars: int,
) -> Dict[str, Any]:
    actual_delimiter = delimiter or ("\t" if path.suffix.lower() == ".tsv" else ",")
    preview_rows: List[List[str]] = []
    raw_column_count_hint = 0
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter=actual_delimiter)
        for row in reader:
            if not raw_column_count_hint:
                raw_column_count_hint = len(row)
            preview_rows.append(_trim_row(row, max_columns=max_columns, max_cell_chars=max_cell_chars))
            if len(preview_rows) >= max(1, int(max_rows)):
                break
    header = preview_rows[0] if preview_rows else []
    header_row, _, _ = _choose_header_row(preview_rows)
    row_identifier_inventory: List[str] = []
    row_identifier_kind = "unknown"
    if raw_column_count_hint >= 20:
        row_identifier_inventory, row_identifier_kind = _extract_delimited_row_identifiers(
            path,
            delimiter=actual_delimiter,
        )
    structure_hints = _build_table_structure_hints(
        header_row=header_row,
        row_identifiers=row_identifier_inventory,
        row_identifier_kind=row_identifier_kind,
        column_count_hint=raw_column_count_hint or len(header),
    )
    return {
        "view_kind": "delimited_preview",
        "extractor_name": "delimited_preview_v2",
        "extractor_status": "ok",
        "view": {
            "delimiter": actual_delimiter,
            "preview_rows": preview_rows,
            "header_row": header,
            "column_count_hint": raw_column_count_hint or len(header),
            "row_identifier_inventory": row_identifier_inventory,
            "row_identifier_kind": row_identifier_kind,
            "structure_hints": structure_hints,
        },
    }


def _build_spreadsheet_view_with_openpyxl(
    path: Path,
    *,
    max_sheets: int,
    max_rows: int,
    max_columns: int,
    max_cell_chars: int,
) -> Dict[str, Any]:
    from openpyxl import load_workbook  # type: ignore

    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet_names = list(workbook.sheetnames)
    sheet_previews: List[Dict[str, Any]] = []
    for sheet_name in sheet_names[: max(1, int(max_sheets))]:
        worksheet = workbook[sheet_name]
        preview_rows: List[List[str]] = []
        for row_values in worksheet.iter_rows(values_only=True):
            trimmed = _trim_row(list(row_values or []), max_columns=max_columns, max_cell_chars=max_cell_chars)
            if any(item != "" for item in trimmed):
                preview_rows.append(trimmed)
            if len(preview_rows) >= max(1, int(max_rows)):
                break
        sheet_previews.append(
            {
                "sheet_name": sheet_name,
                "max_row_hint": int(getattr(worksheet, "max_row", 0) or 0),
                "max_column_hint": int(getattr(worksheet, "max_column", 0) or 0),
                "preview_rows": preview_rows,
            }
        )
    return {
        "view_kind": "spreadsheet_preview",
        "extractor_name": "spreadsheet_preview_openpyxl_v1",
        "extractor_status": "ok",
        "view": {
            "sheet_names": sheet_names,
            "sheet_previews": sheet_previews,
        },
    }


def _build_spreadsheet_view_fallback(path: Path, *, max_sheets: int) -> Dict[str, Any]:
    namespace = {
        "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    }
    sheet_names: List[str] = []
    with zipfile.ZipFile(path) as archive:
        workbook_xml = archive.read("xl/workbook.xml")
        workbook_root = ElementTree.fromstring(workbook_xml)
        for sheet in workbook_root.findall("main:sheets/main:sheet", namespace):
            name = str(sheet.attrib.get("name") or "").strip()
            if name:
                sheet_names.append(name)
            if len(sheet_names) >= max(1, int(max_sheets)):
                break
    return {
        "view_kind": "spreadsheet_preview",
        "extractor_name": "spreadsheet_preview_zipxml_v1",
        "extractor_status": "limited_fallback",
        "view": {
            "sheet_names": sheet_names,
            "sheet_previews": [],
        },
    }


def _build_spreadsheet_view(
    path: Path,
    *,
    max_sheets: int,
    max_rows: int,
    max_columns: int,
    max_cell_chars: int,
) -> Dict[str, Any]:
    try:
        return _build_spreadsheet_view_with_openpyxl(
            path,
            max_sheets=max_sheets,
            max_rows=max_rows,
            max_columns=max_columns,
            max_cell_chars=max_cell_chars,
        )
    except Exception:
        return _build_spreadsheet_view_fallback(path, max_sheets=max_sheets)


def _build_archive_view(path: Path, *, max_members: int) -> Dict[str, Any]:
    member_sample: List[str] = []
    member_count_hint = 0
    suffix = path.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = sorted(info.filename for info in archive.infolist())
            member_count_hint = len(names)
            member_sample = names[: max(1, int(max_members))]
    else:
        with tarfile.open(path, mode="r:*") as archive:
            names = sorted(member.name for member in archive.getmembers())
            member_count_hint = len(names)
            member_sample = names[: max(1, int(max_members))]
    return {
        "view_kind": "archive_preview",
        "extractor_name": "archive_preview_v1",
        "extractor_status": "ok",
        "view": {
            "member_count_hint": int(member_count_hint),
            "member_sample": member_sample,
        },
    }


def _build_bounded_view(
    path: Path,
    *,
    dataset_root: Path,
    inventory_record: Mapping[str, Any],
    max_text_chars: int,
    max_text_lines: int,
    max_tabular_rows: int,
    max_tabular_columns: int,
    max_cell_chars: int,
    max_sheets: int,
    max_archive_members: int,
) -> Dict[str, Any]:
    media_category = str(inventory_record.get("media_category") or "")
    if media_category == "text":
        payload = _build_text_view(path, max_chars=max_text_chars, max_lines=max_text_lines)
    elif media_category == "delimited_text":
        payload = _build_delimited_view(
            path,
            delimiter=str(inventory_record.get("detected_delimiter") or "") or None,
            max_rows=max_tabular_rows,
            max_columns=max_tabular_columns,
            max_cell_chars=max_cell_chars,
        )
    elif media_category == "spreadsheet":
        payload = _build_spreadsheet_view(
            path,
            max_sheets=max_sheets,
            max_rows=max_tabular_rows,
            max_columns=max_tabular_columns,
            max_cell_chars=max_cell_chars,
        )
    elif media_category == "archive":
        payload = _build_archive_view(path, max_members=max_archive_members)
    else:
        payload = {
            "view_kind": "unsupported",
            "extractor_name": "unsupported_v1",
            "extractor_status": "unsupported",
            "view": {},
        }
    return {
        "schema_version": "dataset_index_bounded_file_view_v1",
        "relative_path": path.relative_to(dataset_root).as_posix(),
        "media_category": media_category,
        "size_bytes": int(inventory_record.get("size_bytes") or 0),
        "provenance": {
            "source_relative_path": path.relative_to(dataset_root).as_posix(),
            "extractor_name": str(payload.get("extractor_name") or ""),
            "extractor_status": str(payload.get("extractor_status") or ""),
        },
        **payload,
    }


def _build_bounded_view_error_record(
    *,
    path: Path,
    dataset_root: Path,
    inventory_record: Mapping[str, Any],
    error: Exception,
) -> Dict[str, Any]:
    return {
        "schema_version": "dataset_index_bounded_file_view_v1",
        "relative_path": path.relative_to(dataset_root).as_posix(),
        "media_category": str(inventory_record.get("media_category") or ""),
        "size_bytes": int(inventory_record.get("size_bytes") or 0),
        "provenance": {
            "source_relative_path": path.relative_to(dataset_root).as_posix(),
            "extractor_name": "bounded_view_error_v1",
            "extractor_status": "error",
        },
        "view_kind": "error",
        "extractor_name": "bounded_view_error_v1",
        "extractor_status": "error",
        "view": {
            "error": str(error),
        },
    }


def build_phase1_dataset_index(
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    max_text_chars: int = _DEFAULT_MAX_TEXT_CHARS,
    max_text_lines: int = _DEFAULT_MAX_TEXT_LINES,
    max_tabular_rows: int = _DEFAULT_MAX_TABULAR_ROWS,
    max_tabular_columns: int = _DEFAULT_MAX_TABULAR_COLUMNS,
    max_cell_chars: int = _DEFAULT_MAX_CELL_CHARS,
    max_sheets: int = _DEFAULT_MAX_SHEETS,
    max_archive_members: int = _DEFAULT_MAX_ARCHIVE_MEMBERS,
    show_progress: bool = False,
    include_media_categories: Sequence[str] | None = None,
    linkage_overrides_path: str | Path | None = None,
) -> Dict[str, Any]:
    dataset_root_path = Path(dataset_root).expanduser().resolve()
    if not dataset_root_path.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root_path}")
    if not dataset_root_path.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {dataset_root_path}")

    output_dir_path = Path(output_dir).expanduser().resolve()
    output_dir_path.mkdir(parents=True, exist_ok=True)
    included_media_categories = _normalize_media_category_filter(include_media_categories)
    include_media_category_set = set(included_media_categories)
    linkage_overrides_config_path = Path(linkage_overrides_path).expanduser().resolve() if linkage_overrides_path else None
    linkage_overrides = _load_wsi_linkage_overrides(linkage_overrides_config_path)

    inventory_path = output_dir_path / "raw_file_inventory.jsonl"
    bounded_views_path = output_dir_path / "bounded_file_views.jsonl"
    artifact_manifests_path = output_dir_path / "artifact_manifests.jsonl"
    artifact_family_summary_path = output_dir_path / "artifact_family_summary.json"
    manifest_failures_path = output_dir_path / "manifest_extraction_failures.jsonl"
    wsi_patient_linkage_path = output_dir_path / "wsi_patient_linkage.jsonl"
    wsi_patient_linkage_summary_path = output_dir_path / "wsi_patient_linkage_summary.json"
    summary_path = output_dir_path / "index_build_summary.json"

    scanned_file_count = 0
    inventory_count = 0
    bounded_view_count = 0
    total_size_bytes = 0
    media_category_counts: Counter[str] = Counter()
    combined_suffix_counts: Counter[str] = Counter()
    bounded_view_status_counts: Counter[str] = Counter()
    excluded_media_category_counts: Counter[str] = Counter()
    inventory_error_count = 0
    manifest_count = 0
    manifest_extraction_status_counts: Counter[str] = Counter()
    manifest_failure_count = 0
    wsi_patient_linkage_rows: List[Dict[str, Any]] = []
    inventory_records: List[Dict[str, Any]] = []
    bounded_view_records: List[Dict[str, Any]] = []
    manifest_records: List[Dict[str, Any]] = []
    bounded_view_records_by_relative_path: Dict[str, Dict[str, Any]] = {}

    with inventory_path.open("w", encoding="utf-8") as inventory_handle, bounded_views_path.open(
        "w", encoding="utf-8"
    ) as views_handle:
        file_iter = _progress_iter(
            _iter_dataset_files(dataset_root_path),
            enabled=bool(show_progress),
            desc="Phase 1 index",
        )
        for path in file_iter:
            scanned_file_count += 1
            try:
                inventory_record = _build_inventory_record(path, dataset_root=dataset_root_path)
            except Exception as exc:
                inventory_error_count += 1
                inventory_record = {
                    "schema_version": "dataset_index_raw_file_record_v1",
                    "relative_path": path.relative_to(dataset_root_path).as_posix(),
                    "basename": path.name,
                    "parent_directory": path.parent.relative_to(dataset_root_path).as_posix()
                    if path.parent != dataset_root_path
                    else "",
                    "path_parts": list(path.relative_to(dataset_root_path).parts),
                    "path_depth": len(path.relative_to(dataset_root_path).parts),
                    "suffix": path.suffix.lower(),
                    "suffixes": _normalized_suffixes(path),
                    "combined_suffix": _combined_suffix(path),
                    "mime_type": "",
                    "mime_encoding": "",
                    "media_category": "inventory_error",
                    "size_bytes": 0,
                    "bounded_view_candidate": False,
                    "inventory_error": str(exc),
                }
            media_category = str(inventory_record.get("media_category") or "unknown")
            if include_media_category_set and media_category not in include_media_category_set:
                excluded_media_category_counts[media_category] += 1
                continue

            inventory_handle.write(canonical_json(inventory_record) + "\n")
            inventory_records.append(inventory_record)

            inventory_count += 1
            total_size_bytes += int(inventory_record.get("size_bytes") or 0)
            media_category_counts[media_category] += 1
            combined_suffix_counts[str(inventory_record.get("combined_suffix") or "")] += 1

            if not bool(inventory_record.get("bounded_view_candidate")):
                continue

            try:
                bounded_view_record = _build_bounded_view(
                    path,
                    dataset_root=dataset_root_path,
                    inventory_record=inventory_record,
                    max_text_chars=max_text_chars,
                    max_text_lines=max_text_lines,
                    max_tabular_rows=max_tabular_rows,
                    max_tabular_columns=max_tabular_columns,
                    max_cell_chars=max_cell_chars,
                    max_sheets=max_sheets,
                    max_archive_members=max_archive_members,
                )
            except Exception as exc:
                bounded_view_record = _build_bounded_view_error_record(
                    path=path,
                    dataset_root=dataset_root_path,
                    inventory_record=inventory_record,
                    error=exc,
                )
            views_handle.write(canonical_json(bounded_view_record) + "\n")
            bounded_view_records.append(bounded_view_record)
            bounded_view_records_by_relative_path[str(bounded_view_record.get("relative_path") or "")] = bounded_view_record

            bounded_view_count += 1
            bounded_view_status_counts[str(bounded_view_record.get("extractor_status") or "unknown")] += 1

        for directory_record in _build_wsi_directory_inventory_records(inventory_records):
            media_category = str(directory_record.get("media_category") or "unknown")
            if include_media_category_set and media_category not in include_media_category_set:
                excluded_media_category_counts[media_category] += 1
                continue
            inventory_handle.write(canonical_json(directory_record) + "\n")
            inventory_records.append(directory_record)
            inventory_count += 1
            total_size_bytes += int(directory_record.get("size_bytes") or 0)
            media_category_counts[media_category] += 1
            combined_suffix_counts[str(directory_record.get("combined_suffix") or "")] += 1

    family_rows: List[Dict[str, Any]] = []
    with artifact_manifests_path.open("w", encoding="utf-8") as manifests_handle, manifest_failures_path.open(
        "w", encoding="utf-8"
    ) as failures_handle:
        manifest_build_rows: List[Dict[str, Any]] = []
        for inventory_record in inventory_records:
            relative_path = str(inventory_record.get("relative_path") or "")
            bounded_view_record = bounded_view_records_by_relative_path.get(relative_path)
            try:
                manifest_record = _build_artifact_manifest_record(
                    dataset_root=dataset_root_path,
                    inventory_record=inventory_record,
                    bounded_view_record=bounded_view_record,
                )
            except Exception as exc:
                manifest_failure_count += 1
                failure_record = {
                    "schema_version": "manifest_extraction_failure_v1",
                    "relative_path": relative_path,
                    "stage": "artifact_manifest_derivation",
                    "error_type": exc.__class__.__name__,
                    "error": str(exc),
                }
                failures_handle.write(canonical_json(failure_record) + "\n")
                manifest_record = _build_error_manifest_record(
                    dataset_root=dataset_root_path,
                    inventory_record=inventory_record,
                    error=exc,
                )
            manifest_records.append(manifest_record)
            manifest_build_rows.append(
                {
                    "inventory_record": inventory_record,
                    "bounded_view_record": bounded_view_record,
                    "relative_path": relative_path,
                }
            )

        manifest_records = _enrich_wsi_manifest_metadata_context(
            manifest_records,
            linkage_overrides=linkage_overrides,
        )
        wsi_patient_linkage_rows = _derive_wsi_patient_linkage_rows(
            dataset_root=dataset_root_path,
            manifest_records=manifest_records,
            linkage_overrides=linkage_overrides,
        )
        wsi_patient_linkage_rows = _dedupe_wsi_patient_linkage_rows(
            [
                *wsi_patient_linkage_rows,
                *_derive_tcga_wsi_filename_linkage_rows(manifest_records=manifest_records),
            ]
        )
        manifest_records = _enrich_wsi_records_with_patient_linkage_summary(
            manifest_records,
            linkage_rows=wsi_patient_linkage_rows,
            linkage_artifact_relative_path=wsi_patient_linkage_path.name,
        )
        for manifest_record, build_row in zip(manifest_records, manifest_build_rows):
            inventory_record = dict(build_row["inventory_record"])
            bounded_view_record = build_row.get("bounded_view_record")
            relative_path = str(build_row.get("relative_path") or "")
            manifests_handle.write(canonical_json(manifest_record) + "\n")
            manifest_count += 1
            manifest_extraction_status_counts[str(manifest_record.get("extraction_status") or "unknown")] += 1
            family_rows.append(
                {
                    "family_key": _artifact_family_key(
                        inventory_record=inventory_record,
                        bounded_view_record=bounded_view_record,
                        manifest_record=manifest_record,
                    ),
                    "artifact_kind": str(manifest_record.get("artifact_kind") or ""),
                    "media_category": str(inventory_record.get("media_category") or ""),
                    "relative_path": relative_path,
                }
            )

    artifact_family_summary = _build_artifact_family_summary(
        dataset_root=dataset_root_path,
        family_rows=family_rows,
    )
    write_json(artifact_family_summary_path, artifact_family_summary)
    with wsi_patient_linkage_path.open("w", encoding="utf-8") as linkage_handle:
        for row in wsi_patient_linkage_rows:
            linkage_handle.write(canonical_json(row) + "\n")
    wsi_patient_linkage_summary = _summarize_wsi_patient_linkage_rows(
        rows=wsi_patient_linkage_rows,
        linkage_overrides=linkage_overrides,
    )
    write_json(wsi_patient_linkage_summary_path, wsi_patient_linkage_summary)
    dataset_profile = _build_dataset_profile(
        inventory_records=inventory_records,
        bounded_view_records=bounded_view_records,
        manifest_records=manifest_records,
        artifact_family_summary=artifact_family_summary,
    )
    qa = _build_dataset_index_qa(
        inventory_records=inventory_records,
        bounded_view_records=bounded_view_records,
        manifest_records=manifest_records,
        bounded_view_records_by_relative_path=bounded_view_records_by_relative_path,
        manifest_failure_count=manifest_failure_count,
        artifact_family_summary=artifact_family_summary,
        manifest_failures_path=manifest_failures_path,
    )

    config = {
        "max_text_chars": int(max_text_chars),
        "max_text_lines": int(max_text_lines),
        "max_tabular_rows": int(max_tabular_rows),
        "max_tabular_columns": int(max_tabular_columns),
        "max_cell_chars": int(max_cell_chars),
        "max_sheets": int(max_sheets),
        "max_archive_members": int(max_archive_members),
        "linkage_overrides_path": str(linkage_overrides_config_path) if linkage_overrides_config_path else None,
        "linkage_override_count": int(len(linkage_overrides)),
        "tcga_wsi_filename_linkage_rule": _TCGA_FILENAME_LINKAGE_RULE_ID,
    }
    input_rows = [
        {
            "kind": "dataset_root_directory",
            "path": str(dataset_root_path),
        }
    ]
    if linkage_overrides_config_path:
        input_rows.append(
            {
                "kind": "wsi_patient_linkage_overrides_json",
                "path": str(linkage_overrides_config_path),
            }
        )
    summary = {
        "schema_version": "dataset_index_build_summary_v3",
        "dataset_root": str(dataset_root_path),
        "output_dir": str(output_dir_path),
        "io": {
            "inputs": input_rows,
            "outputs": [
                {
                    "kind": "raw_file_inventory_jsonl",
                    "path": str(inventory_path),
                },
                {
                    "kind": "bounded_file_views_jsonl",
                    "path": str(bounded_views_path),
                },
                {
                    "kind": "artifact_manifests_jsonl",
                    "path": str(artifact_manifests_path),
                },
                {
                    "kind": "artifact_family_summary_json",
                    "path": str(artifact_family_summary_path),
                },
                {
                    "kind": "manifest_extraction_failures_jsonl",
                    "path": str(manifest_failures_path),
                },
                {
                    "kind": "wsi_patient_linkage_jsonl",
                    "path": str(wsi_patient_linkage_path),
                },
                {
                    "kind": "wsi_patient_linkage_summary_json",
                    "path": str(wsi_patient_linkage_summary_path),
                },
                {
                    "kind": "dataset_index_build_summary_json",
                    "path": str(summary_path),
                },
            ],
        },
        "config": config,
        "runtime_options": {
            "show_progress": bool(show_progress),
            "include_media_categories": included_media_categories,
        },
        "dataset_profile": dataset_profile,
        "counts": {
            "scanned_file_count": int(scanned_file_count),
            "file_count": int(inventory_count),
            "bounded_view_count": int(bounded_view_count),
            "artifact_manifest_count": int(manifest_count),
            "manifest_failure_count": int(manifest_failure_count),
            "inventory_error_count": int(inventory_error_count),
            "total_size_bytes": int(total_size_bytes),
            "media_category_counts": dict(sorted(media_category_counts.items())),
            "excluded_media_category_counts": dict(sorted(excluded_media_category_counts.items())),
            "combined_suffix_counts": dict(sorted(combined_suffix_counts.items())),
            "bounded_view_status_counts": dict(sorted(bounded_view_status_counts.items())),
            "manifest_extraction_status_counts": dict(sorted(manifest_extraction_status_counts.items())),
            "artifact_family_count": int(artifact_family_summary.get("family_count") or 0),
            "wsi_patient_linkage_row_count": int(len(wsi_patient_linkage_rows)),
            "wsi_patient_linkage_mapped_wsi_count": int(
                wsi_patient_linkage_summary.get("mapped_wsi_count") or 0
            ),
            "wsi_patient_linkage_mapped_patient_count": int(
                wsi_patient_linkage_summary.get("mapped_patient_count") or 0
            ),
        },
        "qa": qa,
        "artifacts": {
            "raw_file_inventory_path": str(inventory_path),
            "bounded_file_views_path": str(bounded_views_path),
            "artifact_manifests_path": str(artifact_manifests_path),
            "artifact_family_summary_path": str(artifact_family_summary_path),
            "manifest_extraction_failures_path": str(manifest_failures_path),
            "wsi_patient_linkage_path": str(wsi_patient_linkage_path),
            "wsi_patient_linkage_summary_path": str(wsi_patient_linkage_summary_path),
            "summary_path": str(summary_path),
        },
        "provenance": {
            "builder_name": "phase1_dataset_index_builder",
            "builder_module": "data_discovery.dataset_index",
            "builder_version": "phase1_v3",
            "extractors": {
                "inventory": "raw_file_inventory_v1",
                "tabular_text_sniffer": "text_table_sniffer_v1",
                "text": "text_preview_v1",
                "delimited_text": "delimited_preview_v1",
                "spreadsheet_primary": "spreadsheet_preview_openpyxl_v1",
                "spreadsheet_fallback": "spreadsheet_preview_zipxml_v1",
                "archive": "archive_preview_v1",
                "artifact_manifest": "artifact_manifest_v1",
                "artifact_family_summary": "artifact_family_summary_v1",
                "dataset_profile": "dataset_profile_v1",
                "qa": "dataset_index_qa_v1",
                "wsi_patient_linkage": _WSI_PATIENT_LINKAGE_SCHEMA_VERSION,
                "wsi_patient_linkage_summary": _WSI_PATIENT_LINKAGE_SUMMARY_SCHEMA_VERSION,
            },
            "linkage_overrides": {
                "schema_version": _WSI_LINKAGE_OVERRIDE_SCHEMA_VERSION,
                "config_path": str(linkage_overrides_config_path) if linkage_overrides_config_path else None,
                "override_ids": [str(item.get("override_id") or "") for item in linkage_overrides],
            },
        },
    }
    summary["artifact_digests"] = {
        "raw_file_inventory_sha256": sha256_file(inventory_path),
        "bounded_file_views_sha256": sha256_file(bounded_views_path),
        "artifact_manifests_sha256": sha256_file(artifact_manifests_path),
        "artifact_family_summary_sha256": sha256_file(artifact_family_summary_path),
        "manifest_extraction_failures_sha256": sha256_file(manifest_failures_path),
        "wsi_patient_linkage_sha256": sha256_file(wsi_patient_linkage_path),
        "wsi_patient_linkage_summary_sha256": sha256_file(wsi_patient_linkage_summary_path),
    }
    summary["input_digests"] = {
        "linkage_overrides_sha256": sha256_file(linkage_overrides_config_path)
        if linkage_overrides_config_path
        else None,
    }
    write_json(summary_path, summary)
    if str(qa.get("status") or "") == "error":
        raise RuntimeError(f"Dataset index QA failed. See {summary_path}")
    return summary


__all__ = [
    "build_phase1_dataset_index",
    "_DEFAULT_LLM_FRIENDLY_MEDIA_CATEGORIES",
]
