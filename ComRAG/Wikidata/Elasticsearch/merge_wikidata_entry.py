#!/usr/bin/env python3
"""Merge all JSONL files from labels and descriptions directories.

Each input line should be a JSON object:
- labels lines contain: qid, label
- descriptions lines contain: qid, description
- aliases lines contain: qid, alias (string) or aliases (list[string])

Example:
    python merge_wikidata_entry.py \
            --labels-dir /path/to/labels \
            --descriptions-dir /path/to/descriptions \
            --aliases-dir /path/to/aliases \
            --output-jsonl /path/to/merged.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict


PROGRESS_EVERY_LINES = 500000
PROGRESS_EVERY_WRITES = 500000


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _load_json(raw: str) -> Dict[str, Any]:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("JSON input must be an object")
    return data


def _iter_jsonl_files(directory: str) -> list[str]:
    return sorted(glob.glob(os.path.join(directory, "*.jsonl")))


def _read_field_records(directory: str, field_name: str, merged: Dict[str, Dict[str, Any]]) -> tuple[int, int, int]:
    files = _iter_jsonl_files(directory)
    if not files:
        raise ValueError(f"No .jsonl files found in: {directory}")

    file_count = 0
    line_count = 0
    conflict_count = 0

    total_files = len(files)
    _log(f"[{field_name}] start reading {total_files} files from {directory}")

    for path in files:
        file_count += 1
        _log(f"[{field_name}] file {file_count}/{total_files}: {path}")

        with open(path, "r", encoding="utf-8") as f:
            for idx, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                line_count += 1

                if line_count % PROGRESS_EVERY_LINES == 0:
                    _log(
                        f"[{field_name}] processed {line_count} non-empty lines "
                        f"(current: {path}:{idx})"
                    )

                try:
                    obj = _load_json(line)
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(f"Invalid JSON at {path}:{idx}: {exc}") from exc

                qid = obj.get("qid")
                value = obj.get(field_name)

                if not isinstance(qid, str) or not qid:
                    raise ValueError(f"Missing/invalid qid at {path}:{idx}")
                if value is None:
                    raise ValueError(f"Missing '{field_name}' at {path}:{idx}")

                entry = merged.setdefault(qid, {"qid": qid})
                if field_name in entry and entry[field_name] != value:
                    conflict_count += 1
                entry[field_name] = value

    _log(
        f"[{field_name}] done: files={file_count}, non_empty_lines={line_count}, conflicts={conflict_count}"
    )

    return file_count, line_count, conflict_count


def _read_alias_records(directory: str, merged: Dict[str, Dict[str, Any]]) -> tuple[int, int, int]:
    files = _iter_jsonl_files(directory)
    if not files:
        raise ValueError(f"No .jsonl files found in: {directory}")

    file_count = 0
    line_count = 0
    conflict_count = 0

    total_files = len(files)
    _log(f"[aliases] start reading {total_files} files from {directory}")

    for path in files:
        file_count += 1
        _log(f"[aliases] file {file_count}/{total_files}: {path}")

        with open(path, "r", encoding="utf-8") as f:
            for idx, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                line_count += 1

                if line_count % PROGRESS_EVERY_LINES == 0:
                    _log(
                        f"[aliases] processed {line_count} non-empty lines "
                        f"(current: {path}:{idx})"
                    )

                try:
                    obj = _load_json(line)
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(f"Invalid JSON at {path}:{idx}: {exc}") from exc

                qid = obj.get("qid")
                alias_value = obj.get("alias")
                aliases_value = obj.get("aliases")

                if not isinstance(qid, str) or not qid:
                    raise ValueError(f"Missing/invalid qid at {path}:{idx}")

                aliases_to_add: list[str]
                if alias_value is not None:
                    if not isinstance(alias_value, str) or not alias_value:
                        raise ValueError(f"Invalid 'alias' at {path}:{idx}")
                    aliases_to_add = [alias_value]
                elif aliases_value is not None:
                    if not isinstance(aliases_value, list) or any(
                        (not isinstance(x, str)) or (not x) for x in aliases_value
                    ):
                        raise ValueError(f"Invalid 'aliases' at {path}:{idx}")
                    aliases_to_add = aliases_value
                else:
                    raise ValueError(f"Missing 'alias' or 'aliases' at {path}:{idx}")

                entry = merged.setdefault(qid, {"qid": qid})
                existing = entry.get("aliases")
                if existing is None:
                    entry["aliases"] = []
                    existing = entry["aliases"]
                elif not isinstance(existing, list):
                    raise ValueError(f"Corrupted aliases for qid={qid}")

                existing_set = set(existing)
                for alias in aliases_to_add:
                    if alias in existing_set:
                        conflict_count += 1
                        continue
                    existing.append(alias)
                    existing_set.add(alias)

    _log(
        f"[aliases] done: files={file_count}, non_empty_lines={line_count}, duplicate_aliases={conflict_count}"
    )

    return file_count, line_count, conflict_count


def merge_jsonl_directories(
    labels_dir: str,
    descriptions_dir: str,
    aliases_dir: str,
    output_jsonl: str,
) -> None:
    merged: Dict[str, Dict[str, Any]] = {}

    _log("[merge] reading labels")
    l_files, l_lines, l_conflicts = _read_field_records(labels_dir, "label", merged)
    _log("[merge] reading descriptions")
    d_files, d_lines, d_conflicts = _read_field_records(descriptions_dir, "description", merged)
    _log("[merge] reading aliases")
    a_files, a_lines, a_conflicts = _read_alias_records(aliases_dir, merged)

    both_count = sum(1 for v in merged.values() if "label" in v and "description" in v)
    label_only_count = sum(1 for v in merged.values() if "label" in v and "description" not in v)
    description_only_count = sum(1 for v in merged.values() if "description" in v and "label" not in v)

    written_count = 0
    os.makedirs(os.path.dirname(os.path.abspath(output_jsonl)), exist_ok=True)
    _log(f"[write] writing output to {output_jsonl}")
    with open(output_jsonl, "w", encoding="utf-8") as out:
        for record in merged.values():
            # Ignore qids that only have description and no label.
            if "label" not in record:
                continue

            # For label-only qids, emit empty description.
            if "description" not in record:
                record = {**record, "description": ""}

            # Ensure aliases is always present in output.
            if "aliases" not in record:
                record = {**record, "aliases": []}

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written_count += 1

            if written_count % PROGRESS_EVERY_WRITES == 0:
                _log(f"[write] wrote {written_count} rows")

    _log(f"[write] done: wrote {written_count} merged rows to {output_jsonl}")
    _log(
        (
            f"labels: files={l_files}, lines={l_lines}, conflicts={l_conflicts}; "
            f"descriptions: files={d_files}, lines={d_lines}, conflicts={d_conflicts}; "
            f"aliases: files={a_files}, lines={a_lines}, duplicate_aliases={a_conflicts}; "
            f"both={both_count}, label_only={label_only_count}, "
            f"description_only_ignored={description_only_count}"
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Wikidata label/description JSONL directories")
    parser.add_argument("--labels-dir", required=True, help="Directory that contains label .jsonl files")
    parser.add_argument("--descriptions-dir", required=True, help="Directory that contains description .jsonl files")
    parser.add_argument(
        "--aliases-dir",
        required=True,
        help="Directory that contains alias .jsonl files",
    )
    parser.add_argument("--output-jsonl", required=True, help="Path for merged .jsonl output")

    args = parser.parse_args()
    merge_jsonl_directories(args.labels_dir, args.descriptions_dir, args.aliases_dir, args.output_jsonl)


if __name__ == "__main__":
    main()
