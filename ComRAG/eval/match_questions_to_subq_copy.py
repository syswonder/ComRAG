import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def normalize_question(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def load_json_array(file_path: Path) -> List[Dict[str, Any]]:
    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{file_path} is not a JSON array.")
    return data


def build_question_map(
    items: List[Dict[str, Any]], question_key: str
) -> Dict[str, List[Dict[str, Any]]]:
    question_map: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        q = normalize_question(item.get(question_key))
        if not q:
            continue
        question_map.setdefault(q, []).append(item)
    return question_map


def match_blocks_by_question(
    source_items: List[Dict[str, Any]],
    target_items: List[Dict[str, Any]],
    source_question_key: str,
    target_question_key: str,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    target_map = build_question_map(target_items, target_question_key)
    matched: List[Dict[str, Any]] = []
    missing_questions: List[str] = []

    for source_item in source_items:
        source_question = normalize_question(source_item.get(source_question_key))
        if not source_question:
            continue

        candidates = target_map.get(source_question)
        if candidates:
            # Keep order and avoid reusing the same target block when duplicates exist.
            matched.append(candidates.pop(0))
        else:
            missing_questions.append(source_question)

    return matched, missing_questions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Match JSON blocks by question from source file against target file, "
            "then write matched target blocks to a new file."
        )
    )
    parser.add_argument(
        "--source",
        default="shot-qwen-32b-fp8-hotpot_dev-bge-bi-w3d3s10sw1_1_slf0.8_RC_correct.json",
        help="Source JSON array path (contains questions to look up).",
    )
    parser.add_argument(
        "--target",
        default="../data/hotpotadv_entities_subq copy.json",
        help="Target JSON array path (blocks to be matched and extracted).",
    )
    parser.add_argument(
        "--output",
        default="hotpotadv_entities_subq_copy_extracted_by_source_questions.json",
        help="Output JSON file path for matched blocks.",
    )
    parser.add_argument(
        "--source-question-key",
        default="question",
        help="Question key in source JSON blocks.",
    )
    parser.add_argument(
        "--target-question-key",
        default="question",
        help="Question key in target JSON blocks.",
    )
    parser.add_argument(
        "--missing-output",
        default="hotpotadv_entities_subq_copy_extracted_missing_questions.json",
        help="File path for unmatched questions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    source_path = Path(args.source)
    target_path = Path(args.target)
    output_path = Path(args.output)
    missing_output_path = Path(args.missing_output)

    source_items = load_json_array(source_path)
    target_items = load_json_array(target_path)

    matched_items, missing_questions = match_blocks_by_question(
        source_items=source_items,
        target_items=target_items,
        source_question_key=args.source_question_key,
        target_question_key=args.target_question_key,
    )

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(matched_items, f, ensure_ascii=False, indent=2)

    with missing_output_path.open("w", encoding="utf-8") as f:
        json.dump(missing_questions, f, ensure_ascii=False, indent=2)

    print(f"Source blocks: {len(source_items)}")
    print(f"Target blocks: {len(target_items)}")
    print(f"Matched blocks: {len(matched_items)}")
    print(f"Missing questions: {len(missing_questions)}")
    print(f"Matched output: {output_path}")
    print(f"Missing output: {missing_output_path}")


if __name__ == "__main__":
    main()