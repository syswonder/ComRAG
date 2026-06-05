#!/usr/bin/env python3
import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from openai import OpenAI


SYSTEM_PROMPT = (
    "You are a strict evaluator for QA correctness. "
    "Judge whether the predicted answer semantically matches any provided ground-truth answer aliases. "
    "For location questions, treat hierarchical geographic containment as acceptable when they clearly refer to the same place at different granularity."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use an LLM to semantically judge whether prediction.answer matches prediction.ground_truth."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input JSON file (a list of items).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Path to output JSON file. Default: <input_basename>_semantic_judged.json",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="LLM model name.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("OPENAI_API_KEY", ""),
        help="API key (or set OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI-compatible base URL.",
    )
    parser.add_argument(
        "--proxy",
        type=str,
        default=os.getenv("HTTPS_PROXY", os.getenv("HTTP_PROXY", "")),
        help="HTTP/HTTPS proxy URL, e.g. http://localhost:8080",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=220,
        help="Max completion tokens per judgment.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Retry count for each API request.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
        help="Sleep between items to reduce rate-limit risk.",
    )
    parser.add_argument(
        "--only-unmatched",
        action="store_true",
        help="Only judge entries with matched == false.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress logs.",
    )
    return parser.parse_args()


def default_output_path(input_path: str) -> str:
    root, ext = os.path.splitext(input_path)
    ext = ext if ext else ".json"
    return root + "_semantic_judged" + ext


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON object found in model output.")
    return json.loads(match.group(0))


def build_user_prompt(question: str, ground_truth: List[str], answer: str) -> str:
    payload = {
        "task": "semantic_answer_match",
        "question": question,
        "ground_truth_aliases": ground_truth,
        "predicted_answer": answer,
        "rules": [
            "Return is_correct=true only if predicted_answer clearly refers to the same entity/value as any ground_truth_alias.",
            "Accept aliases, paraphrases, spelling variants, and equivalent descriptions.",
            "For geographic/location questions (e.g., where/located/from), containment at different granularity is acceptable: city<->state/province<->country, district<->city, etc., when they are geographically consistent and clearly refer to the same target place.",
            "Example: if ground truth is a town/district and prediction is its enclosing prefecture/state/country, mark true when the containment relation is factual and unambiguous.",
            "If predicted location is a nearby but different place, or an unrelated broader region, return false.",
            "If prediction is a different entity, different time, different place, or too vague to confirm, return false.",
            "If prediction lists multiple candidates, return true only when at least one is clearly equivalent to ground truth.",
            "Be strict and avoid guessing.",
        ],
        "output_schema": {
            "is_correct": "boolean",
            "matched_ground_truth": "string or empty",
            "normalized_prediction": "string",
            "reason": "short string",
        },
    }
    return (
        "Evaluate the sample and respond with JSON only, no markdown.\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def judge_one(
    client: OpenAI,
    model: str,
    temperature: float,
    max_tokens: int,
    question: str,
    ground_truth: List[str],
    answer: str,
    retries: int,
    verbose: bool,
) -> Tuple[Dict[str, Any], str]:
    prompt = build_user_prompt(question=question, ground_truth=ground_truth, answer=answer)
    last_err = ""
    token_param_name = "max_tokens"

    for attempt in range(1, max(retries, 1) + 1):
        try:
            req_kwargs: Dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
            }
            req_kwargs[token_param_name] = max_tokens

            resp = client.chat.completions.create(
                **req_kwargs,
            )
            raw = resp.choices[0].message.content or ""
            parsed = extract_json_object(raw)
            result = {
                "is_correct": bool(parsed.get("is_correct", False)),
                "matched_ground_truth": str(parsed.get("matched_ground_truth", "")),
                "normalized_prediction": str(parsed.get("normalized_prediction", "")),
                "reason": str(parsed.get("reason", "")),
            }
            return result, raw
        except Exception as e:  # noqa: BLE001
            last_err = str(e)

            unsupported_max_tokens = (
                token_param_name == "max_tokens"
                and "Unsupported parameter: 'max_tokens'" in last_err
                and "max_completion_tokens" in last_err
            )
            if unsupported_max_tokens:
                token_param_name = "max_completion_tokens"
                if verbose:
                    print("  [compat] switch token param: max_tokens -> max_completion_tokens")
                continue

            if verbose:
                print(f"  [retry {attempt}/{max(retries, 1)}] request failed: {last_err}")
            time.sleep(1.5)

    return (
        {
            "is_correct": False,
            "matched_ground_truth": "",
            "normalized_prediction": "",
            "reason": "judge_failed",
        },
        last_err,
    )


def should_process(item: Dict[str, Any], only_unmatched: bool) -> bool:
    if not only_unmatched:
        return True
    return bool(item.get("matched") is False)


def mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return secret[:4] + "..." + secret[-4:]


def main() -> None:
    args = parse_args()

    if not args.api_key:
        raise ValueError("Missing API key. Use --api-key or set OPENAI_API_KEY.")

    input_path = args.input
    output_path = args.output or default_output_path(input_path)

    data = load_json(input_path)
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of objects.")

    openai_kwargs: Dict[str, Any] = {
        "api_key": args.api_key,
        "base_url": args.base_url,
    }
    if args.proxy:
        openai_kwargs["http_client"] = httpx.Client(proxy=args.proxy)

    client = OpenAI(**openai_kwargs)

    total = len(data)
    processed = 0
    correct_count = 0
    failed_count = 0
    skipped_count = 0
    start_ts = time.time()

    to_process = 0
    for item in data:
        if isinstance(item, dict) and should_process(item, args.only_unmatched):
            to_process += 1

    print("=== Semantic Judge Started ===")
    print(f"input={input_path}")
    print(f"output={output_path}")
    print(f"model={args.model}")
    print(f"base_url={args.base_url}")
    print(f"proxy={args.proxy or '[disabled]'}")
    print(f"api_key={mask_secret(args.api_key)}")
    print(f"only_unmatched={args.only_unmatched}")
    print(f"total_records={total}, will_process={to_process}")

    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            skipped_count += 1
            continue
        if not should_process(item, args.only_unmatched):
            skipped_count += 1
            continue

        question = str(item.get("question", ""))
        pred = item.get("prediction", {}) or {}
        ground_truth = pred.get("ground_truth", []) or []
        answer = str(pred.get("answer", ""))

        if not isinstance(ground_truth, list):
            ground_truth = [str(ground_truth)]
        else:
            ground_truth = [str(x) for x in ground_truth]

        if args.verbose:
            q_preview = question.replace("\n", " ")[:120]
            print(
                f"\n[record {idx}/{total}] output_data_index={item.get('output_data_index')} "
                f"gt_count={len(ground_truth)} q={q_preview}"
            )

        judge_result, raw_output = judge_one(
            client=client,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            question=question,
            ground_truth=ground_truth,
            answer=answer,
            retries=args.retries,
            verbose=args.verbose,
        )

        item["semantic_judge"] = {
            "model": args.model,
            "is_correct": judge_result["is_correct"],
            "matched_ground_truth": judge_result["matched_ground_truth"],
            "normalized_prediction": judge_result["normalized_prediction"],
            "reason": judge_result["reason"],
            "raw_output": raw_output,
        }

        # Persist after each record so progress is not lost on interruption.
        save_json(output_path, data)

        if judge_result["reason"] == "judge_failed":
            failed_count += 1
        if judge_result["is_correct"]:
            correct_count += 1

        processed += 1
        elapsed = time.time() - start_ts
        avg_cost = elapsed / processed if processed else 0.0
        remain = to_process - processed
        eta = remain * avg_cost
        print(
            f"[{idx}/{total}] output_data_index={item.get('output_data_index')} "
            f"semantic_correct={judge_result['is_correct']} "
            f"reason={judge_result['reason']} elapsed={elapsed:.1f}s eta={eta:.1f}s"
        )
        time.sleep(max(args.sleep_seconds, 0.0))

    elapsed_all = time.time() - start_ts
    print("=== Semantic Judge Finished ===")
    print(
        f"processed={processed}, skipped={skipped_count}, total={total}, "
        f"correct={correct_count}, failed={failed_count}, "
        f"accuracy_in_processed={(correct_count / processed if processed else 0.0):.4f}, "
        f"elapsed={elapsed_all:.1f}s"
    )
    print(f"output={output_path}")


if __name__ == "__main__":
    main()
