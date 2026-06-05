import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI


FALLBACK_PROMPT_TEMPLATE = """You are an expert at multi-hop reasoning.

Given a complex question, identify the minimal pieces of information required to answer it.
Then decompose the question into a small set of simple sub-questions that retrieve these pieces of information.

Constraints:
- Each sub-question retrieves one fact.
- Sub-questions should form a logical reasoning chain.
- Later questions may depend on earlier answers.
- Generate at most 6 sub-questions.
- The final sub-question MUST directly produce the answer to the original question.

Think step by step before generating the result.

Output format:

Reasoning Plan:
1.
2.
...

Sub-questions:
1.
2.
...


Example 1:

Question:
What is the capital of the country where the inventor of the telephone was born?

Reasoning Plan:
1. Identify the inventor of the telephone.
2. Find the country where the inventor was born.
3. Determine the capital of that country.

Sub-questions:
1. Who invented the telephone?
2. In which country was {{Answer 1}} born?
3. What is the capital of {{Answer 2}}?

Example 2:

Question:
Which city is the birthplace of the author of The Hobbit?

Reasoning Plan:
1. Identify the author of The Hobbit.
2. Find the birthplace of the author.

Sub-questions:
1. Who wrote The Hobbit?
2. Where was {{Answer 1}} born?


Example 3:

Question:
Which country is the director of Titanic from?

Reasoning Plan:
1. Identify the director of Titanic.
2. Determine the nationality of the director.

Sub-questions:
1. Who directed the movie Titanic?
2. What is the nationality of {{Answer 1}}?


Now solve the following question:

Question:
{question}"""


def get_default_prompt_template() -> str:
    try:
        from prompt_list import query_reasoning_multi_hop_qa

        if isinstance(query_reasoning_multi_hop_qa, str) and query_reasoning_multi_hop_qa.strip():
            return query_reasoning_multi_hop_qa.strip()
    except Exception:
        pass
    return FALLBACK_PROMPT_TEMPLATE


DEFAULT_PROMPT_TEMPLATE = get_default_prompt_template()


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def load_prompt(prompt_file: Optional[str], prompt_text: Optional[str]) -> str:
    if prompt_text:
        return prompt_text
    if prompt_file:
        with open(prompt_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    return DEFAULT_PROMPT_TEMPLATE


def build_user_prompt(prompt_template: str, question: str) -> str:
    if "{question}" in prompt_template:
        # Only replace the question placeholder and keep demo placeholders like
        # {Answer 1}/{Answer 2} as literal text.
        return prompt_template.replace("{question}", question)
    return f"{prompt_template.rstrip()}\n\nQuestion:\n{question}"


def parse_sub_questions(raw_text: str, max_subquestions: int) -> List[str]:
    text = (raw_text or "").strip()
    if not text:
        return []

    # Prefer extracting from the explicit "Sub-questions:" section.
    section_match = re.search(r"Sub-questions\s*:\s*([\s\S]*)", text, flags=re.IGNORECASE)
    if section_match:
        block = section_match.group(1).strip()
        section_items = []
        for line in block.splitlines():
            cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
            if cleaned:
                section_items.append(cleaned)
        parsed_section = normalize_sub_questions(section_items, max_subquestions)
        if parsed_section:
            return parsed_section

    # Try JSON object first.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("sub_questions"), list):
            return normalize_sub_questions(parsed["sub_questions"], max_subquestions)
        if isinstance(parsed, list):
            return normalize_sub_questions(parsed, max_subquestions)
    except json.JSONDecodeError:
        pass

    # Try extracting a JSON object from noisy output.
    obj_match = re.search(r"\{[\s\S]*\}", text)
    if obj_match:
        try:
            obj = json.loads(obj_match.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("sub_questions"), list):
                return normalize_sub_questions(obj["sub_questions"], max_subquestions)
        except json.JSONDecodeError:
            pass

    # Fall back to line parsing (e.g., bullets/numbered list).
    lines = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        if cleaned:
            lines.append(cleaned)

    return normalize_sub_questions(lines, max_subquestions)


def normalize_sub_questions(items: List[Any], max_subquestions: int) -> List[str]:
    deduped: List[str] = []
    seen = set()
    for item in items:
        s = str(item).strip()
        if not s:
            continue
        if s not in seen:
            seen.add(s)
            deduped.append(s)
        if len(deduped) >= max_subquestions:
            break
    return deduped


def get_model_output_path(output_path: str, model_output_file: str) -> str:
    custom_path = model_output_file.strip()
    if custom_path:
        return custom_path

    base, ext = os.path.splitext(output_path)
    if ext:
        return f"{base}.model_outputs{ext}"
    return f"{output_path}.model_outputs.json"


def generate_sub_questions(
    client: OpenAI,
    question: str,
    prompt_template: str,
    model: str,
    max_subquestions: int,
    temperature: float,
    max_retries: int,
    retry_wait: float,
) -> tuple[List[str], str]:
    last_error: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        try:
            user_prompt = build_user_prompt(prompt_template, question)
            # print(user_prompt)  # Debug: print the final prompt sent to the model.
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
            )

            content = (resp.choices[0].message.content or "").strip()
            sub_questions = parse_sub_questions(content, max_subquestions)
            if sub_questions:
                return sub_questions, content

            raise ValueError("Model response does not contain valid sub_questions.")
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            time.sleep(retry_wait * (2 ** attempt))

    raise RuntimeError(f"Failed to generate sub-questions: {last_error}")


def save_json(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate sub-questions for each question in a JSON file via OpenAI API."
    )
    parser.add_argument("--input_json", type=str, required=True, help="Input JSON file path.")
    parser.add_argument(
        "--output_json",
        type=str,
        default="",
        help="Output JSON file path. If omitted, overwrite input file.",
    )
    parser.add_argument("--question_key", type=str, default="question", help="Question field name.")
    parser.add_argument(
        "--subq_key",
        type=str,
        default="sub_questions",
        help="Output field name for generated sub-questions.",
    )
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name.")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature.")
    parser.add_argument(
        "--max_subquestions",
        type=int,
        default=4,
        help="Maximum number of sub-questions per item.",
    )
    parser.add_argument("--start", type=int, default=0, help="Start index (inclusive).")
    parser.add_argument("--end", type=int, default=-1, help="End index (exclusive), -1 for all.")
    parser.add_argument("--save_every", type=int, default=20, help="Save every N successful updates.")
    parser.add_argument(
        "--skip_existing",
        type=str2bool,
        default=True,
        help="Skip rows that already have non-empty sub-questions.",
    )
    parser.add_argument("--max_retries", type=int, default=3, help="Retries per question.")
    parser.add_argument("--retry_wait", type=float, default=1.0, help="Base retry wait seconds.")
    parser.add_argument("--api_key", type=str, default="", help="OpenAI API key.")
    parser.add_argument("--base_url", type=str, default="", help="Optional OpenAI-compatible base URL.")
    parser.add_argument("--proxy_url", type=str, default="", help="Proxy URL for both HTTP/HTTPS, e.g. http://127.0.0.1:7890")
    parser.add_argument("--http_proxy", type=str, default="", help="HTTP proxy URL. Overrides --proxy_url for HTTP.")
    parser.add_argument("--https_proxy", type=str, default="", help="HTTPS proxy URL. Overrides --proxy_url for HTTPS.")
    parser.add_argument("--no_proxy", type=str, default="", help="Comma-separated hosts to bypass proxy.")
    parser.add_argument("--prompt_file", type=str, default="", help="Path to custom system prompt file.")
    parser.add_argument("--prompt_text", type=str, default="", help="Custom system prompt text.")
    parser.add_argument(
        "--model_output_file",
        type=str,
        default="",
        help="Path to save model raw outputs as JSON. Defaults to output_json with '.model_outputs' suffix.",
    )
    args = parser.parse_args()

    input_path = args.input_json
    output_path = args.output_json.strip() or input_path
    model_output_path = get_model_output_path(output_path, args.model_output_file)

    api_key = args.api_key.strip() or os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OpenAI API key is required. Use --api_key or set OPENAI_API_KEY.")

    if args.max_subquestions <= 0:
        raise ValueError("--max_subquestions must be > 0")
    if args.save_every <= 0:
        raise ValueError("--save_every must be > 0")

    # Configure proxy directly on OpenAI client with httpx.
    proxy_url = args.proxy_url.strip() or args.https_proxy.strip() or args.http_proxy.strip()

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of objects.")

    prompt_template = load_prompt(args.prompt_file or None, args.prompt_text or None)
    client_kwargs: Dict[str, str] = {"api_key": api_key}
    if args.base_url.strip():
        client_kwargs["base_url"] = args.base_url.strip()
    if proxy_url:
        client_kwargs["http_client"] = httpx.Client(proxy=proxy_url)
    client = OpenAI(**client_kwargs)

    total = len(data)
    start = max(0, args.start)
    end = total if args.end < 0 else min(total, args.end)

    updated = 0
    skipped = 0
    failed = 0
    model_outputs: List[Dict[str, Any]] = []

    for idx in range(start, end):
        row = data[idx]
        if not isinstance(row, dict):
            failed += 1
            print(f"[{idx}] skip: row is not an object")
            continue

        question = str(row.get(args.question_key, "")).strip()
        if not question:
            failed += 1
            print(f"[{idx}] skip: empty question")
            continue

        existing = row.get(args.subq_key)
        if args.skip_existing and isinstance(existing, list) and len(existing) > 0:
            skipped += 1
            continue

        try:
            sub_questions, raw_output = generate_sub_questions(
                client=client,
                question=question,
                prompt_template=prompt_template,
                model=args.model,
                max_subquestions=args.max_subquestions,
                temperature=args.temperature,
                max_retries=args.max_retries,
                retry_wait=args.retry_wait,
            )
            row[args.subq_key] = sub_questions
            model_outputs.append(
                {
                    "index": idx,
                    "question": question,
                    "sub_questions": sub_questions,
                    "raw_output": raw_output,
                }
            )
            updated += 1
            print(f"[{idx}] ok -> {len(sub_questions)} sub-questions")

            if updated % args.save_every == 0:
                save_json(output_path, data)
                save_json(model_output_path, model_outputs)
                print(f"Saved progress: {output_path} (updated={updated}, skipped={skipped}, failed={failed})")
        except Exception as exc:
            failed += 1
            print(f"[{idx}] failed: {exc}")

    save_json(output_path, data)
    save_json(model_output_path, model_outputs)
    print(
        f"Done. total={total}, range=[{start}, {end}), "
        f"updated={updated}, skipped={skipped}, failed={failed}, output={output_path}, model_output={model_output_path}"
    )


if __name__ == "__main__":
    main()
