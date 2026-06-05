#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Randomly sample records from a JSON list.")
    parser.add_argument("--input", required=True, help="Input JSON path (must be a list).")
    parser.add_argument("--output", required=True, help="Output JSON path.")
    parser.add_argument("--k", type=int, default=300, help="Number of sampled items.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output if exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {output_path}. Use --overwrite to replace.")

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list.")
    if args.k <= 0:
        raise ValueError("k must be > 0.")
    if args.k > len(data):
        raise ValueError(f"k={args.k} is larger than dataset size={len(data)}")

    rng = random.Random(args.seed)
    sampled = rng.sample(data, args.k)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(sampled, f, ensure_ascii=False, indent=2)

    print(f"sampled={len(sampled)} from={len(data)}")
    print(f"input={input_path}")
    print(f"output={output_path}")
    print(f"seed={args.seed}")


if __name__ == "__main__":
    main()
