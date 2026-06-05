import argparse
import json
from datetime import datetime
from typing import Dict, Iterable

from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk


def _log(msg: str) -> None:
	print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _iter_actions(jsonl_path: str, index_name: str, progress_every: int = 50000) -> Iterable[Dict]:
	"""Yield bulk actions from a JSONL file."""
	_log(f"Start reading JSONL file: {jsonl_path}")
	doc_count = 0
	with open(jsonl_path, "r", encoding="utf-8") as f:
		for line_no, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue

			try:
				item = json.loads(line)
			except json.JSONDecodeError as exc:
				raise ValueError(f"JSON parse failed at line {line_no}: {exc}") from exc

			qid = item.get("qid")
			label = item.get("label", "")
			description = item.get("description", "")
			aliases = item.get("aliases", [])

			if not qid:
				raise ValueError(f"Missing qid field at line {line_no}")
			if not isinstance(aliases, list):
				raise ValueError(f"aliases must be a list at line {line_no}")

			doc_count += 1
			if progress_every > 0 and doc_count % progress_every == 0:
				_log(f"Parsed {doc_count} documents; current line {line_no}")

			yield {
				"_index": index_name,
				"_id": qid,
				"_source": {
					"qid": qid,
					"label": label,
					"description": description,
					"aliases": aliases,
				},
			}

	_log(f"Finished reading JSONL; total documents: {doc_count}")


def create_index_from_jsonl(
	es: Elasticsearch,
	index_name: str,
	jsonl_path: str,
	recreate: bool = False,
	progress_every: int = 50000,
) -> None:
	"""Create index and ingest documents from JSONL."""
	_log(f"Start creating/writing index: index={index_name}, recreate={recreate}")
	mappings = {
		"properties": {
			"qid": {"type": "keyword"},
			"label": {"type": "text", "fields": {"keyword": {"type": "keyword"}}},
			"description": {"type": "text"},
			"aliases": {"type": "text"},
		}
	}

	if es.indices.exists(index=index_name):
		_log(f"Index already exists: {index_name}")
		if recreate:
			es.indices.delete(index=index_name)
			_log(f"Index '{index_name}' deleted")
		else:
			_log(f"Index '{index_name}' already exists; skip creation")
	if not es.indices.exists(index=index_name):
		_log(f"Create index: {index_name}")
		es.indices.create(index=index_name, mappings=mappings)
		_log(f"Index '{index_name}' created")

	_log("Start bulk writing...")
	success, failed = bulk(
		es,
		_iter_actions(jsonl_path, index_name, progress_every=progress_every),
		raise_on_error=False,
	)
	_log(f"Write complete: success={success}, failed={len(failed)}")
	if failed:
		_log(f"First failure example: {failed[0]}")

	_log(f"Refresh index: {index_name}")
	es.indices.refresh(index=index_name)
	_log(f"Index '{index_name}' refreshed")


def main() -> None:
	parser = argparse.ArgumentParser(description="Create an Elasticsearch index from JSONL")
	parser.add_argument(
		"--jsonl",
		default="Wikidata/wikidata_test/merged_labels_descriptions.jsonl",
		help="JSONL file path",
	)
	parser.add_argument("--index", default="wikidata-entities", help="Index name")
	parser.add_argument("--host", default="http://localhost:9200", help="Elasticsearch address")
	parser.add_argument(
		"--progress-every",
		type=int,
		default=50000,
		help="Print progress after this many documents; <=0 disables progress output",
	)
	parser.add_argument(
		"--recreate",
		action="store_true",
		help="Delete and recreate the index if it already exists",
	)
	args = parser.parse_args()

	_log(f"Connect to Elasticsearch: {args.host}")
	es = Elasticsearch(args.host)
	try:
		es.info()
	except Exception as exc:
		raise RuntimeError(f"Failed to connect to Elasticsearch: {exc}") from exc
	_log("Connected to Elasticsearch")

	create_index_from_jsonl(
		es=es,
		index_name=args.index,
		jsonl_path=args.jsonl,
		recreate=args.recreate,
		progress_every=args.progress_every,
	)


if __name__ == "__main__":
	main()
