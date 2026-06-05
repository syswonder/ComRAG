#!/usr/bin/env bash
set -euo pipefail
export BASE_DIR="${BASE_DIR:-./Wikidata}"
python3 -u create.py \
	--jsonl "$BASE_DIR/merged_labels_descriptions_aliases.jsonl" \
	--index "wikidata-entities" \
	--host "http://localhost:9200" \
	--recreate
	2>&1 | tee ${BASE_DIR}/logs/create_elasticsearch.log
