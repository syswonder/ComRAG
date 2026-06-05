#!/usr/bin/env bash
set -euo pipefail

python3 delete.py \
	--index "wikidata-entities" \
	--host "http://localhost:9200"
