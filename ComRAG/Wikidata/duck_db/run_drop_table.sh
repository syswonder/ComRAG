#!/usr/bin/env bash

# ===== Parameters (adjust as needed) =====
DB_PATH="wikidata.duckdb"
TABLE_NAME="wikilinks"
IF_EXISTS="true"   # true/false
DRY_RUN="false"    # true/false


# ===== Execution =====
CMD=(python -u drop_table.py --db "$DB_PATH" --table "$TABLE_NAME")

if [[ "$IF_EXISTS" == "true" ]]; then
	CMD+=(--if-exists)
fi

if [[ "$DRY_RUN" == "true" ]]; then
	CMD+=(--dry-run)
fi

"${CMD[@]}"
