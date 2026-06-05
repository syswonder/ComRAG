#!/bin/bash
export BASE_DIR="${BASE_DIR:-./Wikidata/wikidata_test}"
python -u merge_wikidata_entry.py \
  --labels-dir $BASE_DIR/labels \
  --descriptions-dir $BASE_DIR/descriptions \
  --aliases-dir $BASE_DIR/aliases \
  --output-jsonl $BASE_DIR/merged_labels_descriptions.jsonl
