#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${CONFIG_FILE:-$SCRIPT_DIR/workflow.env}"
if [[ -f "$CONFIG_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$CONFIG_FILE"
  set +a
fi

ROOT="${ROOT:-$SCRIPT_DIR/../ComRAG-dev}"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
WF_DIR="${WF_DIR:-$SCRIPT_DIR}"
TOTAL_ROUNDS="${TOTAL_ROUNDS:-1}"

if ! [[ "$TOTAL_ROUNDS" =~ ^[0-9]+$ ]] || [[ "$TOTAL_ROUNDS" -le 0 ]]; then
  echo "TOTAL_ROUNDS must be a positive integer, got: $TOTAL_ROUNDS" >&2
  exit 1
fi

datasets=(2wikidev)

src_for_dataset() {
  case "$1" in
    hotpottrain) echo "$DATA_DIR/hotpot_train_v1.1.json" ;;
    musiquedev)  echo "$DATA_DIR/musique_ans_v1.0_dev.json" ;;
    2wikidev)    echo "$DATA_DIR/2wikidev.json" ;;
    *)
      echo "Unsupported dataset: $1" >&2
      exit 1
      ;;
  esac
}

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"
}

cd "$WF_DIR"
log "round-robin start total_rounds=$TOTAL_ROUNDS datasets=${datasets[*]}"

for r in $(seq 1 "$TOTAL_ROUNDS"); do
  log "round $r/$TOTAL_ROUNDS start"
  for ds in "${datasets[@]}"; do
    src="$(src_for_dataset "$ds")"
    log "dataset=$ds start source_json=$src"
    env N_RUNS=1 DATASET_NAME="$ds" SOURCE_JSON="$src" bash "$WF_DIR/run_workflow_batch.sh"
    log "dataset=$ds end"
  done
  log "round $r/$TOTAL_ROUNDS end"
done

log "round-robin completed"
