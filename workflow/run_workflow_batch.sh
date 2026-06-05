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
SINGLE_SCRIPT="$WF_DIR/run_workflow.sh"

N_RUNS="${N_RUNS:-1}"
DATASET_NAME="${DATASET_NAME:-hotpottrain}"
SAMPLE_SIZE="${SAMPLE_SIZE:-${DEFAULT_SAMPLE_SIZE:-300}}"
SEED_BASE="${SEED_BASE:-}"
RESTART_EVERY="${RESTART_EVERY:-${DEFAULT_RESTART_EVERY:-2}}"
DRY_RUN="${DRY_RUN:-0}"
BATCH_TAG="${BATCH_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}"

if [[ -z "${SOURCE_JSON:-}" ]]; then
  case "$DATASET_NAME" in
    hotpottrain) SOURCE_JSON="$DATA_DIR/hotpot_train_v1.1.json" ;;
    musiquedev) SOURCE_JSON="$DATA_DIR/musique_ans_v1.0_dev.json" ;;
    2wikidev) SOURCE_JSON="$DATA_DIR/2wikidev.json" ;;
    *) SOURCE_JSON="$DATA_DIR/hotpot_train_v1.1.json" ;;
  esac
fi

if ! [[ "$N_RUNS" =~ ^[0-9]+$ ]] || [[ "$N_RUNS" -le 0 ]]; then
  echo "N_RUNS must be a positive integer" >&2
  exit 1
fi

BATCH_DIR="$WF_DIR/batch_runs/$DATASET_NAME/$BATCH_TAG"
mkdir -p "$BATCH_DIR"
SUMMARY_CSV="$BATCH_DIR/summary.csv"
BATCH_LOG="$BATCH_DIR/batch.log"

echo "run_index,run_tag,status,machine_exact_match,real_accuracy,run_dir" > "$SUMMARY_CSV"
log(){ echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$BATCH_LOG"; }
extract_field(){ local f="$1" p="$2" d="$3"; [[ -f "$f" ]] || { echo "$d"; return; }; local v; v="$(grep -E "$p" "$f" | tail -n 1 | sed -E 's/.*=//')"; [[ -n "$v" ]] && echo "$v" || echo "$d"; }

log "batch start N_RUNS=$N_RUNS dataset=$DATASET_NAME sample_size=$SAMPLE_SIZE dry_run=$DRY_RUN"
for ((i=1; i<=N_RUNS; i++)); do
  RUN_TAG="${BATCH_TAG}_r$(printf '%03d' "$i")"
  RUN_DIR="$WF_DIR/runs/$DATASET_NAME/$RUN_TAG"
  log "run $i/$N_RUNS start run_tag=$RUN_TAG"

  if [[ -n "$SEED_BASE" ]]; then CUR_SEED=$((SEED_BASE + i - 1)); SEED_OPT=("SEED=$CUR_SEED"); else SEED_OPT=(); fi

  set +e
  env DATASET_NAME="$DATASET_NAME" SOURCE_JSON="$SOURCE_JSON" SAMPLE_SIZE="$SAMPLE_SIZE" RESTART_EVERY="$RESTART_EVERY" DRY_RUN="$DRY_RUN" RUN_TAG="$RUN_TAG" "${SEED_OPT[@]}" bash "$SINGLE_SCRIPT" >> "$BATCH_LOG" 2>&1
  code=$?
  set -e

  status="ok"; [[ "$code" -ne 0 ]] && status="failed($code)"
  MACHINE="NA"; REAL="NA"
  if [[ "$DRY_RUN" != "1" ]]; then
    SUMMARY_TXT="$RUN_DIR/summary.txt"
    MACHINE="$(extract_field "$SUMMARY_TXT" 'machine_exact_match=' 'NA')"
    REAL="$(extract_field "$SUMMARY_TXT" 'real_accuracy=' 'NA')"
  fi

  echo "$i,$RUN_TAG,$status,$MACHINE,$REAL,$RUN_DIR" >> "$SUMMARY_CSV"
  log "run $i/$N_RUNS end status=$status machine=$MACHINE real=$REAL"
done
log "batch completed summary_csv=$SUMMARY_CSV"
