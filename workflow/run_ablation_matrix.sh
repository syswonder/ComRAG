#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_CONFIG="${CONFIG_FILE:-$SCRIPT_DIR/workflow.env}"
SINGLE_SCRIPT="$SCRIPT_DIR/run_workflow.sh"

USER_DATASET_NAME="${DATASET_NAME:-}"
USER_SOURCE_JSON="${SOURCE_JSON:-}"
USER_MATRIX_TAG="${MATRIX_TAG:-}"
USER_DRY_RUN="${DRY_RUN:-}"
USER_COMRAG_START="${COMRAG_START:-}"
USER_COMRAG_END="${COMRAG_END:-}"
USER_USE_EXISTING_SAMPLE="${USE_EXISTING_SAMPLE:-}"
USER_USE_EXISTING_SUBQ="${USE_EXISTING_SUBQ:-}"
USER_RESTART_EVERY="${RESTART_EVERY:-}"
USER_RESULT_FILENAME="${RESULT_FILENAME:-}"

if [[ -f "$BASE_CONFIG" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$BASE_CONFIG"
  set +a
fi

PROJECT_BASE_DIR="${PROJECT_BASE_DIR:-$(pwd)}"
ROOT="${ROOT:-$PROJECT_BASE_DIR/ComRAG}"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
WF_DIR="${WF_DIR:-$SCRIPT_DIR}"

DATASET_NAME="${USER_DATASET_NAME:-${DATASET_NAME:-2wikidev}}"
DRY_RUN="${USER_DRY_RUN:-${DRY_RUN:-0}}"
COMRAG_START="${USER_COMRAG_START:-${COMRAG_START:-0}}"
COMRAG_END="${USER_COMRAG_END:-${COMRAG_END:--1}}"
USE_EXISTING_SAMPLE="${USER_USE_EXISTING_SAMPLE:-${USE_EXISTING_SAMPLE:-1}}"
USE_EXISTING_SUBQ="${USER_USE_EXISTING_SUBQ:-${USE_EXISTING_SUBQ:-1}}"
RESTART_EVERY="${USER_RESTART_EVERY:-3}"
RESULT_FILENAME="${USER_RESULT_FILENAME:-${RESULT_FILENAME:-}}"
MATRIX_TAG="${USER_MATRIX_TAG:-ablate_qtopk_bm25_$(date -u +%Y%m%dT%H%M%SZ)}"

QUESTION_TOPKS="${QUESTION_TOPKS:-6}"
BM25_DIRECT_TOPKS="${BM25_DIRECT_TOPKS:-3}"

if [[ -n "$USER_SOURCE_JSON" ]]; then
  SOURCE_JSON="$USER_SOURCE_JSON"
elif [[ -z "${SOURCE_JSON:-}" ]]; then
  case "$DATASET_NAME" in
    hotpottrain) SOURCE_JSON="$DATA_DIR/hotpot_train_v1.1.json" ;;
    musiquedev) SOURCE_JSON="$DATA_DIR/musique_ans_v1.0_dev.json" ;;
    2wikidev) SOURCE_JSON="$DATA_DIR/2wikidev.json" ;;
    *)
      echo "Unsupported DATASET_NAME=$DATASET_NAME. Set SOURCE_JSON explicitly." >&2
      exit 1
      ;;
  esac
fi

MATRIX_DIR="$WF_DIR/ablation_runs/$DATASET_NAME/$MATRIX_TAG"
mkdir -p "$MATRIX_DIR/configs"
SUMMARY_CSV="$MATRIX_DIR/summary.csv"
MATRIX_LOG="$MATRIX_DIR/matrix.log"

echo "run_index,question_topk,bm25_direct_topk,run_tag,status,machine_exact_match,real_accuracy,run_dir" > "$SUMMARY_CSV"

log() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MATRIX_LOG"
}

extract_field() {
  local file="$1"
  local pattern="$2"
  local default="$3"
  if [[ ! -f "$file" ]]; then
    echo "$default"
    return
  fi
  local value
  value="$(grep -E "$pattern" "$file" | tail -n 1 | sed -E 's/.*=//')"
  [[ -n "$value" ]] && echo "$value" || echo "$default"
}

log "ablation start dataset=$DATASET_NAME matrix_tag=$MATRIX_TAG question_topks=[$QUESTION_TOPKS] bm25_direct_topks=[$BM25_DIRECT_TOPKS] dry_run=$DRY_RUN"
log "source_json=$SOURCE_JSON comrag_range=[${COMRAG_START},${COMRAG_END}) use_existing_sample=$USE_EXISTING_SAMPLE use_existing_subq=$USE_EXISTING_SUBQ"

run_index=0
for question_topk in $QUESTION_TOPKS; do
  for bm25_direct_topk in $BM25_DIRECT_TOPKS; do
    run_index=$((run_index + 1))
    RUN_TAG="${MATRIX_TAG}_q${question_topk}_b${bm25_direct_topk}"
    RUN_DIR="$WF_DIR/runs/$DATASET_NAME/$RUN_TAG"
    RUN_CONFIG="$MATRIX_DIR/configs/${RUN_TAG}.env"

    cp "$BASE_CONFIG" "$RUN_CONFIG"
    {
      echo ""
      echo "# Matrix ablation overrides"
      echo "DATASET_NAME=$DATASET_NAME"
      echo "SOURCE_JSON=$SOURCE_JSON"
      echo "RUN_TAG=$RUN_TAG"
      echo "DRY_RUN=$DRY_RUN"
      echo "COMRAG_START=$COMRAG_START"
      echo "COMRAG_END=$COMRAG_END"
      echo "USE_EXISTING_SAMPLE=$USE_EXISTING_SAMPLE"
      echo "USE_EXISTING_SUBQ=$USE_EXISTING_SUBQ"
      echo "RESTART_EVERY=$RESTART_EVERY"
      echo "RESULT_FILENAME=$RESULT_FILENAME"
      echo "COMRAG_ADVANCED_ENTITY_QUESTION_TOPK=$question_topk"
      echo "COMRAG_ADVANCED_ENTITY_BM25_DIRECT_TOPK=$bm25_direct_topk"
    } >> "$RUN_CONFIG"

    log "run $run_index start qtopk=$question_topk bm25_direct_topk=$bm25_direct_topk run_tag=$RUN_TAG"
    set +e
    CONFIG_FILE="$RUN_CONFIG" bash "$SINGLE_SCRIPT" >> "$MATRIX_LOG" 2>&1
    code=$?
    set -e

    status="ok"
    if [[ "$code" -ne 0 ]]; then
      status="failed($code)"
    fi

    machine="NA"
    real="NA"
    if [[ "$DRY_RUN" != "1" ]]; then
      summary_txt="$RUN_DIR/summary.txt"
      machine="$(extract_field "$summary_txt" 'machine_exact_match=' 'NA')"
      real="$(extract_field "$summary_txt" 'real_accuracy=' 'NA')"
    fi

    echo "$run_index,$question_topk,$bm25_direct_topk,$RUN_TAG,$status,$machine,$real,$RUN_DIR" >> "$SUMMARY_CSV"
    log "run $run_index end status=$status machine=$machine real=$real"

    if [[ "$status" != "ok" && "${CONTINUE_ON_FAIL:-0}" != "1" ]]; then
      log "ablation stopped after failed run. Set CONTINUE_ON_FAIL=1 to continue on errors."
      exit "$code"
    fi
  done
done

log "ablation completed summary_csv=$SUMMARY_CSV"
