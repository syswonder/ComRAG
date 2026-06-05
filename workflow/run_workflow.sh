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
DATA_DIR="$ROOT/data"
COMRAG_DIR="$ROOT/ComRAG"
EVAL_DIR="$ROOT/eval"
SERVER_DIR="$ROOT/Wikidata/duck_db"
WF_DIR="${WF_DIR:-$SCRIPT_DIR}"
COUNTER_FILE="$WF_DIR/.run_counter"

DATASET_NAME="${DATASET_NAME:-hotpottrain}"
SOURCE_JSON="${SOURCE_JSON:-$DATA_DIR/hotpot_train_v1.1.json}"
SAMPLE_SIZE="${SAMPLE_SIZE:-${DEFAULT_SAMPLE_SIZE:-300}}"
SEED="${SEED:-}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}"
RESTART_EVERY="${RESTART_EVERY:-${DEFAULT_RESTART_EVERY:-2}}"
RESTART_WAIT_SECONDS="${RESTART_WAIT_SECONDS:-1200}"
RESTART_CHECK_INTERVAL="${RESTART_CHECK_INTERVAL:-60}"
RESTART_CHECK_HOST="${RESTART_CHECK_HOST:-127.0.0.1}"
RESTART_CHECK_PORT="${RESTART_CHECK_PORT:-50008}"
DRY_RUN="${DRY_RUN:-0}"
SERVER_URLS_FILE="${SERVER_URLS_FILE:-$COMRAG_DIR/server_urls.txt}"
USE_EXISTING_SAMPLE="${USE_EXISTING_SAMPLE:-0}"
USE_EXISTING_SUBQ="${USE_EXISTING_SUBQ:-0}"
COMRAG_START="${COMRAG_START:-0}"
COMRAG_END="${COMRAG_END:--1}"

allowed="${ALLOWED_DATASETS:-hotpottrain,musiquedev,2wikidev}"
if [[ ",$allowed," != *",$DATASET_NAME,"* ]]; then
  echo "Unsupported DATASET_NAME=$DATASET_NAME. Allowed: $allowed" >&2
  exit 1
fi

MODEL_TAG="${MODEL_TAG:-qwen}"
RESULT_FILENAME="${RESULT_FILENAME:-}"
LOG_PREFIX="${LOG_PREFIX:-output_5.7}"
SAMPLE_BASE="${DATASET_NAME}_sample300"

if [[ -z "$RESULT_FILENAME" ]]; then
  tp_tag=""
  rc_tag=""
  sc_tag=""
  if [[ "${COMRAG_TOPIC_PRUNE,,}" == "true" ]]; then
    tp_tag="_TP"
  fi
  if [[ "${COMRAG_RELATION_PRUNE_COMBINATION,,}" == "true" ]]; then
    rc_tag="_RC"
  fi
  if [[ "${COMRAG_SELF_CONSISTENCY,,}" == "true" ]]; then
    sc_tag="_slf${COMRAG_SELF_CONSISTENCY_THRESHOLD}"
  fi
  RESULT_FILENAME="shot-${COMRAG_LLM_TYPE}-${SAMPLE_BASE}-${COMRAG_EMBEDDING_MODEL_NAME}-w${COMRAG_WIDTH}d${COMRAG_DEPTH}s${COMRAG_NUM_SENTS_FOR_REASONING}sw${COMRAG_SLIDING_WINDOW_SIZE}_${COMRAG_SLIDING_WINDOW_STEP}${sc_tag}${tp_tag}${rc_tag}.json"
fi

SAMPLE_JSON="$DATA_DIR/${SAMPLE_BASE}.json"
SUBQ_JSON="$DATA_DIR/${SAMPLE_BASE}_subquestions.json"
RUN_LOG_DIR="$WF_DIR/runs/$DATASET_NAME/$RUN_TAG"
mkdir -p "$RUN_LOG_DIR"
SUMMARY_TXT="$RUN_LOG_DIR/summary.txt"

COMRAG_STDOUT_LOG="$RUN_LOG_DIR/${LOG_PREFIX}_${SAMPLE_BASE}_${MODEL_TAG}.txt"
COMRAG_DEFAULT_LOG="${COMRAG_LOG_DIR:-${WF_DIR}/logs}/${LOG_PREFIX}_${SAMPLE_BASE}_${MODEL_TAG}.txt"
COMRAG_RESULT_JSON="$COMRAG_DIR/${RESULT_FILENAME}"
EVAL_RESULT_JSON="$EVAL_DIR/${RESULT_FILENAME}"
RESULT_STEM="${RESULT_FILENAME%.json}"
EVAL_ERROR_JSON="$EVAL_DIR/${RESULT_STEM}_error.json"
SEM_JUDGED_JSON="$EVAL_DIR/${RESULT_STEM}_semantic_judged.json"

calc_comrag_total(){
  local start="${COMRAG_START:-0}"
  local end="${COMRAG_END:--1}"
  local total="$SAMPLE_SIZE"
  if ! [[ "$start" =~ ^[0-9]+$ ]]; then
    echo "COMRAG_START must be a non-negative integer, got: $start" >&2
    exit 1
  fi
  if ! [[ "$end" =~ ^-?[0-9]+$ ]]; then
    echo "COMRAG_END must be an integer, got: $end" >&2
    exit 1
  fi
  if (( start > total )); then
    total=0
  elif (( end < 0 || end > total )); then
    total=$((total - start))
  elif (( end < start )); then
    echo "COMRAG_END must be greater than or equal to COMRAG_START, got start=$start end=$end" >&2
    exit 1
  else
    total=$((end - start))
  fi
  echo "$total"
}
COMRAG_TOTAL="$(calc_comrag_total)"

log(){ echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$SUMMARY_TXT"; }
run_cmd(){ [[ "$DRY_RUN" == "1" ]] && log "DRY_RUN: $*" || eval "$@"; }

extract_eval_accuracy(){ python3 - "$1" <<'PY'
import re,sys
t=open(sys.argv[1],encoding='utf-8',errors='ignore').read();m=re.findall(r"Exact Match:\s*([0-9]*\.?[0-9]+)",t);print(m[-1] if m else "NA")
PY
}

calc_real_accuracy(){ python3 - "$1" "$2" "$3" <<'PY'
import json,sys
err=json.load(open(sys.argv[1],encoding='utf-8'));sem=json.load(open(sys.argv[2],encoding='utf-8'));total=int(sys.argv[3])
orig_error=len(err);fixed=sum(1 for i in sem if bool(i.get('semantic_judge',{}).get('is_correct',False)))
machine_right=total-orig_error;real_right=machine_right+fixed;real_acc=real_right/total if total else 0.0
print(f"orig_error={orig_error}\nfixed_by_llm={fixed}\nmachine_right={machine_right}\nreal_right={real_right}\nreal_accuracy={real_acc:.6f}")
PY
}

restart_server_if_needed(){
  local c=0; [[ -f "$COUNTER_FILE" ]] && c="$(cat "$COUNTER_FILE")"; c=$((c+1)); echo "$c" > "$COUNTER_FILE"
  if (( c % RESTART_EVERY == 0 )); then
    log "run_count=$c reached RESTART_EVERY=$RESTART_EVERY, restarting wikidata server"
    run_cmd "pkill -f 'uvicorn query_server:app --host 0.0.0.0 --port 50008' || true"
    if [[ "$DRY_RUN" == "1" ]]; then
      log "DRY_RUN: skip old-process exit checks"
    else
      local kill_elapsed=0
      while pgrep -f "uvicorn query_server:app --host 0.0.0.0 --port 50008" >/dev/null 2>&1; do
        if (( kill_elapsed >= 60 )); then
          log "ERROR: old server process still alive after ${kill_elapsed}s"
          exit 1
        fi
        sleep 2
        kill_elapsed=$((kill_elapsed + 2))
      done
      log "old server process fully stopped after ${kill_elapsed}s"
    fi
    run_cmd "cd '$SERVER_DIR' && nohup bash run_server.sh > '$RUN_LOG_DIR/wikidata_server_restart.log' 2>&1 &"
    if [[ "$DRY_RUN" == "1" ]]; then
      log "DRY_RUN: skip server health checks after restart"
    else
      local pid_elapsed=0
      while ! pgrep -f "uvicorn query_server:app --host 0.0.0.0 --port 50008" >/dev/null 2>&1; do
        if (( pid_elapsed >= 60 )); then
          log "ERROR: new server process did not appear within ${pid_elapsed}s"
          [[ -f "$RUN_LOG_DIR/wikidata_server_restart.log" ]] && tail -n 80 "$RUN_LOG_DIR/wikidata_server_restart.log" | tee -a "$SUMMARY_TXT"
          exit 1
        fi
        sleep 2
        pid_elapsed=$((pid_elapsed + 2))
      done
      log "new server process detected after ${pid_elapsed}s"
      local elapsed=0
      local ok=0
      log "waiting for server readiness: max=${RESTART_WAIT_SECONDS}s interval=${RESTART_CHECK_INTERVAL}s target=${RESTART_CHECK_HOST}:${RESTART_CHECK_PORT}"
      while (( elapsed < RESTART_WAIT_SECONDS )); do
        if bash -c "echo > /dev/tcp/${RESTART_CHECK_HOST}/${RESTART_CHECK_PORT}" >/dev/null 2>&1; then
          ok=1
          log "server is ready after ${elapsed}s"
          break
        fi
        sleep "$RESTART_CHECK_INTERVAL"
        elapsed=$((elapsed + RESTART_CHECK_INTERVAL))
        log "server not ready yet, elapsed=${elapsed}s"
      done
      if [[ "$ok" -ne 1 ]]; then
        log "ERROR: server not ready within ${RESTART_WAIT_SECONDS}s after restart"
        exit 1
      fi
    fi
  else
    log "run_count=$c, skip restart"
  fi
}

fix_server_addr_file(){
  local target_host="$RESTART_CHECK_HOST"
  [[ -z "$target_host" ]] && target_host="127.0.0.1"
  if [[ -f "$SERVER_URLS_FILE" ]]; then
    local first_line=""
    first_line="$(head -n 1 "$SERVER_URLS_FILE" || true)"
    if [[ "$first_line" == http://0.0.0.0:* ]]; then
      local fixed_line="${first_line/http:\/\/0.0.0.0/http:\/\/$target_host}"
      if [[ "$DRY_RUN" == "1" ]]; then
        log "DRY_RUN: fix server addr in $SERVER_URLS_FILE: $first_line -> $fixed_line"
      else
        printf '%s\n' "$fixed_line" > "$SERVER_URLS_FILE"
        log "fixed server addr in $SERVER_URLS_FILE: $first_line -> $fixed_line"
      fi
    fi
  fi
}

log "workflow start dataset=$DATASET_NAME sample_size=$SAMPLE_SIZE comrag_range=[${COMRAG_START},${COMRAG_END}) comrag_total=$COMRAG_TOTAL run_tag=$RUN_TAG dry_run=$DRY_RUN"
fix_server_addr_file

if [[ "${USE_EXISTING_SAMPLE,,}" == "1" || "${USE_EXISTING_SAMPLE,,}" == "true" ]]; then
  log "USE_EXISTING_SAMPLE=$USE_EXISTING_SAMPLE, skip random sampling and reuse: $SAMPLE_JSON"
  if [[ "$DRY_RUN" != "1" && ! -f "$SAMPLE_JSON" ]]; then
    log "ERROR: existing sample file not found: $SAMPLE_JSON"
    exit 1
  fi
else
  seed_arg=""; [[ -n "$SEED" ]] && seed_arg="--seed $SEED"
  run_cmd "python3 '$WF_DIR/sample_dataset.py' --input '$SOURCE_JSON' --output '$SAMPLE_JSON' --k '$SAMPLE_SIZE' $seed_arg --overwrite | tee '$RUN_LOG_DIR/sample.log'"
fi
[[ "$DRY_RUN" != "1" ]] && cp -f "$SAMPLE_JSON" "$RUN_LOG_DIR/"

if [[ "${USE_EXISTING_SUBQ,,}" == "1" || "${USE_EXISTING_SUBQ,,}" == "true" ]]; then
  log "USE_EXISTING_SUBQ=$USE_EXISTING_SUBQ, skip subquestion generation and reuse: $SUBQ_JSON"
  if [[ "$DRY_RUN" != "1" && ! -f "$SUBQ_JSON" ]]; then
    log "ERROR: existing subquestion file not found: $SUBQ_JSON"
    exit 1
  fi
else
  run_cmd "cd '$DATA_DIR' && python -u generate_subquestions.py --input_json '$(basename "$SAMPLE_JSON")' --output_json '$(basename "$SUBQ_JSON")' --question_key question --subq_key sub_questions --model '$SUBQ_MODEL' --temperature '$SUBQ_TEMPERATURE' --max_subquestions '$SUBQ_MAX_SUBQUESTIONS' --start '$SUBQ_START' --end '$SUBQ_END' --save_every '$SUBQ_SAVE_EVERY' --skip_existing '$SUBQ_SKIP_EXISTING' --max_retries '$SUBQ_MAX_RETRIES' --retry_wait '$SUBQ_RETRY_WAIT' --api_key '$SUBQ_API_KEY' --base_url '$SUBQ_BASE_URL' --proxy_url '$SUBQ_PROXY_URL' --prompt_file '$SUBQ_PROMPT_FILE' --prompt_text '$SUBQ_PROMPT_TEXT' | tee '$RUN_LOG_DIR/subquestions.log'"
fi
[[ "$DRY_RUN" != "1" ]] && cp -f "$SUBQ_JSON" "$RUN_LOG_DIR/"

log "reset ComRAG result file before run: $COMRAG_RESULT_JSON"
run_cmd "rm -f '$COMRAG_RESULT_JSON'"
run_cmd "cd '$COMRAG_DIR' && LOG_DIR='${COMRAG_LOG_DIR}' python -u main_comrag.py --dataset '$SAMPLE_BASE' --start '$COMRAG_START' --end '$COMRAG_END' --max_length '$COMRAG_MAX_LENGTH' --temperature_exploration '$COMRAG_TEMPERATURE_EXPLORATION' --temperature_reasoning '$COMRAG_TEMPERATURE_REASONING' --width '$COMRAG_WIDTH' --depth '$COMRAG_DEPTH' --remove_unnecessary_rel '$COMRAG_REMOVE_UNNECESSARY_REL' --LLM_type_rp '$COMRAG_LLM_TYPE_RP' --LLM_type '$COMRAG_LLM_TYPE' --openai_base_url '$COMRAG_OPENAI_BASE_URL' --opeani_api_keys '$COMRAG_OPENAI_API_KEYS' --openai_proxy '$COMRAG_OPENAI_PROXY' --embedding_model_name '$COMRAG_EMBEDDING_MODEL_NAME' --relation_prune_combination '$COMRAG_RELATION_PRUNE_COMBINATION' --num_sents_for_reasoning '$COMRAG_NUM_SENTS_FOR_REASONING' --self_consistency '$COMRAG_SELF_CONSISTENCY' --self_consistency_threshold '$COMRAG_SELF_CONSISTENCY_THRESHOLD' --clue_query '$COMRAG_CLUE_QUERY' --advanced_wiki_search '$COMRAG_ADVANCED_WIKI_SEARCH' --advanced_wiki_search_topk '$COMRAG_ADVANCED_WIKI_SEARCH_TOPK' --advanced_entity_find '$COMRAG_ADVANCED_ENTITY_FIND' --advanced_entity_find_topk '$COMRAG_ADVANCED_ENTITY_FIND_TOPK' --advanced_entity_bm25_direct_topk '$COMRAG_ADVANCED_ENTITY_BM25_DIRECT_TOPK' --advanced_entity_question_prune '$COMRAG_ADVANCED_ENTITY_QUESTION_PRUNE' --advanced_entity_question_topk '$COMRAG_ADVANCED_ENTITY_QUESTION_TOPK' --topic_prune '$COMRAG_TOPIC_PRUNE' --advanced_topic_prune '$COMRAG_ADVANCED_TOPIC_PRUNE' --detailed_output '$COMRAG_DETAILED_OUTPUT' --advanced_kg_search '$COMRAG_ADVANCED_KG_SEARCH' --advanced_kg_relation_selector '$COMRAG_ADVANCED_KG_RELATION_SELECTOR' --advanced_retrieval '$COMRAG_ADVANCED_RETRIEVAL' --source_entity_group_top1 '$COMRAG_SOURCE_ENTITY_GROUP_TOP1' 2>&1 | tee '$COMRAG_STDOUT_LOG'"
[[ -f "$COMRAG_DEFAULT_LOG" && "$DRY_RUN" != "1" ]] && cp -f "$COMRAG_DEFAULT_LOG" "$RUN_LOG_DIR/" || true
if [[ -f "$COMRAG_RESULT_JSON" ]]; then cp -f "$COMRAG_RESULT_JSON" "$RUN_LOG_DIR/"; elif [[ "$DRY_RUN" != "1" ]]; then log "ERROR: expected result missing: $COMRAG_RESULT_JSON"; exit 1; else log "DRY_RUN: skip missing-result check: $COMRAG_RESULT_JSON"; fi

run_cmd "cp -f '$COMRAG_RESULT_JSON' '$EVAL_RESULT_JSON'"
EVAL_LOG="$RUN_LOG_DIR/eval_machine.log"
run_cmd "cd '$EVAL_DIR' && python -u eval.py --dataset '$SAMPLE_BASE' --output_file '$(basename "$EVAL_RESULT_JSON")' --data_question_string '$EVAL_DATA_QUESTION_STRING' | tee '$EVAL_LOG'"
if [[ "$DRY_RUN" == "1" ]]; then log "DRY_RUN: skip parsing machine accuracy"; else MACHINE_ACC="$(extract_eval_accuracy "$EVAL_LOG")"; log "machine_exact_match=$MACHINE_ACC"; fi

SEM_LOG="$RUN_LOG_DIR/eval_semantic.log"
sem_only=""; [[ "${SEM_ONLY_UNMATCHED,,}" == "true" ]] && sem_only="--only-unmatched"
sem_verbose=""; [[ "${SEM_VERBOSE,,}" == "true" ]] && sem_verbose="--verbose"
run_cmd "cd '$ROOT' && python eval/llm_semantic_judge.py --input '$EVAL_ERROR_JSON' --output '$SEM_JUDGED_JSON' --model '$SEM_MODEL' --api-key '$SEM_API_KEY' --base-url '$SEM_BASE_URL' --temperature '$SEM_TEMPERATURE' --max-tokens '$SEM_MAX_TOKENS' --retries '$SEM_RETRIES' --sleep-seconds '$SEM_SLEEP_SECONDS' --proxy '$SEM_PROXY' $sem_only $sem_verbose | tee '$SEM_LOG'"
if [[ "$DRY_RUN" == "1" ]]; then log "DRY_RUN: skip parsing real accuracy"; else cp -f "$EVAL_ERROR_JSON" "$RUN_LOG_DIR/" || true; cp -f "$SEM_JUDGED_JSON" "$RUN_LOG_DIR/" || true; REAL_STATS="$(calc_real_accuracy "$EVAL_ERROR_JSON" "$SEM_JUDGED_JSON" "$COMRAG_TOTAL")"; log "real_accuracy_stats:\n$REAL_STATS"; fi

restart_server_if_needed
log "workflow completed"
