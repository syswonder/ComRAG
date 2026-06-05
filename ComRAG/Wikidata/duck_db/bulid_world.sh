#!/bin/bash
export LOG_DIR="${LOG_DIR:-./logs}"
mkdir -p "${LOG_DIR}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

run_step() {
    STEP_NAME=$1
    CMD=$2
    LOG_FILE=$3

    echo -e "${BLUE}=== ${STEP_NAME} ===${NC}"
    eval "$CMD 2>&1 | tee ${LOG_FILE}"
    echo -e "${GREEN}=== ${STEP_NAME} completed ===${NC}\n"
}

run_step "Database Initialization" "python init_database.py" "${LOG_DIR}/init_database.log"
run_step "Checking Database" "python check_database.py" "${LOG_DIR}/check_database.log"
run_step "Testing Database Before Index" "python test_database.py" "${LOG_DIR}/test_database_before_index.log"
run_step "Creating Index" "python create_index.py" "${LOG_DIR}/create_index.log"
run_step "Testing Database After Index" "python test_database.py" "${LOG_DIR}/test_database_after_index.log"

echo -e "${YELLOW}=== All Steps Completed ===${NC}"
