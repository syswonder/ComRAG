# Workflow Usage

## 1. Available Scripts

- `workflow/run_workflow.sh`
  - Runs one complete workflow: sampling, subquestion generation, experiment, evaluation, semantic judging, and summary.
- `workflow/run_workflow_batch.sh`
  - Runs the single workflow N times and aggregates the results.
- `workflow/sample_dataset.py`
  - Randomly samples from a source dataset.
- `workflow/workflow.env`
  - Central configuration file. Prefer changing this file instead of editing the scripts directly.

When moving the project to another directory, update `PROJECT_BASE_DIR` in `workflow.env`; script paths are derived from it.

---

## 2. Supported Datasets

Only the following dataset names are accepted:

- `hotpottrain`
- `musiquedev`
- `2wikidev`

The scripts derive the ComRAG/eval dataset name as `<DATASET_NAME>_sample300`.

---

## 3. Common Commands

### 3.1 Batch Run

```bash
N_RUNS=3 \
DATASET_NAME=musiquedev \
SOURCE_JSON=ComRAG/data/musique_ans_v1.0_dev.json \
bash workflow/run_workflow_batch.sh

N_RUNS=3 \
DATASET_NAME=hotpottrain \
SOURCE_JSON=ComRAG/data/hotpot_train_v1.1.json \
bash workflow/run_workflow_batch.sh

N_RUNS=3 \
DATASET_NAME=2wikidev \
SOURCE_JSON=ComRAG/data/2wikidev.json \
bash workflow/run_workflow_batch.sh
```

### 3.2 Single Run

```bash
DATASET_NAME=hotpottrain \
SOURCE_JSON=ComRAG/data/hotpot_train_v1.1.json \
bash workflow/run_workflow.sh

DATASET_NAME=2wikidev \
SOURCE_JSON=ComRAG/data/2wikidev.json \
bash workflow/run_workflow.sh
```

### 3.3 Dry Run

```bash
N_RUNS=1 DRY_RUN=1 \
DATASET_NAME=hotpottrain \
SOURCE_JSON=ComRAG/data/hotpot_train_v1.1.json \
bash workflow/run_workflow_batch.sh
```

---

## 4. Workflow Steps

Each `run_workflow.sh` round performs the following steps:

1. Sample 300 records and write `.../data/<dataset>_sample300.json`.
2. Generate subquestions and write `.../data/<dataset>_sample300_subquestions.json`.
3. Run `main_comrag.py` and write experiment logs and result JSON.
4. Run `eval.py` and record machine `Exact Match`.
5. Run `llm_semantic_judge.py` and compute corrected real accuracy.
6. Restart the Wikidata service when the restart counter reaches the configured interval.

The batch workflow, `run_workflow_batch.sh`, does the following:

- Repeats the single workflow N times.
- Uses an independent `RUN_TAG` for each round.
- Aggregates round status and accuracy into `summary.csv`.

---

## 5. Service Restart Logic

Counter file: `workflow/.run_counter`

- The counter is incremented by 1 after each round.
- When `count % RESTART_EVERY == 0`, the restart command is triggered. The default interval is 2 rounds.

Waiting strategy after restart:

- Wait up to `RESTART_WAIT_SECONDS=1200` seconds, or 20 minutes.
- Check `RESTART_CHECK_HOST:RESTART_CHECK_PORT` every `RESTART_CHECK_INTERVAL=60` seconds.
- Continue immediately when the service becomes reachable.
- If the service is still unreachable after 20 minutes, the round exits as failed.

---

## 6. Completion Checks

The experiment step runs in the foreground:

- `python -u main_comrag.py ... | tee ...`

The next step starts only after the command returns. The workflow then verifies that the expected result file exists:

- `shot-...-<dataset>_sample300-..._RC.json`

If the file is missing, the workflow exits with an error and does not run evaluation.

---

## 7. Output Directories

### 7.1 Per-Round Archive

`workflow/runs/<dataset>/<run_tag>/`

Contains:

- sampled dataset copy
- subquestion file copy
- experiment log
- experiment result JSON
- eval log
- semantic judge log
- `summary.txt`

### 7.2 Batch Summary

`workflow/batch_runs/<dataset>/<batch_tag>/`

Contains:

- `batch.log`
- `summary.csv`, including round status, machine accuracy, real accuracy, and `run_dir`

---

## 8. Common Parameters

These are usually changed in `workflow.env`:

- `DEFAULT_SAMPLE_SIZE`: default sample size, currently 300.
- `DEFAULT_RESTART_EVERY`: restart interval in rounds.
- `RESTART_WAIT_SECONDS`: maximum wait time after restart.
- `RESTART_CHECK_INTERVAL`: service probing interval.
- `COMRAG_*`: main experiment parameters.
- `COMRAG_START / COMRAG_END`: sample interval for the main experiment, using right-open interval `[start,end)`. `COMRAG_END=-1` means run to the end of the sample file.
- `SUBQ_*`: subquestion generation parameters.
- `SEM_*`: semantic judge parameters.

Prefer changing `workflow.env` instead of editing scripts directly.

- `USE_EXISTING_SAMPLE`: whether to skip random sampling and reuse the existing `<dataset>_sample300.json`.
  - `0`: resample each round.
  - `1`: reuse the existing sample file.
- `USE_EXISTING_SUBQ`: whether to skip subquestion generation and reuse the existing `<dataset>_sample300_subquestions.json`.
  - `0`: generate subquestions each round.
  - `1`: reuse the existing subquestion file.

## 9. Result Filename Rule

The result filename follows the ComRAG source function `save_2_jsonl_simplier()`.

- If `RESULT_FILENAME=...` is set in `workflow.env`, the workflow uses that filename.
- If `RESULT_FILENAME=` is empty, the workflow generates the filename automatically:

`shot-<LLM_type>-<dataset>-<embedding>-w<width>d<depth>s<num_sents>sw<window>_<step><_slf<threshold>><_TP><_RC>.json`

Rules:

- `_slf<threshold>` is added only when `self_consistency=True`.
- `_TP` is added only when `topic_prune=True`.
- `_RC` is added only when `relation_prune_combination=True`.

This matches the ComRAG source naming rule instead of relying on filename guessing.
