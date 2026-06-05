import atexit
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context

_ARGS = None
_WIKI_CLIENT = None
_FETCH_CANDIDATE_PARAGRAPHS = None
_PRINT_STAGE = None
_PRINT_INDENTED = None

_TOPIC_DOCS_EXECUTOR = None
_TOPIC_DOCS_EXECUTOR_BACKEND = ""
_TOPIC_DOCS_EXECUTOR_WORKERS = 0


def configure_topic_docs_parallel_runtime(
    args,
    wiki_client,
    fetch_candidate_paragraphs,
    print_stage,
    print_indented,
):
    global _ARGS, _WIKI_CLIENT
    global _FETCH_CANDIDATE_PARAGRAPHS, _PRINT_STAGE, _PRINT_INDENTED

    _ARGS = args
    _WIKI_CLIENT = wiki_client
    _FETCH_CANDIDATE_PARAGRAPHS = fetch_candidate_paragraphs
    _PRINT_STAGE = print_stage
    _PRINT_INDENTED = print_indented


def _shutdown_topic_docs_executor():
    global _TOPIC_DOCS_EXECUTOR
    if _TOPIC_DOCS_EXECUTOR is None:
        return
    try:
        _TOPIC_DOCS_EXECUTOR.shutdown(wait=True, cancel_futures=False)
    except Exception:
        pass
    _TOPIC_DOCS_EXECUTOR = None


atexit.register(_shutdown_topic_docs_executor)


def _get_topic_docs_executor(task_count):
    global _TOPIC_DOCS_EXECUTOR, _TOPIC_DOCS_EXECUTOR_BACKEND, _TOPIC_DOCS_EXECUTOR_WORKERS

    if _ARGS is None:
        return None, "serial"

    if not getattr(_ARGS, "topic_docs_parallel", False):
        return None, "serial"

    requested_workers = int(getattr(_ARGS, "topic_docs_parallel_workers", 0) or 0)
    if requested_workers <= 0:
        requested_workers = 1
    resolved_workers = max(1, min(requested_workers, int(task_count or 1)))
    if resolved_workers <= 1:
        return None, "serial"

    backend = str(getattr(_ARGS, "topic_docs_parallel_backend", "thread") or "thread").strip().lower()
    if backend not in {"process", "thread"}:
        backend = "thread"

    if (
        _TOPIC_DOCS_EXECUTOR is not None
        and _TOPIC_DOCS_EXECUTOR_BACKEND == backend
        and _TOPIC_DOCS_EXECUTOR_WORKERS == resolved_workers
    ):
        return _TOPIC_DOCS_EXECUTOR, backend

    _shutdown_topic_docs_executor()

    if backend == "process":
        try:
            mp_ctx = get_context("fork")
            _TOPIC_DOCS_EXECUTOR = ProcessPoolExecutor(max_workers=resolved_workers, mp_context=mp_ctx)
            _TOPIC_DOCS_EXECUTOR_BACKEND = backend
            _TOPIC_DOCS_EXECUTOR_WORKERS = resolved_workers
            return _TOPIC_DOCS_EXECUTOR, backend
        except Exception as exc:
            if _PRINT_STAGE is not None:
                _PRINT_STAGE('Collect Topic Docs', level=2)
            if _PRINT_INDENTED is not None:
                _PRINT_INDENTED(f"Failed to init process pool, fallback to serial: {exc}")
            return None, "serial"

    _TOPIC_DOCS_EXECUTOR = ThreadPoolExecutor(max_workers=resolved_workers)
    _TOPIC_DOCS_EXECUTOR_BACKEND = "thread"
    _TOPIC_DOCS_EXECUTOR_WORKERS = resolved_workers
    return _TOPIC_DOCS_EXECUTOR, "thread"


def _fetch_candidate_paragraphs_task(task):
    entity_id, entity_name, question_text = task
    topic_candidate = {'name': entity_name, 'id': entity_id}
    try:
        resolved_candidate, paragraphs = _FETCH_CANDIDATE_PARAGRAPHS(
            topic_candidate,
            question_text,
            _ARGS,
            _WIKI_CLIENT,
        )
        return {
            'entity_id': entity_id,
            'entity_name': entity_name,
            'resolved_candidate': dict(resolved_candidate or {'name': entity_name, 'id': entity_id}),
            'paragraphs': list(paragraphs or []),
            'error': '',
        }
    except Exception as exc:
        return {
            'entity_id': entity_id,
            'entity_name': entity_name,
            'resolved_candidate': {'name': entity_name, 'id': entity_id},
            'paragraphs': [],
            'error': str(exc),
        }


def fetch_topic_docs_parallel_results(entity_items, entity_paragraph_cache, processed_question):
    uncached_tasks = []
    for entity_id, entity_name in entity_items:
        cached_candidate = entity_paragraph_cache.get(entity_id, {})
        if cached_candidate:
            continue
        uncached_tasks.append((entity_id, entity_name, processed_question))

    parallel_results_by_entity_id = {}
    if not uncached_tasks:
        return parallel_results_by_entity_id

    executor, backend = _get_topic_docs_executor(len(uncached_tasks))
    if executor is not None:
        if _PRINT_INDENTED is not None:
            _PRINT_INDENTED(
                f"Collect Topic Docs parallel fetch: backend={backend}, "
                f"workers={_TOPIC_DOCS_EXECUTOR_WORKERS}, tasks={len(uncached_tasks)}"
            )
        try:
            parallel_results = list(executor.map(_fetch_candidate_paragraphs_task, uncached_tasks))
        except Exception as exc:
            if _PRINT_INDENTED is not None:
                _PRINT_INDENTED(f"Parallel fetch failed, fallback to serial: {exc}")
            parallel_results = [_fetch_candidate_paragraphs_task(task) for task in uncached_tasks]
    else:
        parallel_results = [_fetch_candidate_paragraphs_task(task) for task in uncached_tasks]

    for result_item in parallel_results:
        result_entity_id = str(result_item.get('entity_id', '') or '').strip()
        if not result_entity_id:
            continue
        parallel_results_by_entity_id[result_entity_id] = result_item

    return parallel_results_by_entity_id
