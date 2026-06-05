import json
import os
import re
from contextlib import redirect_stderr, redirect_stdout
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from difflib import get_close_matches
from io import StringIO
from multiprocessing import get_context

from client import Entity
from prompt_list import query_entity_relation_judge
from relation_selection import select_relations
from utils import print_indented, print_stage, run_llm


@dataclass
class QueryPlan:
    type: str
    entity: str = ""
    relation: str = ""
    left: "QueryPlan" = None
    right: "QueryPlan" = None


_RUNTIME_WIKI_CLIENT = None
_RUNTIME_ARGS = None
_RUNTIME_ENTITY_NAME_TO_QID = {}
_DEBUG_CANDIDATE_PREVIEW_LIMIT = 20
_MAX_CANDIDATES_PER_ENTITY_RELATION = 100


def _debug_enabled():
    if _RUNTIME_ARGS is None:
        return True
    return bool(getattr(_RUNTIME_ARGS, "detailed_output", False))


def _debug_log(message, level=3, offset=0):
    if not _debug_enabled():
        return
    print_stage('Advanced KG Debug', level=level)
    print_indented(str(message), offset=offset)


def _normalize_entity_key(entity_name):
    return re.sub(r"\s+", " ", str(entity_name or "")).strip().lower()


def _empty_retrieve_result(return_relation_contexts=False):
    if return_relation_contexts:
        return set(), [], {}
    return set()


def _parallel_retrieve_with_context(task):
    real_entity, relation_name = task
    log_buffer = StringIO()
    try:
        with redirect_stdout(log_buffer), redirect_stderr(log_buffer):
            node_result, node_contexts, node_entity_map = retrieve_with_context(
                real_entity,
                relation_name,
            )
        return {
            "ok": True,
            "real_entity": real_entity,
            "result": node_result,
            "contexts": node_contexts,
            "entity_map": node_entity_map,
            "logs": log_buffer.getvalue(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "real_entity": real_entity,
            "error": str(exc),
            "logs": log_buffer.getvalue(),
        }


def _execute_retrieve_tasks_parallel(mapped_entities, relation_name, source_name, stage_level=2):
    runtime_args = _RUNTIME_ARGS
    backend = str(getattr(runtime_args, "advanced_kg_source_parallel_backend", "process") or "process").strip().lower()
    max_workers = int(getattr(runtime_args, "advanced_kg_source_parallel_workers", 0) or 0)
    if max_workers <= 0:
        max_workers = min(len(mapped_entities), os.cpu_count() or 1)
    max_workers = max(1, min(max_workers, len(mapped_entities)))

    if backend == "process":
        try:
            ctx = get_context("fork")
            executor_cls = lambda: ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx)
        except Exception:
            backend = "thread"

    if backend == "thread":
        executor_cls = lambda: ThreadPoolExecutor(max_workers=max_workers)

    if backend not in {"process", "thread"}:
        _debug_log(
            f"unknown advanced_kg_source_parallel_backend='{backend}', fallback to thread pool",
            level=stage_level + 1,
        )
        executor_cls = lambda: ThreadPoolExecutor(max_workers=max_workers)
        backend = "thread"

    tasks = [(real_entity, relation_name) for real_entity in mapped_entities]
    _debug_log(
        f"parallel mapped retrieve start: source={source_name}, relation={relation_name}, backend={backend}, workers={max_workers}, tasks={len(tasks)}",
        level=stage_level + 1,
    )

    with executor_cls() as executor:
        return list(executor.map(_parallel_retrieve_with_context, tasks))


def configure_runtime(wiki_client, args):
    global _RUNTIME_WIKI_CLIENT, _RUNTIME_ARGS
    _RUNTIME_WIKI_CLIENT = wiki_client
    _RUNTIME_ARGS = args
    _debug_log(
        f"Runtime configured: embedding_model={getattr(args, 'embedding_model_name', '')}, "
        f"llm={getattr(args, 'LLM_type', '')}"
    )


def _set_runtime_entity_index(topic_entity):
    global _RUNTIME_ENTITY_NAME_TO_QID
    _RUNTIME_ENTITY_NAME_TO_QID = {}

    for qid, entity_name in dict(topic_entity or {}).items():
        qid_text = str(qid or "").strip()
        entity_text = str(entity_name or "").strip()
        if not qid_text or not entity_text:
            continue
        key = _normalize_entity_key(entity_text)
        if key and key not in _RUNTIME_ENTITY_NAME_TO_QID:
            _RUNTIME_ENTITY_NAME_TO_QID[key] = qid_text

    _debug_log(f"runtime entity index size={len(_RUNTIME_ENTITY_NAME_TO_QID)}")


def retrieve(entity, relation="", top_k=None, return_relation_contexts=False):
    _debug_log(f"retrieve start: entity={entity}, relation={relation}, top_k={top_k}")

    if _RUNTIME_WIKI_CLIENT is None or _RUNTIME_ARGS is None:
        raise RuntimeError("advanced_kg_planner runtime is not configured. Call configure_runtime(...) first.")

    entity_text = str(entity or "").strip()
    if not entity_text:
        return _empty_retrieve_result(return_relation_contexts)

    if entity_text.upper().startswith("Q"):
        entity_qid = entity_text
    else:
        cached_qid = _RUNTIME_ENTITY_NAME_TO_QID.get(_normalize_entity_key(entity_text), "")
        if cached_qid:
            entity_qid = str(cached_qid).strip()
            _debug_log(f"entity qid hit runtime index: {entity_text} -> {entity_qid}")
        else:
            candidate_qids = _RUNTIME_WIKI_CLIENT.query_all("label2qid", entity_text)
            _debug_log(f"label2qid fallback candidates for '{entity_text}': {candidate_qids}")
            if not isinstance(candidate_qids, list) or not candidate_qids:
                _debug_log("label2qid returned empty, early return empty set")
                return _empty_retrieve_result(return_relation_contexts)
            entity_qid = str(candidate_qids[0]).strip()
        if not entity_qid:
            _debug_log("resolved entity_qid is empty, early return empty set")
            return _empty_retrieve_result(return_relation_contexts)

    _debug_log(f"resolved entity_qid={entity_qid}")

    relation_dict = _RUNTIME_WIKI_CLIENT.query_all("get_all_relations_of_an_entity", entity_qid)
    if not isinstance(relation_dict, dict):
        _debug_log("get_all_relations_of_an_entity returned non-dict, early return empty set")
        return _empty_retrieve_result(return_relation_contexts)

    all_relations = []
    seen_keys = set()
    for direction in ("head", "tail"):
        relation_list = relation_dict.get(direction) or []
        for rel in relation_list:
            pid = str(getattr(rel, "pid", "") or "").strip()
            label = str(getattr(rel, "label", "") or "").strip()
            if not label:
                continue
            dedup_key = (pid, label)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            all_relations.append({
                "pid": pid,
                "label": label,
                "direction": direction,
            })

    if not all_relations:
        _debug_log("no candidate relations found, early return empty set")
        return _empty_retrieve_result(return_relation_contexts)

    _debug_log(f"deduped candidate relations={len(all_relations)}")

    relation_query = str(relation or "").strip()
    resolved_top_k = int(getattr(_RUNTIME_ARGS, "advanced_kg_relation_topk", 3) or 3) if top_k is None else int(top_k)
    if resolved_top_k < 0:
        resolved_top_k = 0

    top_items, top_scored_items = select_relations(
        relation_query=relation_query,
        all_relations=all_relations,
        args=_RUNTIME_ARGS,
        entity_qid=entity_qid,
        entity_name=entity_text,
        top_k=resolved_top_k,
    )
    _debug_log(f"relation selector done: selected={len(top_items)}")

    relation_contexts = []
    relation_contexts_by_key = {}
    for item in top_items:
        relation_context = {
            "relation": str(item.get("label", "") or "").strip(),
            "entity_name": entity_text,
            "entity_id": entity_qid,
            "head": str(item.get("direction", "")).strip().lower() == "head",
        }
        relation_contexts.append(relation_context)
        relation_contexts_by_key[(
            str(item.get("pid", "") or "").strip(),
            str(item.get("direction", "") or "").strip().lower(),
        )] = relation_context

    print_stage('Advanced KG Relation Retrieve', level=3)
    print_indented(f"Entity: {entity_text} ({entity_qid})")
    print_indented(f"Relation query: {relation_query}")
    print_indented(f"Candidate relations: {len(all_relations)}; keep top-{len(top_items)}")
    for idx, item in enumerate(top_items, start=1):
        score_text = ""
        if idx <= len(top_scored_items):
            score_text = f" (score={float(top_scored_items[idx - 1][0]):.4f})"
        print_indented(
            f"[{idx}] {item['pid']} | {item['label']} | {item['direction']}{score_text}",
            offset=1,
        )

    dedup_entities = {}
    entity_relation_context_map = {}
    for item in top_items:
        pid = str(item.get("pid", "") or "").strip()
        direction = str(item.get("direction", "") or "").strip().lower()
        if not pid:
            continue

        current_relation_context = relation_contexts_by_key.get((pid, direction))

        try:
            linked_entities = _RUNTIME_WIKI_CLIENT.query_all(
                "get_tail_entities_given_head_and_relation",
                entity_qid,
                pid,
            )
        except Exception as exc:
            _debug_log(f"entity fetch failed for pid={pid}: {exc}")
            continue

        if not isinstance(linked_entities, dict):
            continue

        if direction == "head":
            candidates = linked_entities.get("tail") or []
        elif direction == "tail":
            candidates = linked_entities.get("head") or []
        else:
            candidates = (linked_entities.get("tail") or []) + (linked_entities.get("head") or [])

        value_candidates = []
        if direction != "tail":
            try:
                tail_values = _RUNTIME_WIKI_CLIENT.query_all(
                    "get_tail_values_given_head_and_relation",
                    entity_qid,
                    pid,
                )
            except Exception as exc:
                _debug_log(f"value fetch failed for pid={pid}: {exc}")
                tail_values = []

            if isinstance(tail_values, list):
                for value_index, value in enumerate(tail_values):
                    value_text = str(value or "").strip()
                    if not value_text:
                        continue
                    # Keep a stable "[finish]" prefix for downstream routing, while
                    # making the id unique to avoid collisions across values/contexts.
                    finish_qid = f"[finish]::{entity_qid}::{pid}::{direction}::{value_index}"
                    value_candidates.append(Entity(qid=finish_qid, label=value_text))
            if value_candidates:
                _debug_log(
                    f"pid={pid} direction={direction} -> value_candidates={len(value_candidates)}",
                    offset=1,
                )

        if value_candidates:
            candidates = list(candidates) + value_candidates

        total_candidates = len(candidates)
        if total_candidates > _MAX_CANDIDATES_PER_ENTITY_RELATION:
            candidates = candidates[:_MAX_CANDIDATES_PER_ENTITY_RELATION]
            _debug_log(
                f"pid={pid} direction={direction} -> candidates={total_candidates}, "
                f"truncated_to={len(candidates)}",
                offset=1,
            )
        else:
            _debug_log(f"pid={pid} direction={direction} -> candidates={len(candidates)}", offset=1)

        candidate_preview_items = []
        for candidate in candidates[:_DEBUG_CANDIDATE_PREVIEW_LIMIT]:
            candidate_qid = str(getattr(candidate, "qid", "") or "").strip()
            candidate_label = str(getattr(candidate, "label", "") or "").strip()
            if candidate_qid:
                candidate_preview_items.append(f"{candidate_qid} | {candidate_label}")

        for idx, preview_text in enumerate(candidate_preview_items, start=1):
            _debug_log(f"candidate[{idx}] {preview_text}", offset=2)

        if len(candidates) > _DEBUG_CANDIDATE_PREVIEW_LIMIT:
            _debug_log(
                f"candidate preview truncated: showing {_DEBUG_CANDIDATE_PREVIEW_LIMIT}/{len(candidates)}",
                offset=2,
            )

        for candidate in candidates:
            candidate_qid = str(getattr(candidate, "qid", "") or "").strip()
            candidate_label = str(getattr(candidate, "label", "") or "").strip()
            if not candidate_qid:
                continue
            dedup_key = candidate_qid
            if dedup_key not in dedup_entities:
                dedup_entities[dedup_key] = (candidate_qid, candidate_label)
            if current_relation_context is not None:
                entity_relation_context_map.setdefault(candidate_qid, []).append(current_relation_context)

    print_stage('Advanced KG Entity Retrieve', level=3)
    print_indented(f"Linked entities after dedup: {len(dedup_entities)}")
    _debug_log(f"retrieve done: returned entities={len(dedup_entities)}")
    result = set(dedup_entities.values())
    if return_relation_contexts:
        return result, relation_contexts, entity_relation_context_map
    return result


def retrieve_with_context(entity, relation="", top_k=None):
    result, relation_contexts, entity_relation_context_map = retrieve(
        entity,
        relation,
        top_k=top_k,
        return_relation_contexts=True,
    )
    return result, relation_contexts, entity_relation_context_map


def execute(plan):
    _debug_log(
        f"execute node type={getattr(plan, 'type', None)} "
        f"entity={getattr(plan, 'entity', '')} relation={getattr(plan, 'relation', '')}",
        level=2,
    )

    if plan.type == "ATTRIBUTE":
        result = retrieve(plan.entity, plan.relation)
        _debug_log(f"ATTRIBUTE result size={len(result)}", level=2)
        return result

    if plan.type == "INTERSECTION":
        left = execute(plan.left)
        right = execute(plan.right)
        result = left & right
        _debug_log(f"INTERSECTION size: left={len(left)}, right={len(right)}, result={len(result)}", level=2)
        return result

    if plan.type == "UNION":
        left = execute(plan.left)
        right = execute(plan.right)
        result = left | right
        _debug_log(f"UNION size: left={len(left)}, right={len(right)}, result={len(result)}", level=2)
        return result

    raise ValueError(f"Unsupported plan type: {plan.type}")


def execute_with_context(plan):
    _debug_log(
        f"execute_with_context node type={getattr(plan, 'type', None)} "
        f"entity={getattr(plan, 'entity', '')} relation={getattr(plan, 'relation', '')}",
        level=2,
    )

    if plan.type == "ATTRIBUTE":
        result, relation_contexts, entity_relation_context_map = retrieve_with_context(plan.entity, plan.relation)
        _debug_log(
            f"ATTRIBUTE(with_context) result size={len(result)} relation_contexts={len(relation_contexts)}",
            level=2,
        )
        return result, relation_contexts, entity_relation_context_map

    if plan.type == "INTERSECTION":
        left_result, left_contexts, left_map = execute_with_context(plan.left)
        right_result, right_contexts, right_map = execute_with_context(plan.right)
        result = left_result & right_result
        contexts = left_contexts + right_contexts
        merged_map = {}
        for qid, _ in result:
            qid_text = str(qid or "").strip()
            if not qid_text:
                continue
            merged_map[qid_text] = (left_map.get(qid_text, []) + right_map.get(qid_text, []))
        _debug_log(
            f"INTERSECTION(with_context) size: left={len(left_result)}, right={len(right_result)}, result={len(result)}",
            level=2,
        )
        return result, contexts, merged_map

    if plan.type == "UNION":
        left_result, left_contexts, left_map = execute_with_context(plan.left)
        right_result, right_contexts, right_map = execute_with_context(plan.right)
        result = left_result | right_result
        contexts = left_contexts + right_contexts
        merged_map = {}
        for qid, contexts_list in left_map.items():
            merged_map[qid] = list(contexts_list)
        for qid, contexts_list in right_map.items():
            merged_map.setdefault(qid, []).extend(contexts_list)
        _debug_log(
            f"UNION(with_context) size: left={len(left_result)}, right={len(right_result)}, result={len(result)}",
            level=2,
        )
        return result, contexts, merged_map

    raise ValueError(f"Unsupported plan type: {plan.type}")


def _build_relation_context_key(relation_context):
    if not isinstance(relation_context, dict):
        return ""
    relation = str(relation_context.get("relation", "") or "").strip()
    entity_name = str(relation_context.get("entity_name", "") or "").strip()
    entity_id = str(relation_context.get("entity_id", "") or "").strip()
    direction = "head" if bool(relation_context.get("head", False)) else "tail"
    return "||".join([relation, entity_name, entity_id, direction])


def build_source_topic_entity_for_planning(topic_entity, entity_source_map):
    if not isinstance(topic_entity, dict) or not isinstance(entity_source_map, dict):
        return {}

    label_to_qid = {}
    for qid, label in dict(topic_entity or {}).items():
        qid_text = str(qid or '').strip()
        label_text = str(label or '').strip()
        if not qid_text or not label_text or not qid_text.startswith('Q'):
            continue
        label_key = _normalize_entity_key(label_text)
        if label_key and label_key not in label_to_qid:
            label_to_qid[label_key] = qid_text

    source_topic_entity = {}
    for source_name, entity_list in entity_source_map.items():
        source_text = str(source_name or '').strip()
        if not source_text or source_text == '[QUESTION]':
            continue
        if not isinstance(entity_list, (list, tuple, set)) or len(entity_list) == 0:
            continue

        source_key = _normalize_entity_key(source_text)
        source_qid = label_to_qid.get(source_key, '')
        if not source_qid:
            continue
        source_topic_entity[source_qid] = source_text

    return source_topic_entity


def execute_query_plan_with_source_mapping(query_plan, entity_source_map, question_text="", stage_level=2):
    source_entity_map = dict(entity_source_map or {})
    question_entities = [
        str(item or '').strip()
        for item in source_entity_map.get('[QUESTION]', [])
        if str(item or '').strip()
    ]

    source_entity_map = {
        str(source or '').strip(): [str(item or '').strip() for item in entities or [] if str(item or '').strip()]
        for source, entities in source_entity_map.items()
        if str(source or '').strip() and str(source or '').strip() != '[QUESTION]'
    }

    source_names = list(source_entity_map.keys())
    source_norm_to_name = {
        _normalize_entity_key(source_name): source_name
        for source_name in source_names
        if _normalize_entity_key(source_name)
    }

    def resolve_source_name(raw_source_name):
        source_text = str(raw_source_name or '').strip()
        if not source_text:
            return ''
        if source_text in source_entity_map:
            return source_text

        normalized_source = _normalize_entity_key(source_text)
        if normalized_source in source_norm_to_name:
            return source_norm_to_name[normalized_source]

        close_matches = get_close_matches(normalized_source, list(source_norm_to_name.keys()), n=1, cutoff=0.86)
        if close_matches:
            return source_norm_to_name.get(close_matches[0], '')
        return ''

    def normalize_plan_sources(plan_node):
        if plan_node is None:
            return
        node_type = getattr(plan_node, 'type', None)
        if node_type == 'ATTRIBUTE':
            raw_source_name = str(getattr(plan_node, 'entity', '') or '').strip()
            resolved_source_name = resolve_source_name(raw_source_name)
            if resolved_source_name and resolved_source_name != raw_source_name:
                print_stage('Advanced KG Execute', level=stage_level + 1)
                print_indented(
                    f"Normalized source in plan: '{raw_source_name}' -> '{resolved_source_name}'"
                )
                plan_node.entity = resolved_source_name
            return
        normalize_plan_sources(getattr(plan_node, 'left', None))
        normalize_plan_sources(getattr(plan_node, 'right', None))

    normalize_plan_sources(query_plan)

    def collect_plan_sources(plan_node):
        if plan_node is None:
            return set()
        if getattr(plan_node, 'type', None) == 'ATTRIBUTE':
            source_name = str(getattr(plan_node, 'entity', '') or '').strip()
            return {source_name} if source_name else set()
        left_sources = collect_plan_sources(getattr(plan_node, 'left', None))
        right_sources = collect_plan_sources(getattr(plan_node, 'right', None))
        return left_sources | right_sources

    planned_sources = collect_plan_sources(query_plan)
    unplanned_sources = sorted(
        [source_name for source_name in source_entity_map.keys() if source_name not in planned_sources],
        key=lambda item: str(item),
    )

    planned_source_entity_map = {
        source_name: entities
        for source_name, entities in source_entity_map.items()
        if source_name in planned_sources
    }

    unplanned_source_entities = []
    for source_name in unplanned_sources:
        unplanned_source_entities.extend(planned_source_entity_map.get(source_name, []))
        unplanned_source_entities.extend(source_entity_map.get(source_name, []))

    print_stage('Advanced KG Execute Stats', level=stage_level + 1)
    print_indented(
        f"source summary: planned={len(planned_sources)}, unplanned={len(unplanned_sources)}, "
        f"question_entities={len(question_entities)}, unplanned_source_entities={len(unplanned_source_entities)}"
    )

    if unplanned_sources:
        print_stage('Advanced KG Execute', level=stage_level + 1)
        print_indented(
            f"Sources absent from plan (fallback to standalone retrieve): {', '.join(unplanned_sources)}"
        )

    def merge_context_lists(base_contexts, extra_contexts):
        merged_contexts = []
        seen_context_keys = set()
        for context_item in (base_contexts or []) + (extra_contexts or []):
            context_key = _build_relation_context_key(context_item)
            if not context_key or context_key in seen_context_keys:
                continue
            seen_context_keys.add(context_key)
            merged_contexts.append(context_item)
        return merged_contexts

    def merge_entity_relation_maps(base_map, extra_map):
        merged_map = {}
        for qid, relation_contexts in dict(base_map or {}).items():
            qid_text = str(qid or '').strip()
            if not qid_text:
                continue
            merged_map[qid_text] = merge_context_lists([], relation_contexts or [])
        for qid, relation_contexts in dict(extra_map or {}).items():
            qid_text = str(qid or '').strip()
            if not qid_text:
                continue
            merged_map[qid_text] = merge_context_lists(
                merged_map.get(qid_text, []),
                relation_contexts or [],
            )
        return merged_map

    standalone_relation_query = str(question_text or '').strip()

    def run_retrieve_with_optional_parallel(entities, relation_name, source_name, is_standalone=False):
        aggregated_result = set()
        aggregated_contexts = []
        aggregated_entity_map = {}

        normalized_entities = [str(item or '').strip() for item in entities or [] if str(item or '').strip()]
        if not normalized_entities:
            return aggregated_result, aggregated_contexts, aggregated_entity_map

        parallel_backend = str(getattr(_RUNTIME_ARGS, "advanced_kg_source_parallel_backend", "process") or "process").strip().lower()
        parallel_workers = int(getattr(_RUNTIME_ARGS, "advanced_kg_source_parallel_workers", 0) or 0)
        use_parallel = len(normalized_entities) > 1 and parallel_workers != 1

        def print_failure(entity_name, error_text):
            print_stage('Advanced KG Execute', level=stage_level + 1)
            if is_standalone:
                print_indented(f"Standalone retrieve failed for '{entity_name}': {error_text}")
            else:
                print_indented(
                    f"Mapped retrieve failed for source '{source_name}' -> '{entity_name}' with relation '{relation_name}': {error_text}"
                )

        if use_parallel:
            parallel_results = None
            try:
                parallel_results = _execute_retrieve_tasks_parallel(
                    normalized_entities,
                    relation_name,
                    source_name,
                    stage_level=stage_level,
                )
            except Exception as exc:
                print_stage('Advanced KG Execute', level=stage_level + 1)
                if is_standalone:
                    print_indented(f"Parallel standalone retrieve failed, fallback to serial: {exc}")
                else:
                    print_indented(
                        f"Parallel mapped retrieve failed for source '{source_name}' with relation '{relation_name}', fallback to serial: {exc}"
                    )

            if parallel_results is not None:
                for item in parallel_results:
                    real_entity = str(item.get("real_entity", '') or '').strip()
                    ordered_logs = str(item.get("logs", '') or '')
                    if ordered_logs:
                        print(ordered_logs, end="" if ordered_logs.endswith("\n") else "\n")

                    if not item.get("ok", False):
                        print_failure(real_entity, item.get('error', 'unknown error'))
                        continue

                    node_result = item.get("result", set())
                    node_contexts = item.get("contexts", [])
                    node_entity_map = item.get("entity_map", {})

                    aggregated_result |= set(node_result or set())
                    aggregated_contexts = merge_context_lists(aggregated_contexts, node_contexts or [])
                    aggregated_entity_map = merge_entity_relation_maps(aggregated_entity_map, node_entity_map or {})

                failed_entities = [
                    str(item.get("real_entity", '') or '').strip()
                    for item in parallel_results
                    if not item.get("ok", False)
                    and str(item.get("real_entity", '') or '').strip()
                ]
                if failed_entities and parallel_backend == "process":
                    print_stage('Advanced KG Execute', level=stage_level + 1)
                    if is_standalone:
                        print_indented(
                            f"Process pool had {len(failed_entities)} failed standalone tasks, retrying serially"
                        )
                    else:
                        print_indented(
                            f"Process pool had {len(failed_entities)} failed tasks, retrying those entities serially"
                        )
                    for real_entity in failed_entities:
                        try:
                            node_result, node_contexts, node_entity_map = retrieve_with_context(
                                real_entity,
                                relation_name,
                            )
                        except Exception as exc:
                            print_failure(real_entity, exc)
                            continue

                        aggregated_result |= set(node_result or set())
                        aggregated_contexts = merge_context_lists(aggregated_contexts, node_contexts or [])
                        aggregated_entity_map = merge_entity_relation_maps(aggregated_entity_map, node_entity_map or {})

                return aggregated_result, aggregated_contexts, aggregated_entity_map

        for real_entity in normalized_entities:
            try:
                node_result, node_contexts, node_entity_map = retrieve_with_context(
                    real_entity,
                    relation_name,
                )
            except Exception as exc:
                print_failure(real_entity, exc)
                continue

            aggregated_result |= set(node_result or set())
            aggregated_contexts = merge_context_lists(aggregated_contexts, node_contexts or [])
            aggregated_entity_map = merge_entity_relation_maps(aggregated_entity_map, node_entity_map or {})

        return aggregated_result, aggregated_contexts, aggregated_entity_map

    def execute_source_node(plan_node):
        if plan_node.type == 'ATTRIBUTE':
            source_name = str(getattr(plan_node, 'entity', '') or '').strip()
            relation_name = str(getattr(plan_node, 'relation', '') or '').strip()
            mapped_entities = planned_source_entity_map.get(source_name, [])

            if not mapped_entities:
                print_stage('Advanced KG Execute', level=stage_level + 1)
                print_indented(f"No mapped entities for source '{source_name}', skip attribute node")
                return set(), [], {}

            return run_retrieve_with_optional_parallel(
                mapped_entities,
                relation_name,
                source_name,
                is_standalone=False,
            )

        if plan_node.type == 'INTERSECTION':
            left_result, left_contexts, left_map = execute_source_node(plan_node.left)
            right_result, right_contexts, right_map = execute_source_node(plan_node.right)
            result = set(left_result) & set(right_result)
            contexts = merge_context_lists(left_contexts, right_contexts)

            merged_map = merge_entity_relation_maps(left_map, right_map)
            merged_map = {
                qid: relation_contexts
                for qid, relation_contexts in merged_map.items()
                if any(str(qid) == str(item[0]) for item in result)
            }
            return result, contexts, merged_map

        if plan_node.type == 'UNION':
            left_result, left_contexts, left_map = execute_source_node(plan_node.left)
            right_result, right_contexts, right_map = execute_source_node(plan_node.right)
            result = set(left_result) | set(right_result)
            contexts = merge_context_lists(left_contexts, right_contexts)
            merged_map = merge_entity_relation_maps(left_map, right_map)
            return result, contexts, merged_map

        raise ValueError(f"Unsupported plan node type: {plan_node.type}")

    plan_result, plan_relation_contexts, plan_entity_relation_map = execute_source_node(query_plan)

    question_result = set()
    question_contexts = []
    question_entity_relation_map = {}
    standalone_entities = []
    seen_standalone_entity_keys = set()
    for entity_name in question_entities + unplanned_source_entities:
        entity_text = str(entity_name or '').strip()
        entity_key = _normalize_entity_key(entity_text)
        if not entity_text or not entity_key or entity_key in seen_standalone_entity_keys:
            continue
        seen_standalone_entity_keys.add(entity_key)
        standalone_entities.append(entity_text)

    print_indented(
        f"standalone retrieve entities after dedup={len(standalone_entities)}"
    )

    question_result, question_contexts, question_entity_relation_map = run_retrieve_with_optional_parallel(
        standalone_entities,
        relation_name=standalone_relation_query,
        source_name='[STANDALONE]',
        is_standalone=True,
    )

    merged_result = set(plan_result) | set(question_result)
    merged_contexts = merge_context_lists(plan_relation_contexts, question_contexts)
    merged_entity_relation_map = merge_entity_relation_maps(plan_entity_relation_map, question_entity_relation_map)

    return merged_result, merged_contexts, merged_entity_relation_map


def _split_top_level_args(arg_text):
    args_list = []
    current = []
    depth = 0

    for ch in str(arg_text):
        if ch == '(':
            depth += 1
            current.append(ch)
        elif ch == ')':
            depth -= 1
            current.append(ch)
        elif ch == ',' and depth == 0:
            args_list.append(''.join(current).strip())
            current = []
        else:
            current.append(ch)

    if current:
        args_list.append(''.join(current).strip())
    return args_list


def _fold_nary_plan(operation, parsed_args):
    if len(parsed_args) < 2:
        raise ValueError(f"{operation} expects at least 2 args, got {len(parsed_args)}")

    folded_plan = parsed_args[0]
    for next_plan in parsed_args[1:]:
        folded_plan = QueryPlan(type=operation, left=folded_plan, right=next_plan)
    return folded_plan


def parse_query_plan(plan_text):
    expression = str(plan_text or "").strip()
    match = re.match(r"^([A-Z_]+)\((.*)\)$", expression)
    if not match:
        raise ValueError(f"Invalid plan expression: {expression}")

    operation = match.group(1).strip().upper()
    inner = match.group(2).strip()

    if operation == "ATTRIBUTE":
        attribute_args = _split_top_level_args(inner)
        if len(attribute_args) != 2:
            raise ValueError(f"ATTRIBUTE expects 2 args, got {len(attribute_args)}: {inner}")
        entity = attribute_args[0].strip().strip('"\'')
        relation = attribute_args[1].strip().strip('"\'')
        return QueryPlan(type="ATTRIBUTE", entity=entity, relation=relation)

    if operation in {"INTERSECTION", "UNION"}:
        nary_args = _split_top_level_args(inner)
        if len(nary_args) < 2:
            raise ValueError(f"{operation} expects at least 2 args, got {len(nary_args)}: {inner}")
        parsed_args = [parse_query_plan(item) for item in nary_args]
        return _fold_nary_plan(operation, parsed_args)

    raise ValueError(f"Unsupported operation in plan: {operation}")


def _extract_plan_text_from_response(planner_response):
    response_text = str(planner_response or "").strip()
    if not response_text:
        return ""

    try:
        parsed_json = json.loads(response_text)
        if isinstance(parsed_json, dict) and parsed_json.get("plan"):
            return str(parsed_json.get("plan", "")).strip()
    except Exception:
        pass

    json_like_matches = re.findall(r"\{[\s\S]*?\}", response_text)
    for json_like_text in json_like_matches:
        try:
            parsed_json = json.loads(json_like_text)
        except Exception:
            continue
        if isinstance(parsed_json, dict) and parsed_json.get("plan"):
            return str(parsed_json.get("plan", "")).strip()

    for line in response_text.splitlines():
        line_text = line.strip()
        if line_text.startswith(("INTERSECTION(", "UNION(", "ATTRIBUTE(")):
            return line_text

    return response_text


def build_query_plan(question, topic_entity, args, stage_level=2, cache_index_topic_entity=None):
    runtime_index_source = cache_index_topic_entity if cache_index_topic_entity is not None else topic_entity
    _set_runtime_entity_index(runtime_index_source)

    entity_names = []
    for _, entity_name in dict(topic_entity or {}).items():
        entity_name_text = str(entity_name or "").strip()
        if entity_name_text:
            entity_names.append(entity_name_text)

    # query_entity_relation_judge contains literal JSON braces in examples;
    # use direct placeholder replacement to avoid str.format KeyError.
    prompt = str(query_entity_relation_judge)
    prompt = prompt.replace("{question}", str(question or "").strip())
    prompt = prompt.replace("{entities}", json.dumps(entity_names, ensure_ascii=False))
    planner_response = run_llm(prompt, 0, 512, args.opeani_api_keys, args.LLM_type, runtime_args=args)
    plan_text = _extract_plan_text_from_response(planner_response)
    if not plan_text:
        raise ValueError("Planner response does not contain a valid `plan` field.")

    parsed_plan = parse_query_plan(plan_text)
    print_stage('Advanced KG Query Planning', level=stage_level)
    print_indented(f"Parsed plan: {plan_text}")
    return parsed_plan, plan_text, planner_response
