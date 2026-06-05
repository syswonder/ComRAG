import argparse
import concurrent.futures
import multiprocessing as mp
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from client import *
from utils import *
from search import *
import urllib3
import torch
from wiki_func import *
from comrag_helpers import (
    _collect_topic_doc_task,
    build_default_data_point,
    build_source_entity_map_from_merged,
    configure_runtime as configure_helper_runtime,
    dedupe_topic_entity_by_name_keep_first,
    filter_valid_topic_entity,
    is_non_answer_response,
    merge_topic_entity,
    normalize_answer_text,
    normalize_title_key,
    rank_topic_entity_with_question,
    replace_sub_question_answers,
    run_subquestion_self_consistency_vote,
    select_topic_entities_by_source_group,
    should_abort_subquestion_pipeline,
    slice_topic_entity_topk,
)
from advanced_kg_planner import (
    build_query_plan,
    build_source_topic_entity_for_planning,
    configure_runtime,
    execute_query_plan_with_source_mapping,
)
global_start_time = time.perf_counter()
stage_2_time = 0

parser = argparse.ArgumentParser()

parser.add_argument("--dataset", type=str,
                    default="hotpot_e", help="choose the dataset.")
parser.add_argument("--samples", type=int,
                    default=2000, help="choose the number of samples.")
parser.add_argument("--start", type=int,
                    default=0, help="choose the start number of samples.")
parser.add_argument("--end", type=int,
                    default=-1, help="choose the end number of samples (exclusive). Use -1 to keep the original samples limit.")
parser.add_argument("--max_length", type=int, help="the max length of LLMs output.")
parser.add_argument("--temperature_exploration", type=float,
                    default=0, help="the temperature in exploration stage.")
parser.add_argument("--temperature_reasoning", type=float,
                    default=0, help="the temperature in reasoning stage.")
parser.add_argument("--width", type=int,
                    default=3, help="choose the search width of ComRAG.")
parser.add_argument("--depth", type=int,
                    default=3, help="choose the search depth of ComRAG.")
parser.add_argument("--remove_unnecessary_rel", type=str2bool,
                    default=True, help="whether removing unnecessary relations.")
parser.add_argument("--LLM_type", type=str,
                    default='gpt-3.5-turbo', help="base LLM model.")
parser.add_argument("--LLM_type_rp", type=str,
                    default="gpt-3.5-turbo", help="base LLM model.")
parser.add_argument("--opeani_api_keys", type=str,
                    default='<your_api_key>',
                    help="if the LLM_type is gpt-3.5-turbo or gpt-4, you need add your own openai api keys.")
parser.add_argument("--openai_base_url", type=str,
                    default="https://api.openai.com/v1",
                    help="OpenAI-compatible base URL for general requests.")
parser.add_argument("--openai_proxy", type=str,
                    default="",
                    help="HTTP proxy for OpenAI-compatible requests. Use empty string to disable.")
parser.add_argument("--llama_base_url", type=str,
                    default="http://localhost:7788/v1",
                    help="Base URL for local llama-compatible endpoint.")
parser.add_argument("--wiki_http_proxy", type=str,
                    default="",
                    help="HTTP proxy for Wikipedia page requests. Use empty string to disable.")
parser.add_argument("--addr_list", type=str,
                    default="server_urls.txt", help="The address of the Wikidata service.")
parser.add_argument("--embedding_model_name", type=str, default="bge-bi")
parser.add_argument("--relation_prune", type=str2bool, default=True, help="whether to prune the relation")
parser.add_argument("--relation_prune_combination", type=str2bool, default=True,
                    help="whether to combine the relation prune")
parser.add_argument("--num_sents_for_reasoning", type=int, default=10)
parser.add_argument("--topic_prune", type=str2bool, default=True)
parser.add_argument("--advanced_topic_prune", type=str2bool, default=False,
                    help="whether to use advanced topic prune prompt with enriched entity description/aliases")
parser.add_argument("--gpt_only", type=str2bool, default=False)
parser.add_argument("--self_consistency", type=str2bool, default=True)
parser.add_argument("--self_consistency_threshold", type=float, default=0.8)
parser.add_argument("--clue_query", type=str2bool, default=True)
parser.add_argument("--advanced_wiki_search", type=str2bool, default=False,
                    help="whether to expand candidate docs via Wikipedia Special:Search")
parser.add_argument("--advanced_wiki_search_topk", type=int, default=3,
                    help="max number of additional page titles fetched from Special:Search")
parser.add_argument("--advanced_wiki_search_timeout", type=int, default=30,
                    help="request timeout in seconds for Special:Search")
parser.add_argument("--advanced_local_search", type=str2bool, default=True,
                    help="whether to use local wiki text returned by get_wikipedia")
parser.add_argument("--advanced_entity_find", type=str2bool, default=False,
                    help="whether to expand topic entities using FAISS vector search")
parser.add_argument("--advanced_entity_find_topk", type=int, default=3,
                    help="max number of additional entities fetched from FAISS vector search")
parser.add_argument("--advanced_entity_bm25_direct_topk", type=int, default=3,
                    help="max number of BM25-recalled entities per query directly merged into downstream topic entities")
parser.add_argument("--advanced_entity_question_prune", type=str2bool, default=True,
                    help="whether to prune topic entities by question-aware biencoder ranking")
parser.add_argument("--advanced_entity_question_topk", type=int, default=10,
                    help="max entity candidates kept per relation after biencoder question-entity scoring")
parser.add_argument("--advanced_kg_search", type=str2bool, default=False,
                    help="whether to enable LLM query planning and execute the parsed logical plan")
parser.add_argument("--advanced_kg_relation_selector", type=str, default="bge_topk",
                    help="relation selector module for advanced KG retrieve: bge_topk | llm_prune_all")
parser.add_argument("--advanced_kg_relation_topk", type=int, default=3,
                    help="top-k relations kept by advanced KG relation selector")
parser.add_argument("--advanced_kg_source_parallel_workers", type=int, default=16,
                    help="max worker count for mapped source-entity retrieval in advanced KG execution")
parser.add_argument("--advanced_kg_source_parallel_backend", type=str, default="process",
                    choices=["thread", "process"],
                    help="parallel backend for mapped source-entity retrieval: thread | process")
parser.add_argument("--source_entity_group_top1", type=str2bool, default=False,
                    help="whether to keep only one entity per non-question source group based on paragraph relevance score")
parser.add_argument("--verbose", type=str2bool, default=True,
                    help="whether to print detailed logs")
parser.add_argument("--detailed_output", type=str2bool, default=False,
                    help="whether to print full lists without truncation")
parser.add_argument("--advanced_retrieval", type=str2bool, default=False,
                    help="whether to use advanced retrieval techniques")
parser.add_argument("--topic_docs_workers", type=int, default=16,
                    help="process count for topic document collection; set <=1 to disable multiprocessing")
parser.add_argument(
    'sliding_window',
    type=sliding_window_type,
    help='Specify sliding window size and step size as two integers separated by a comma, e.g., 3,2',
    nargs='?',
    default=(1, 1)
)

args = parser.parse_args()
parser.add_argument("--output", type=str, default='{}_self_consistency'.format(args.dataset))
args = parser.parse_args()

# Fixed runtime knobs (not exposed as CLI arguments).
args.crossencoder_batch_size = 32
args.crossencoder_min_batch_size = 1
args.reranker_use_fp16 = False

set_verbose(args.verbose)
set_detailed_output(args.detailed_output)
datas, question_string = prepare_dataset(args.dataset)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
print(f"Available GPU IDs: {os.environ['CUDA_VISIBLE_DEVICES']}")

def load_with_temp_proxy(proxy_value, load_func):
    proxy_value = str(proxy_value or "").strip()
    if not proxy_value:
        return load_func()

    proxy_env_names = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")
    previous_env = {name: os.environ.get(name) for name in proxy_env_names}
    try:
        for env_name in proxy_env_names:
            os.environ[env_name] = proxy_value
        return load_func()
    finally:
        for env_name, previous_value in previous_env.items():
            if previous_value is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = previous_value

if args.embedding_model_name not in ("bge-bi", "mpnet", "e5", "minilm", "bge-ce"):
    raise ValueError(f"Unsupported embedding model for model-server mode: {args.embedding_model_name}")

print(f"model-server mode enabled, skip local embedding model load: {args.embedding_model_name}")
set_bge_reranker(None)

start = max(0, args.start)
samples_length = min(args.samples, len(datas))
end = samples_length if args.end < 0 else min(args.end, len(datas))
if end < start:
    raise ValueError(f"--end must be greater than or equal to --start, got start={start}, end={end}")

print("Start Running ComRAG on %s dataset." % args.dataset)

print('Dataset length: ' + str(len(datas)))

print('Test samples range: [{}, {})'.format(start, end))
print('Test samples length: ' + str(end - start))

# wiki_client
with open(args.addr_list, "r") as f:
    server_addr = f.readlines()
    server_addr = server_addr[0].strip()
    print(f"Server address: {server_addr}")
wiki_client = MultiServerWikidataQueryClient(server_addr, wiki_http_proxy=args.wiki_http_proxy)
wiki_client.test_connections()
set_model_service_client(getattr(wiki_client, 'client', wiki_client))
configure_runtime(wiki_client, args)
configure_helper_runtime(wiki_client, args)


def advance_entity_find(question, topic_entity, stage_level=2):
    base_topic_entity = filter_valid_topic_entity(topic_entity)
    if not args.advanced_entity_find:
        return base_topic_entity

    query_text = question.strip()
    top_n = int(args.advanced_entity_find_topk)
    if not query_text or top_n <= 0:
        return base_topic_entity

    try:
        recalled_topic_entity = wiki_client.query_all(
            "get_entity_using_vector_search",
            query_text,
            top_n,
        )
    except Exception as exc:
        print_stage('Advance Entity Find', level=stage_level)
        print_indented(f"FAISS recall failed: {exc}")
        return base_topic_entity

    recalled_topic_entity = filter_valid_topic_entity(recalled_topic_entity)
    print_stage('Advance Entity Find', level=stage_level)
    print_indented("Recalled topic entities:")
    print_topic_entity_dict(recalled_topic_entity)
    return recalled_topic_entity


def advance_entity_find_by_bm25(question, topic_entity, stage_level=2):
    base_topic_entity = topic_entity
    direct_topic_entity = {}
    if not args.advanced_entity_find:
        return base_topic_entity, {}, {}

    top_n = int(getattr(args, "advanced_entity_find_topk", 3) or 3)
    direct_top_k = int(getattr(args, "advanced_entity_bm25_direct_topk", 3))
    if top_n <= 0:
        return {}, {}, {}
    if direct_top_k < 0:
        direct_top_k = 0

    merged_recalled_topic_entity = {}
    bm25_entity_sources = {}

    def register_entity_sources(recalled_topic_entity, source_tag):
        normalized_topic_entity = filter_valid_topic_entity(recalled_topic_entity)
        for qid, entity_name in normalized_topic_entity.items():
            source_record = bm25_entity_sources.setdefault(qid, {
                'name': str(entity_name or '').strip(),
                'sources': [],
            })

            if not source_record.get('name'):
                source_record['name'] = str(entity_name or '').strip()

            if source_tag not in source_record['sources']:
                source_record['sources'].append(source_tag)

        return normalized_topic_entity

    question_query_text = str(question or "").strip()
    if question_query_text:
        try:
            question_recalled_topic_entity = wiki_client.query_all(
                "get_entity_using_BM25_search",
                question_query_text,
                top_n,
            )
            question_recalled_topic_entity = register_entity_sources(
                question_recalled_topic_entity,
                source_tag='[QUESTION]',
            )
            if direct_top_k > 0:
                direct_topic_entity = merge_topic_entity(
                    direct_topic_entity,
                    slice_topic_entity_topk(question_recalled_topic_entity, top_k=direct_top_k),
                )
            merged_recalled_topic_entity = merge_topic_entity(
                merged_recalled_topic_entity,
                question_recalled_topic_entity,
            )
        except Exception as exc:
            print_stage('Advance Entity Find BM25', level=stage_level)
            print_indented(f"BM25 question recall failed for '{question_query_text}': {exc}")

    for _, entity_label in base_topic_entity.items():
        query_text = str(entity_label or "").strip()
        if not query_text:
            continue
        source_tag = f"{query_text}"
        try:
            recalled_topic_entity = wiki_client.query_all(
                "get_entity_using_BM25_search",
                query_text,
                top_n,
            )
            recalled_topic_entity = register_entity_sources(
                recalled_topic_entity,
                source_tag=source_tag,
            )
        except Exception as exc:
            print_stage('Advance Entity Find BM25', level=stage_level)
            print_indented(f"BM25 recall failed for '{query_text}': {exc}")
            continue
        if direct_top_k > 0:
            direct_topic_entity = merge_topic_entity(
                direct_topic_entity,
                slice_topic_entity_topk(recalled_topic_entity, top_k=direct_top_k),
            )
        merged_recalled_topic_entity = merge_topic_entity(
            merged_recalled_topic_entity,
            recalled_topic_entity,
        )

    direct_topic_entity = filter_valid_topic_entity(direct_topic_entity)
    merged_recalled_topic_entity = filter_valid_topic_entity(merged_recalled_topic_entity)
    print_stage('Advance Entity Find BM25', level=stage_level)
    print_indented(
        f"Expanded from question + {len(base_topic_entity)} seed labels to {len(merged_recalled_topic_entity)} BM25 candidates"
    )

    bm25_entity_source_map = {}
    for _, source_record in bm25_entity_sources.items():
        entity_name = str(source_record.get('name', '') or '').strip()
        if not entity_name:
            continue

        existing_sources = bm25_entity_source_map.setdefault(entity_name, [])
        for source_name in source_record.get('sources', []) or []:
            if source_name not in existing_sources:
                existing_sources.append(source_name)

    if merged_recalled_topic_entity:
        print_indented("BM25 candidate sources:")
        for idx, entity_name in enumerate(merged_recalled_topic_entity.values(), start=1):
            source_names = bm25_entity_source_map.get(str(entity_name or '').strip(), []) or ['[UNKNOWN]']
            print_indented(
                f"[{idx}] {entity_name} | sources: {', '.join(source_names)}",
                offset=1,
            )

    print_topic_entity_dict(merged_recalled_topic_entity)

    print_indented(f"Top {direct_top_k} BM25 candidates directly merged downstream:")
    print_topic_entity_dict(direct_topic_entity)

    return merged_recalled_topic_entity, direct_topic_entity, bm25_entity_source_map


def get_topic_entity_for_question(question, data, stage_level=2):
    prompt = kg_style_entity_extraction_RAG.format(question=question)
    response = run_llm(prompt, 0, 512, args.opeani_api_keys, args.LLM_type, runtime_args=args)
    topic_entity = extract_entity_from_response(response, wiki_client)
    print_stage('Topic Entity Extraction', level=stage_level)
    print_topic_entity(topic_entity)

    filtered_topic_entity = filter_valid_topic_entity(topic_entity)
    if filtered_topic_entity:
        return filtered_topic_entity

    fallback_topic_entity = data.get('qid_topic_entity') or data.get('entities') or {}
    return filter_valid_topic_entity(fallback_topic_entity)

    if 'qid_topic_entity' in data:
        return data['qid_topic_entity']
    return data.get('entities', {})


def get_entity_for_question(question, data, stage_level=2):
    prompt = llm_entity_extract.format(question=question)
    response = run_llm(prompt, 0, 512, args.opeani_api_keys, args.LLM_type, runtime_args=args)
    topic_entity = extract_entity_from_response(response, wiki_client)
    print_stage('Entity Extraction', level=stage_level)
    print_topic_entity(topic_entity)

    if topic_entity:
        return topic_entity
    else:
        return {}

    return {}


def solve_sub_questions(
    data,
    ground_truth,
    original_question,
):
    sub_questions = data.get('sub_questions') or []
    if not sub_questions:
        return None

    previous_answers = []
    pipeline_search_entity_list = []
    pipeline_related_sentences = []
    pipeline_cluster_chain_of_entities = []
    final_answer = ''
    final_end_mode = 'sub_question_pipeline'
    final_remark = ''
    history_question = ''
    for sub_question_index, sub_question_template in enumerate(sub_questions, start=1):
        print_stage(f"Sub-question {sub_question_index}/{len(sub_questions)}", level=2)
        current_question = replace_sub_question_answers(sub_question_template, previous_answers)
        print_indented(f"Sub-question: {current_question}")

        abort_flag = False
        merged_topic_entity = {}

        ######## Self-consistency check on sub-question answers before proceeding to downstream pipeline #######
        answer, top_frequency, candidate_answers, sub_question_direct_judge_yes_count = run_subquestion_self_consistency_vote(
            current_question,
            history_question,
            original_question,
            args,
            vote_rounds=10,
        )

        if candidate_answers:
            if top_frequency == len(candidate_answers) and sub_question_direct_judge_yes_count == 1:
            # if top_frequency == 10:
                print_indented(
                    f"Self-consistency vote reached {top_frequency}/{len(candidate_answers)}, all answers are the same and judged YES by sub_question_direct_judge: '{answer}'. Skipping downstream pipeline."
                )
                answer = answer
                search_entity_list = []
                total_related_senteces = []
                cluster_chain_of_entities = []
                end_mode = 'gpt self-consistency'
                remark = f"sub question self-consistency score reached threshold; skipped downstream pipeline"
                abort_flag = True
            else:
                print_indented(
                    f"Self-consistency vote did not reach threshold: top answer '{answer}' frequency {top_frequency}/{len(candidate_answers)}. judged YES: {sub_question_direct_judge_yes_count}/1"
                )
        else:
            print_indented("No valid candidate answers generated for self-consistency vote.")
        ######### End-to-end self-consistency check before any retrieval or reasoning, to allow early exit for questions that can be directly answered by LLM with high confidence. This can save time for questions that don't require complex reasoning or retrieval. The check is based on the consistency of answers generated from multiple runs of the LLM with the same question. If the same answer is generated consistently above a certain threshold, we can be more confident in that answer and skip the rest of the pipeline. #########


        if not abort_flag:
            # current_topic_entity = get_topic_entity_for_question(current_question, data, stage_level=2)
            current_topic_entity = get_entity_for_question(current_question, data, stage_level=2)   
            advance_topic_entity, direct_topic_entity, bm25_entity_source_map = advance_entity_find_by_bm25(
                current_question,
                current_topic_entity,
                stage_level=2,
            )
            # advance_topic_entity = advance_entity_find(
            #     current_question,
            #     current_topic_entity,
            #     stage_level=2,
            # )
            advance_topic_entity = rank_topic_entity_with_question(
                current_question,
                advance_topic_entity,
                stage_level=2,
            )

            current_topic_entity = merge_topic_entity(current_topic_entity, direct_topic_entity)
            merged_topic_entity = merge_topic_entity(current_topic_entity, advance_topic_entity)
            merged_topic_entity = dedupe_topic_entity_by_name_keep_first(merged_topic_entity)
            merged_source_entity_map = build_source_entity_map_from_merged(
                merged_topic_entity,
                bm25_entity_source_map,
                stage_level=2,
            )
            # current_topic_entity = refresh_topic_entity_labels_by_qid(
            #     current_topic_entity,
            #     stage_level=2,
            # )

            answer, search_entity_list, total_related_senteces, cluster_chain_of_entities, end_mode, remark = main_wiki_new(
                history_question,
                current_question,
                merged_topic_entity,
                merged_source_entity_map,
                ground_truth if sub_question_index == len(sub_questions) else '',
                build_default_data_point(),
                stage_level=3,
                parent_problem=original_question,
            )

        answer_text = normalize_answer_text(answer)
        previous_answers.append(answer_text)
        print_indented(f"Sub-question {sub_question_index} answer: {answer_text}")

        history_question = history_question + "Question: " + current_question + " Answer: " + answer_text + " "
        pipeline_search_entity_list.append({
            'sub_question_index': sub_question_index,
            'sub_question': current_question,
            'topic_entity': merged_topic_entity,
            'answer': answer_text,
            'raw_answer': answer,
            'search_entity_list': search_entity_list,
        })
        pipeline_related_sentences.append({
            'sub_question_index': sub_question_index,
            'sub_question': current_question,
            'sentences': total_related_senteces,
        })
        pipeline_cluster_chain_of_entities.append({
            'sub_question_index': sub_question_index,
            'sub_question': current_question,
            'cluster_chain_of_entities': cluster_chain_of_entities,
        })

        final_answer = answer_text
        final_end_mode = f"sub_question_pipeline::{end_mode}"
        final_remark = remark

        if should_abort_subquestion_pipeline(end_mode, remark, answer_text):
            print_stage('Sub-question Pipeline Fallback', level=2)
            print_indented(
                f"Sub-question {sub_question_index} failed after depth search + direct LLM fallback."
            )
            print_indented("Abort remaining sub-questions and fallback to the original global question.")

            global_answer_raw = generate_only_with_gpt(original_question, args)
            global_answer = normalize_answer_text(global_answer_raw)
            if not global_answer:
                global_answer = str(global_answer_raw or '').strip()

            fallback_remark = (
                f"sub-question {sub_question_index} failed after depth exhaustion; "
                "aborted pipeline and answered with global-question fallback"
            )
            if is_non_answer_response(global_answer):
                fallback_remark += '; global fallback also appears unresolved'

            return (
                global_answer,
                pipeline_search_entity_list,
                pipeline_related_sentences,
                pipeline_cluster_chain_of_entities,
                'sub_question_pipeline::global_question_fallback',
                fallback_remark,
            )

    final_remark = f"resolved {len(sub_questions)} sub_questions; final step: {final_remark}"
    return (
        final_answer,
        pipeline_search_entity_list,
        pipeline_related_sentences,
        pipeline_cluster_chain_of_entities,
        final_end_mode,
        final_remark,
    )



def main_wiki_new(history_question, original_question, topic_entity, entity_source_map, ground_truth, data_point, stage_level=2, parent_problem=''):
    global stage_2_time
    clue = ''
    question = original_question
    print_stage('Question', level=stage_level)
    print_indented('Question: ' + question)
    print_topic_entity(topic_entity)
    cluster_chain_of_entities = []
    search_entity_list = []
    Total_Related_Senteces = []
    processed_question = ""
    if history_question:
        processed_question = history_question + "\nQuestion: " + original_question
        clue = history_question
    else:
        processed_question = original_question

    entity_paragraph_cache = {}
    topic_entity, entity_source_map, entity_paragraph_cache = select_topic_entities_by_source_group(
            question,
            topic_entity,
            entity_source_map,
            stage_level=stage_level,
    )

    if len(topic_entity) == 0 or args.gpt_only:
        answer = generate_only_with_gpt(question, args)
        endmode = 'generate_without_explored_paths'
        remark = 'no_topic_entity'
        print_indented(remark)
        return answer, search_entity_list, [], [], endmode, remark

    # print('topic_prune: ', args.topic_prune)
    print_stage('Collect Topic Docs', level=stage_level)
    topic_doc_tasks = []
    for entity_id, entity_name in list(topic_entity.items()):
        topic_doc_tasks.append({
            'entity_id': entity_id,
            'entity_name': entity_name,
            'cached_candidate': entity_paragraph_cache.get(entity_id, {}),
            'processed_question': processed_question,
            'question': question,
        })

    worker_count = int(getattr(args, 'topic_docs_workers', 4) or 4)
    worker_count = max(1, worker_count)
    use_parallel_topic_docs = worker_count > 1 and len(topic_doc_tasks) > 1

    if use_parallel_topic_docs:
        max_workers = min(worker_count, len(topic_doc_tasks))
        print_indented(f"Parallel topic doc collection enabled: workers={max_workers}, entities={len(topic_doc_tasks)}")

        executor_kwargs = {'max_workers': max_workers}
        try:
            executor_kwargs['mp_context'] = mp.get_context('fork')
        except Exception:
            pass

        with concurrent.futures.ProcessPoolExecutor(**executor_kwargs) as executor:
            topic_doc_results = list(executor.map(_collect_topic_doc_task, topic_doc_tasks))
    else:
        topic_doc_results = [_collect_topic_doc_task(task) for task in topic_doc_tasks]

    for result_item in topic_doc_results:
        if not isinstance(result_item, dict) or result_item.get('skip'):
            continue

        logs = str(result_item.get('logs', '') or '')
        if logs:
            print(logs, end='')

        entity_id = str(result_item.get('entity_id', '') or '')
        entity_name = str(result_item.get('entity_name', '') or '')
        resolved_candidate = dict(result_item.get('resolved_candidate', {}) or {'name': entity_name, 'id': entity_id})

        resolved_entity_id = str(resolved_candidate.get('id', entity_id))
        resolved_entity_name = str(resolved_candidate.get('name', entity_name))
        if resolved_entity_id != entity_id or resolved_entity_name != entity_name:
            topic_entity.pop(entity_id, None)
            topic_entity[resolved_entity_id] = resolved_entity_name

        error_text = str(result_item.get('error', '') or '').strip()
        if error_text:
            print_indented(f"Skip entity {entity_id} ({entity_name}) due to worker error: {error_text}", offset=1)

        raw_sorted_sentences = result_item.get('sorted_sentences', []) or []
        if isinstance(raw_sorted_sentences, dict):
            sorted_sentences = [raw_sorted_sentences]
        elif isinstance(raw_sorted_sentences, list):
            sorted_sentences = raw_sorted_sentences
        else:
            sorted_sentences = [raw_sorted_sentences]

        if sorted_sentences:
            sentence_entity_name = str(resolved_candidate.get('name', entity_name) or entity_name).strip()
            sentence_entity_id = str(resolved_candidate.get('id', entity_id) or entity_id).strip()
            for sentence_item in sorted_sentences:
                if isinstance(sentence_item, dict):
                    sentence_text = str(sentence_item.get('text', '') or '').strip()
                    sentence_score = float(sentence_item.get('score', 0.0) or 0.0)
                    if not sentence_text:
                        continue
                    normalized_sentence = {
                        'text': sentence_text,
                        'score': sentence_score,
                    }
                else:
                    sentence_text = str(sentence_item or '').strip()
                    if not sentence_text:
                        continue
                    normalized_sentence = {
                        'text': sentence_text,
                        'score': 0.0,
                    }

                normalized_sentence['entity_name'] = sentence_entity_name
                normalized_sentence['entity_id'] = sentence_entity_id
                Total_Related_Senteces.append(normalized_sentence)

    # Keep initial retrieved sentences globally ranked by relevance score.
    Total_Related_Senteces = sorted(
        Total_Related_Senteces,
        key=lambda item: float(item.get('score', float('-inf'))) if isinstance(item, dict) else float('-inf'),
        reverse=True,
    )

    print_related_sentences(Total_Related_Senteces)
    references = ''
    if len(Total_Related_Senteces) > 0:
        references += "# References \n"
        for s in Total_Related_Senteces[:args.num_sents_for_reasoning]:
            sentence_text = str(s.get("text", "") or '').strip()
            if not sentence_text:
                continue
            sentence_entity = str(s.get('entity_name', '') or '').strip()
            if sentence_entity:
                references += f"Entity: {sentence_entity} \nReferrence: {sentence_text}\n"
            else:
                references += sentence_text + '\n'

    if 'fever' in args.dataset or 'creak' in args.dataset:
        check_prompt = '### Claim:' + question
        if "fever" in args.dataset:
            system_prompt = prompt_reasoning_fever_3shot_2
        else:
            system_prompt = prompt_reasoning_creak_3shot
    else:
        system_prompt = prompt_reasoning_qa_query_clue_2shot
        check_prompt = '\n### Question:\n' + question
        clues_text = str(clue or '').strip() or 'None'
        check_prompt += '\n(Clues):\n' + clues_text
        check_prompt += '\n(Retrieved References):\n' + references
        check_prompt += '\n### Answer:'

    final_prompt = system_prompt + check_prompt
    answer = run_llm(final_prompt, 0, 512, args.opeani_api_keys, args.LLM_type, runtime_args=args)
    result = extract_answer(answer)
    # if if_true(result) or contains_yes_regex(answer):
    if if_true(result):
        return answer, search_entity_list, Total_Related_Senteces, [], 'reasoning stop at initial_topic', 'The initial retrieved sentences already provide sufficient information.'
    new_clue = extract_clue(answer)
    if new_clue and new_clue not in clue:
        print_stage('New Clue', level=stage_level)
        print_indented(new_clue)
        clue = clue + '\n' + new_clue

    if args.topic_prune and len(topic_entity) > 2:
        print_stage('Topic Entity Prune', level=stage_level)
        topic_entity = topic_e_prune(
            question,
            topic_entity,
            args,
            wiki_client=wiki_client,
            use_advanced=bool(getattr(args, "advanced_topic_prune", False)),
        )

        if len(topic_entity) == 0:
            answer = generate_only_with_gpt(question, args)
            endmode = 'generate_without_explored_paths.'
            remark = 'no_topic_entity_tp'
            print_indented(remark)
            return answer, search_entity_list, [], [], endmode, remark
    else:
        print_indented("No topic prune.")
    
    #### Clear related sentences from the previous stage ####
    Total_Related_Senteces.clear()


    #### KG stage ####
    stage_2_start_time = time.perf_counter()

    pre_relations = [''] * len(topic_entity)
    pre_heads = [-1] * len(topic_entity)

    for depth in range(1, args.depth + 1):
        print_stage(f'Depth {depth}', level=stage_level)
        current_entity_relations_list = []
        all_entity_relations = {}

        for index, entity_id in enumerate(topic_entity):
            if entity_id != "[FINISH_ID]":
                if args.relation_prune:
                    if args.relation_prune_combination:
                        retrieve_relations = relation_search(entity_id, topic_entity[entity_id], pre_relations[index],
                                                             pre_heads[index], question, args, wiki_client)
                        all_entity_relations[topic_entity[entity_id]] = retrieve_relations
                    else:
                        retrieve_relations_with_scores = relation_search_prune(entity_id, topic_entity[entity_id],
                                                                               pre_relations[index], pre_heads[index],
                                                                               question, args,
                                                                               wiki_client)
                        for relation in retrieve_relations_with_scores:
                            relation['entity_id'] = entity_id
                            relation['entity_name'] = topic_entity[entity_id]
                        current_entity_relations_list.extend(retrieve_relations_with_scores)
                else:
                    retrieve_relations = relation_search(entity_id, topic_entity[entity_id], pre_relations[index],
                                                         pre_heads[index], question, args, wiki_client)

                    # print(len(retrieve_relations))
                    current_entity_relations_list.extend(retrieve_relations)

        plan_result = set()
        plan_relation_contexts = []
        plan_entity_relation_map = {}
        plan_text = ""
        if args.advanced_kg_search:
            try:
                source_topic_entity = build_source_topic_entity_for_planning(topic_entity, entity_source_map)
                if not source_topic_entity:
                    raise ValueError('No non-question source entities available for advanced KG planning')

                query_plan, plan_text, _ = build_query_plan(
                    question,
                    source_topic_entity,
                    args,
                    stage_level=stage_level + 1,
                    cache_index_topic_entity=topic_entity,
                )
                plan_result, plan_relation_contexts, plan_entity_relation_map = execute_query_plan_with_source_mapping(
                    query_plan,
                    entity_source_map,
                    question,
                    stage_level=stage_level,
                )
                print_stage('Advanced KG Execute', level=stage_level + 1)
                print_indented(f"Executed plan: {plan_text}")
                print_indented(f"Plan result size: {len(plan_result)}")
                print_indented(f"Plan relation contexts: {len(plan_relation_contexts)}")

                if isinstance(plan_result, set):
                    preview_limit = len(plan_result) if args.detailed_output else 20
                    normalized_items = sorted(
                        list(plan_result),
                        key=lambda item: str(item),
                    )
                    print_indented(f"Plan result preview ({min(len(normalized_items), preview_limit)}/{len(normalized_items)}):")
                    for idx, item in enumerate(normalized_items[:preview_limit], start=1):
                        if isinstance(item, tuple) and len(item) >= 2:
                            item_text = f"{item[0]} | {item[1]}"
                        else:
                            item_text = str(item)
                        print_indented(f"[{idx}] {item_text}", offset=1)
                    if len(normalized_items) > preview_limit:
                        print_indented(f"... truncated, enable --detailed_output true to show all {len(normalized_items)} items", offset=1)
                else:
                    print_indented(f"Plan result: {plan_result}")
            except Exception as exc:
                print_stage('Advanced KG Execute', level=stage_level + 1)
                print_indented(f"Skip advanced_kg_search because planning/execution failed: {exc}")

        Indepth_total_candidates = []
        each_relation_right_entityList = []

        if args.advanced_kg_search and isinstance(plan_result, set) and plan_relation_contexts:
            normalized_items = sorted(list(plan_result), key=lambda item: str(item))
            entity_candidates = []
            for item in normalized_items:
                candidate_id = ""
                candidate_name = ""

                if isinstance(item, tuple) and len(item) >= 2:
                    candidate_id = str(item[0] or "").strip()
                    candidate_name = str(item[1] or "").strip()
                elif isinstance(item, dict):
                    candidate_id = str(item.get('id', '') or item.get('qid', '') or "").strip()
                    candidate_name = str(item.get('name', '') or item.get('label', '') or "").strip()

                if not candidate_id:
                    continue
                if not candidate_name:
                    candidate_name = candidate_id

                entity_candidates.append({'id': candidate_id, 'name': candidate_name})

            if entity_candidates and plan_relation_contexts:
                candidate_by_qid = {
                    str(candidate.get('id', '') or '').strip(): candidate
                    for candidate in entity_candidates
                    if str(candidate.get('id', '') or '').strip()
                }

                unique_contexts = []
                seen_context_keys = set()
                for relation_context in plan_relation_contexts:
                    context_key = build_relation_context_key(relation_context)
                    if not context_key or context_key in seen_context_keys:
                        continue
                    seen_context_keys.add(context_key)
                    unique_contexts.append(relation_context)
                current_entity_relations_list = unique_contexts

                relation_to_entity_qids = {}
                for candidate_qid, relation_contexts in dict(plan_entity_relation_map or {}).items():
                    qid_text = str(candidate_qid or '').strip()
                    if not qid_text:
                        continue
                    for relation_context in relation_contexts or []:
                        context_key = build_relation_context_key(relation_context)
                        if not context_key:
                            continue
                        relation_to_entity_qids.setdefault(context_key, set()).add(qid_text)

                for relation_context in current_entity_relations_list:
                    context_key = build_relation_context_key(relation_context)
                    related_qids = relation_to_entity_qids.get(context_key, set())
                    relation_entity_candidates = [
                        candidate_by_qid[qid]
                        for qid in related_qids
                        if qid in candidate_by_qid
                    ]
                    if not relation_entity_candidates:
                        continue

                    Indepth_total_candidates = process_entity_candidates(
                        relation_entity_candidates,
                        relation_context,
                        Indepth_total_candidates,
                        each_relation_right_entityList,
                        apply_name_length_filter=False,
                        processed_question=processed_question,
                        args=args,
                        wiki_client=wiki_client,
                        stage_level=stage_level,
                        defer_fetch=True,
                    )

            global_selected_sentences = []
            global_selected_triplets = []

            # Re-rank candidates by triplet-text relevance to question, then keep top 10.
            # Triplet text template: "{head_entity} has relation {relation} with {tail_entity}."
            if Indepth_total_candidates:
                candidate_triplet_texts = []
                candidate_index_map = []
                for candidate_index, candidate in enumerate(Indepth_total_candidates):
                    triplets = candidate.get('triplets', [])
                    candidate_sentences = []

                    if isinstance(triplets, list):
                        for triplet in triplets:
                            if not isinstance(triplet, dict):
                                continue
                            head_entity = str(triplet.get('head_entity', '') or '').strip()
                            relation_name = str(triplet.get('relation', '') or '').strip()
                            tail_entity = str(triplet.get('tail_entity', '') or '').strip()
                            if not head_entity or not relation_name or not tail_entity:
                                continue
                            candidate_sentences.append(
                                f"{head_entity} has relation {relation_name} with {tail_entity}."
                            )

                    if not candidate_sentences:
                        fallback_head = str(candidate.get('topic_entities', '') or '').strip()
                        fallback_relation = str(candidate.get('relation', '') or '').strip()
                        fallback_tail = str(candidate.get('name', '') or '').strip()
                        if fallback_head and fallback_relation and fallback_tail:
                            candidate_sentences.append(
                                f"{fallback_head} has relation {fallback_relation} with {fallback_tail}."
                            )

                    if not candidate_sentences:
                        continue

                    candidate_triplet_texts.append(' '.join(candidate_sentences))
                    candidate_index_map.append(candidate_index)

                if candidate_triplet_texts:
                    triplet_scores = biencoder_similarity(question, candidate_triplet_texts, args)
                    ranked_candidate_pairs = sorted(
                        zip(candidate_index_map, triplet_scores),
                        key=lambda item: float(item[1]),
                        reverse=True,
                    )
                    top_candidate_pairs = ranked_candidate_pairs[:10]

                    if args.verbose:
                        print_stage('Entity Triplet Rerank', level=stage_level + 1)
                        print_indented(
                            f"Rerank input candidates={len(ranked_candidate_pairs)}, keep_top={len(top_candidate_pairs)}"
                        )
                        rerank_preview_limit = len(ranked_candidate_pairs) if args.detailed_output else min(20, len(ranked_candidate_pairs))
                        for rank_idx, (candidate_index, candidate_score) in enumerate(ranked_candidate_pairs[:rerank_preview_limit], start=1):
                            candidate = Indepth_total_candidates[candidate_index]
                            candidate_name = str(candidate.get('name', '') or '').strip() or 'N/A'
                            candidate_id = str(candidate.get('id', '') or '').strip() or 'N/A'
                            triplet_count = len(candidate.get('triplets', []) or [])
                            print_indented(
                                f"[{rank_idx}] {candidate_name} ({candidate_id}) | score={float(candidate_score):.6f} | triplets={triplet_count}",
                                offset=1,
                            )
                        if len(ranked_candidate_pairs) > rerank_preview_limit:
                            print_indented(
                                f"... truncated, enable --detailed_output true to show all {len(ranked_candidate_pairs)} rerank scores",
                                offset=1,
                            )

                    top_candidates = []
                    selected_sentences_by_candidate = []

                    # Deferred fetch: only pay the wiki-page cost for the top-ranked
                    # candidates that will actually be used downstream.
                    top_candidates_for_fetch = [
                        Indepth_total_candidates[candidate_index]
                        for candidate_index, _ in top_candidate_pairs
                        if not str(Indepth_total_candidates[candidate_index].get('id', '') or '').strip().lower().startswith('[finish]')
                    ]
                    fetch_paragraphs_for_candidates(
                        top_candidates_for_fetch,
                        processed_question,
                        args,
                        wiki_client,
                        stage_level=stage_level + 1,
                    )

                    sentence_tasks = [
                        {
                            'candidate_index': candidate_index,
                            'candidate_score': float(candidate_score),
                            'candidate': Indepth_total_candidates[candidate_index],
                            'question': question,
                            'args': args,
                            'finish_id_prefix': '[finish]',
                        }
                        for candidate_index, candidate_score in top_candidate_pairs
                    ]

                    sentence_workers = int(getattr(args, 'advanced_kg_source_parallel_workers', 8) or 8)
                    sentence_workers = max(1, min(sentence_workers, len(top_candidate_pairs)))

                    if sentence_workers > 1 and len(top_candidate_pairs) > 1:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=sentence_workers) as executor:
                            candidate_sentence_results = list(executor.map(
                                collect_candidate_selected_sentences,
                                sentence_tasks,
                            ))
                    else:
                        candidate_sentence_results = [
                            collect_candidate_selected_sentences(task)
                            for task in sentence_tasks
                        ]

                    for result in candidate_sentence_results:
                        candidate = Indepth_total_candidates[result['candidate_index']]
                        selected_sentences_by_candidate.append({
                            'id': result['id'],
                            'name': result['name'],
                            'selected_sentences': result['selected_sentences'],
                        })
                        candidate['triplet_score'] = result['candidate_score']
                        top_candidates.append(candidate)

                    if args.verbose:
                        print_indented('Selected sentence stats by candidate:', offset=1)
                        sentence_preview_limit = len(candidate_sentence_results) if args.detailed_output else min(20, len(candidate_sentence_results))
                        for idx, result in enumerate(candidate_sentence_results[:sentence_preview_limit], start=1):
                            print_indented(
                                f"[{idx}] {result['name']} ({result['id']}) | triplet_score={result['candidate_score']:.6f} | selected_sentences={len(result['selected_sentences'])}",
                                offset=2,
                            )
                        if len(candidate_sentence_results) > sentence_preview_limit:
                            print_indented(
                                f"... truncated, enable --detailed_output true to show all {len(candidate_sentence_results)} candidates",
                                offset=2,
                            )

                    merged_selected_sentences = []
                    for item in selected_sentences_by_candidate:
                        candidate_id = str(item.get('id', '') or '').strip()
                        candidate_name = str(item.get('name', '') or '').strip()
                        for sentence_item in item.get('selected_sentences', []) or []:
                            sentence_text = str(sentence_item.get('text', '') or '').strip()
                            if not sentence_text:
                                continue
                            merged_selected_sentences.append({
                                'id': candidate_id,
                                'name': candidate_name,
                                'text': sentence_text,
                                'score': float(sentence_item.get('score', 0.0) or 0.0),
                            })

                    merged_selected_sentences.sort(key=lambda x: x['score'], reverse=True)
                    global_top_sentences = merged_selected_sentences[:10]
                    global_selected_sentences = global_top_sentences

                    global_selected_triplet_keys = set()
                    global_selected_triplets = []
                    for candidate in top_candidates:
                        for triplet in candidate.get('triplets', []) or []:
                            if not isinstance(triplet, dict):
                                continue
                            head_entity = str(triplet.get('head_entity', '') or '').strip()
                            relation_name = str(triplet.get('relation', '') or '').strip()
                            tail_entity = str(triplet.get('tail_entity', '') or '').strip()
                            if not head_entity or not relation_name or not tail_entity:
                                continue
                            triplet_key = (head_entity.lower(), relation_name.lower(), tail_entity.lower())
                            if triplet_key in global_selected_triplet_keys:
                                continue
                            global_selected_triplet_keys.add(triplet_key)
                            global_selected_triplets.append({
                                'head_entity': head_entity,
                                'relation': relation_name,
                                'tail_entity': tail_entity,
                            })


            if global_selected_sentences or global_selected_triplets:
                stop, answer, global_prompt, clue = reasoning_with_global_selection(
                    original_question,
                    global_selected_sentences,
                    global_selected_triplets,
                    args,
                    clue,
                )
                if stop:
                    print_stage(f'Answer Found By Global Selection At Depth {depth}', level=stage_level)
                    end_mode = 'global_selection_reasoning stop'
                    remark = "Find answer by global selected triplets/sentences. ComRAG stoped at depth %d." % depth
                    print_indented(remark)

                    stage_2_time += time.perf_counter() - stage_2_start_time
                    return answer, search_entity_list, Total_Related_Senteces, cluster_chain_of_entities, end_mode, remark
        else:
            if args.relation_prune_combination and args.relation_prune:
                current_entity_relations_list.extend(
                    relation_prune_all(all_entity_relations, question, args))

            print_stage('Relation Search', level=stage_level + 1)
            print_indented('Entities: ' + ', '.join(topic_entity))
            print_indented('Total relations: ' + str(len(current_entity_relations_list)))
            print_entity_relations(current_entity_relations_list)

            if depth == 1 and len(current_entity_relations_list) == 0:
                answer = generate_only_with_gpt(question, args)
                remark = 'WiKi Error: cant find relation of first topic_entity. Depth 1 '
                print_indented(f"{remark}: {question}")
                end_mode = 'generate_only_with_gpt'

                return answer, search_entity_list, Total_Related_Senteces, [], end_mode, remark

            for relation in current_entity_relations_list:
                print_stage(f"Search Relation: {relation['entity_name']} -> {relation['relation']}", level=stage_level + 2)
                if relation['head']:
                    entity_candidates = entity_search(relation['entity_id'], relation['relation'], wiki_client, True)
                else:
                    entity_candidates = entity_search(relation['entity_id'], relation['relation'], wiki_client, False)
                Indepth_total_candidates = process_entity_candidates(
                    entity_candidates,
                    relation,
                    Indepth_total_candidates,
                    each_relation_right_entityList,
                    apply_name_length_filter=True,
                    processed_question=processed_question,
                    args=args,
                    wiki_client=wiki_client,
                    stage_level=stage_level,
                )

            if len(Indepth_total_candidates) == 0:
                if depth:
                    answer = generate_only_with_gpt(question, args)
                    remark = 'no entity find in depth{}'.format(depth)
                    end_mode = 'generate_only_with_gpt'
                    print_indented(remark)
                    return answer, search_entity_list, Total_Related_Senteces, [], end_mode, remark

            flag, chain_of_entities, entities_id, pre_relations, pre_heads, sorted_entity_list, Indepth_total_candidates = para_rank_topk(
                question, Indepth_total_candidates, args)

            cluster_chain_of_entities.append(chain_of_entities)

            if flag:
                for entity in sorted_entity_list:
                    s = entity['sentences']
                    Total_Related_Senteces.extend(s)
                Total_Related_Senteces = list({sentence['text']: sentence for sentence in Total_Related_Senteces}.values())
                sents = [s['text'] for s in Total_Related_Senteces]

                if args.advanced_retrieval:
                    scores = s2p_relevance_scores(sents, question, args)
                else:
                    scores = s2p_relevance_scores(sents, question, args)
                    
                Total_Related_Senteces = scores_rank(scores, sents)
                print_related_sentences(Total_Related_Senteces)
                stop, answer, kg_prompt, clue = reasoning(original_question, Indepth_total_candidates, Total_Related_Senteces,
                                                        cluster_chain_of_entities, args, clue)
                if stop:
                    print_stage(f'Answer Found At Depth {depth}', level=stage_level)
                    end_mode = 'reasoning stop'
                    remark = "Find answer. ComRAG stoped at depth %d." % depth
                    print_indented(remark)

                    stage_2_time += time.perf_counter() - stage_2_start_time
                    return answer, search_entity_list, Total_Related_Senteces, cluster_chain_of_entities, end_mode, remark
                else:
                    print_indented(f"Depth {depth} still did not find the answer.")
                    flag_finish, entities_id = if_finish_list(entities_id)

                    if flag_finish:
                        answer = generate_only_with_gpt(question, args)
                        remark = "After entity_find_prune, all entities_id == [FINISH_ID]. No new knowledge added during search depth %d, stop searching." % depth

                        end_mode = 'generate_only_with_gpt'
                        print_indented(remark)

                        stage_2_time += time.perf_counter() - stage_2_start_time
                        return answer, search_entity_list, Total_Related_Senteces, [], end_mode, remark
                    else:
                        topic_entity = {qid: topic for qid, topic in zip(entities_id,
                                                                        [wiki_client.query_all("qid2label", entity).pop()
                                                                        for entity in entities_id])}
                        print_topic_entity_dict(topic_entity)
                        continue
            else:
                remark = 'Last situation topic entity rank list in empty in depth {}, generate_only_with llm.'.format(depth)
                end_mode = 'generate_only_with_gpt'
                print_indented(remark)
                if 'fever' in args.dataset:
                    answer = 'The answer is {NOT ENOUGH INFO}.'
                else:
                    answer = generate_only_with_gpt(question, args)
                stage_2_time += time.perf_counter() - stage_2_start_time
                return answer, search_entity_list, Total_Related_Senteces, [], end_mode, remark

    ### Vote LLM answer when depth search exhausted without finding answer.
    vote_rounds = 10
    candidate_answers = []
    for _ in range(vote_rounds):
        candidate_raw_answer = generate_only_with_gpt(question, args)
        candidate_answer_text = normalize_answer_text(candidate_raw_answer)
        if not candidate_answer_text:
            candidate_answer_text = str(candidate_raw_answer or '').strip()
        candidate_answers.append(candidate_answer_text)

    non_empty_answers = [item for item in candidate_answers if item]
    if non_empty_answers:
        answer_counter = Counter(non_empty_answers)
        top_frequency = max(answer_counter.values())
        top_answers = {item for item, freq in answer_counter.items() if freq == top_frequency}

        answer = ''
        for item in non_empty_answers:
            if item in top_answers:
                answer = item
                break
    else:
        answer = generate_only_with_gpt(question, args)

    remark = 'Last situation.Not into depth. trigger 10-run majority vote fallback'
    end_mode = 'generate_only_with_gpt'
    print_indented(remark)
    stage_2_time += time.perf_counter() - stage_2_start_time
    return answer, search_entity_list, Total_Related_Senteces, [], end_mode, remark

length = end


for i in range(start, end):
    data = datas[i]
    query = data[question_string]

    print_stage(f"Sample {i + 1}/{length}", level=1)
    print_indented(f"Start processing sample {i + 1}/{length}")
    print_indented(f"Dataset index: {i}")
    print_indented(f"Original question: {query}")

    if 'answer' in data:
        ground_truth = data["answer"]
    elif 'answers' in data:
        ground_truth = data["answers"]
    elif 'fever' in args.dataset:
        ground_truth = data['label']
    else:
        ground_truth = ''

    if args.self_consistency:
        data_point = self_consistency(query, data, i, args)
    else:
        data_point = build_default_data_point()

    if args.self_consistency and data_point["cot_sc_score"] >= args.self_consistency_threshold:
        answer = data_point["cot_sc_response"]
        search_entity_list = []
        Total_Related_Senteces = []
        cluster_chain_of_entities = []
        end_mode = 'gpt self-consistency'
        remark = 'self_consistency score reached threshold; skipped downstream pipeline'
        save_2_jsonl_simplier(query, ground_truth, answer, search_entity_list, Total_Related_Senteces,
                              cluster_chain_of_entities, args.dataset, end_mode, remark, args)
        continue

    if data.get('sub_questions'):
        result = solve_sub_questions(data, ground_truth, query)
        answer, search_entity_list, Total_Related_Senteces, cluster_chain_of_entities, end_mode, remark = result
    else:
        # topic_entity = get_topic_entity_for_question(query, data, stage_level=2)
        current_topic_entity = get_entity_for_question(query, data, stage_level=2)   
        advance_topic_entity, direct_topic_entity, bm25_entity_source_map = advance_entity_find_by_bm25(
            query,
            current_topic_entity,
            stage_level=2,
        )
        advance_topic_entity = rank_topic_entity_with_question(
            query,
            advance_topic_entity,
            stage_level=2,
        )
        current_topic_entity = merge_topic_entity(current_topic_entity, direct_topic_entity)
        merged_topic_entity = merge_topic_entity(current_topic_entity, advance_topic_entity)
        merged_topic_entity = dedupe_topic_entity_by_name_keep_first(merged_topic_entity)
        merged_source_entity_map = build_source_entity_map_from_merged(
            merged_topic_entity,
            bm25_entity_source_map,
            stage_level=2,
        )
        history_question = ""
        answer, search_entity_list, Total_Related_Senteces, cluster_chain_of_entities, end_mode, remark = main_wiki_new(
            history_question, query, merged_topic_entity, merged_source_entity_map, ground_truth, data_point, stage_level=2)

    save_2_jsonl_simplier(query, ground_truth, answer, search_entity_list, Total_Related_Senteces,
                          cluster_chain_of_entities, args.dataset, end_mode, remark, args)

total_runtime_seconds = time.perf_counter() - global_start_time
total_runtime_hours = int(total_runtime_seconds // 3600)
total_runtime_minutes = int((total_runtime_seconds % 3600) // 60)
total_runtime_remainder_seconds = int(total_runtime_seconds % 60)
stage_2_time_hours = int(stage_2_time // 3600)
stage_2_time_minutes = int((stage_2_time % 3600) // 60)
stage_2_time_seconds = int(stage_2_time % 60)

print(f"Total runtime: {total_runtime_hours}h {total_runtime_minutes}m {total_runtime_remainder_seconds}s")
print(f"Stage 2 runtime: {stage_2_time_hours}h {stage_2_time_minutes}m {stage_2_time_seconds}s")
