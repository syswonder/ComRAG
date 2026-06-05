import contextlib
import concurrent.futures
import io
import json
import re
from collections import Counter

from search import *
from wiki_func import *
from utils import *
from prompt_list import sub_question_direct_answering, sub_question_direct_judge

ANSWER_PLACEHOLDER_PATTERN = re.compile(r"\{\{Answer\s+(\d+)\}\}", re.IGNORECASE)

_RUNTIME_ARGS = None
_RUNTIME_WIKI_CLIENT = None


def _extract_vote_answer(raw_text):
    response_text = str(raw_text or '').strip()
    if not response_text:
        return ''

    fenced_match = re.search(r"```(?:json|python|text)?\s*([\s\S]*?)\s*```", response_text, re.IGNORECASE)
    if fenced_match:
        response_text = fenced_match.group(1).strip()

    candidate_payloads = [response_text]
    object_match = re.search(r"(\{[\s\S]*\})", response_text)
    if object_match:
        candidate_payloads.append(object_match.group(1).strip())

    for payload in candidate_payloads:
        try:
            parsed = json.loads(payload)
        except Exception:
            continue
        if isinstance(parsed, dict):
            answer_text = str(parsed.get('answer', '') or '').strip()
            if answer_text:
                return answer_text

    return response_text


def _extract_judge_entailment(raw_text):
    import json, re

    text = str(raw_text or "").strip()
    if not text:
        return None

    # 1. Remove code blocks
    fenced = re.search(r"```.*?\n([\s\S]*?)```", text)
    if fenced:
        text = fenced.group(1).strip()

    # 2. Find JSON (non-greedy)
    matches = re.findall(r"\{.*?\}", text, re.DOTALL)

    for m in matches:
        try:
            obj = json.loads(m)
            if isinstance(obj, dict):
                val = str(obj.get("entailment", "")).upper()
                if val == "YES":
                    return True
                if val == "NO":
                    return False
        except:
            continue

    # 3. Fallback parser
    upper = text.upper()
    if re.search(r'\bYES\b', upper):
        return True
    if re.search(r'\bNO\b', upper):
        return False

    return None


def _normalize_vote_answer_key(answer_text):
    normalized = str(answer_text or "").strip()
    if not normalized:
        return ""

    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = normalized.strip("\"'`“”‘’")
    normalized = re.sub(r"[\s\.,;:!?]+$", "", normalized)
    return normalized.lower()


def run_subquestion_self_consistency_vote(question, history_question, parent_problem, args, vote_rounds=10):
    if 'fever' in args.dataset:
        vote_prompt = fever_s1_prompt_demonstration_6_shot + question + "\nAnswer:"
        use_json_direct_answering = False
    elif "creak" in args.dataset:
        vote_prompt = vanilla_prompt_fact_check_3shot + question + "\nAnswer:"
        use_json_direct_answering = False
    else:
        vote_prompt = str(sub_question_direct_answering)
        vote_prompt = vote_prompt.replace("{parent_problem}", str(parent_problem or question).strip())
        vote_prompt = vote_prompt.replace("{previous_steps}", str(history_question or "None").strip())
        vote_prompt = vote_prompt.replace("{current_question}", str(question or '').strip())
        use_json_direct_answering = True

    vote_response = run_llm(
        vote_prompt,
        0.7,
        args.max_length,
        args.opeani_api_keys,
        args.LLM_type,
        n=vote_rounds,
        runtime_args=args,
    )

    candidate_answers = []
    for choice in getattr(vote_response, 'choices', []) or []:
        choice_message = getattr(choice, 'message', None)
        candidate_raw_answer = getattr(choice_message, 'content', '') if choice_message is not None else ''
        candidate_text_for_vote = candidate_raw_answer
        if use_json_direct_answering:
            candidate_text_for_vote = _extract_vote_answer(candidate_raw_answer)
        candidate_answer_text = normalize_answer_text(candidate_text_for_vote)
        if not candidate_answer_text:
            candidate_answer_text = str(candidate_text_for_vote or '').strip()
        if candidate_answer_text:
            candidate_answers.append(candidate_answer_text)

    if not candidate_answers:
        return '', 0, [], 0

    vote_key_counts = Counter()
    representative_answer_by_key = {}
    candidate_vote_keys = []
    for answer_text in candidate_answers:
        vote_key = _normalize_vote_answer_key(answer_text)
        if not vote_key:
            vote_key = answer_text
        candidate_vote_keys.append(vote_key)
        vote_key_counts[vote_key] += 1
        if vote_key not in representative_answer_by_key:
            representative_answer_by_key[vote_key] = answer_text

    top_frequency = max(vote_key_counts.values())
    top_vote_keys = {item for item, freq in vote_key_counts.items() if freq == top_frequency}

    top_answer = ''
    for vote_key in candidate_vote_keys:
        if vote_key in top_vote_keys:
            top_answer = representative_answer_by_key.get(vote_key, '')
            break

    sub_question_direct_judge_yes_count = 0
    if use_json_direct_answering and top_answer:
        judge_prompt = str(sub_question_direct_judge)
        judge_prompt = judge_prompt.replace("{previous_steps}", str(history_question or "None").strip())
        judge_prompt = judge_prompt.replace("{answer}", str(top_answer).strip())
        judge_prompt = judge_prompt.replace("{current_question}", str(question or '').strip())
        judge_response = run_llm(
            judge_prompt,
            0.0,
            args.max_length,
            args.opeani_api_keys,
            args.LLM_type,
            n=1,
            runtime_args=args,
        )
        if _extract_judge_entailment(judge_response) is True:
            sub_question_direct_judge_yes_count = 1

    return top_answer, int(top_frequency), candidate_answers, sub_question_direct_judge_yes_count


def configure_runtime(wiki_client, args):
    global _RUNTIME_ARGS, _RUNTIME_WIKI_CLIENT
    _RUNTIME_WIKI_CLIENT = wiki_client
    _RUNTIME_ARGS = args


def _get_runtime_args():
    return _RUNTIME_ARGS


def _get_runtime_wiki_client():
    return _RUNTIME_WIKI_CLIENT


def _collect_topic_doc_task(task):
    entity_id = str(task.get('entity_id', '') or '')
    entity_name = str(task.get('entity_name', '') or '')
    processed_question = str(task.get('processed_question', '') or '')
    question = str(task.get('question', '') or '')
    cached_candidate = dict(task.get('cached_candidate', {}) or {})

    args = _get_runtime_args()
    wiki_client = _get_runtime_wiki_client()

    log_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(log_buffer), contextlib.redirect_stderr(log_buffer):
            if not entity_id or entity_id == '[FINISH_ID]':
                return {'skip': True, 'logs': log_buffer.getvalue()}

            if cached_candidate:
                resolved_candidate = dict(cached_candidate.get('candidate', {}) or {'name': entity_name, 'id': entity_id})
                paragraphs = list(cached_candidate.get('paragraphs', []) or [])
            else:
                topic_candidate = {'name': entity_name, 'id': entity_id}
                resolved_candidate, paragraphs = fetch_candidate_paragraphs(
                    topic_candidate,
                    processed_question,
                    args,
                    wiki_client,
                )

            if not paragraphs:
                return {
                    'entity_id': entity_id,
                    'entity_name': entity_name,
                    'resolved_candidate': resolved_candidate,
                    'sorted_sentences': [],
                    'logs': log_buffer.getvalue(),
                }

            related_passage = build_related_passage(paragraphs, separator='\n\n')
            if args.advanced_retrieval:
                _, sorted_sentences = advanced_pages_embedding_search(question, related_passage, args, top_k=3)
            else:
                _, sorted_sentences = pages_embedding_search(question, related_passage, args, top_k=3)

            return {
                'entity_id': entity_id,
                'entity_name': entity_name,
                'resolved_candidate': resolved_candidate,
                'sorted_sentences': list(sorted_sentences or []),
                'logs': log_buffer.getvalue(),
            }
    except Exception as exc:
        return {
            'entity_id': entity_id,
            'entity_name': entity_name,
            'resolved_candidate': {'name': entity_name, 'id': entity_id},
            'sorted_sentences': [],
            'error': str(exc),
            'logs': log_buffer.getvalue(),
        }


def normalize_title_key(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def build_default_data_point():
    return {
        "cot_sc_score": 0,
        "cot_sc_response": "",
        "cot_sc_answer": "",
        "sc_sub_question_direct_judge_yes_count": 0,
    }


def replace_sub_question_answers(question_template, previous_answers):
    def replace_match(match):
        answer_index = int(match.group(1)) - 1
        if 0 <= answer_index < len(previous_answers):
            return previous_answers[answer_index]
        return match.group(0)

    return ANSWER_PLACEHOLDER_PATTERN.sub(replace_match, question_template)


def normalize_answer_text(answer):
    normalized = str(answer or "").strip()

    def dedupe_keep_order(values):
        deduped_values = []
        seen_keys = set()
        for value in values:
            normalized_value = str(value or "").strip()
            normalized_key = re.sub(r"\s+", " ", normalized_value).strip().lower()
            if not normalized_value or normalized_key in seen_keys:
                continue
            seen_keys.add(normalized_key)
            deduped_values.append(normalized_value)
        return deduped_values

    def extract_answer_after_marker(text):
        marker_pattern = re.compile(r"the\s+answer\s+is\s*[:\-]?\s*", re.IGNORECASE)
        marker_matches = list(marker_pattern.finditer(text))
        if not marker_matches:
            return ""

        tail = text[marker_matches[-1].end():].strip()
        if not tail:
            return ""

        if tail[0] in {'"', "'", "“", "”"}:
            quote_char = tail[0]
            end_index = tail.find(quote_char, 1)
            if end_index > 1:
                return tail[1:end_index].strip()

        head = re.split(r"[\n\r]", tail, maxsplit=1)[0]
        head = re.split(r"(?<=[.!?])\s", head, maxsplit=1)[0]
        head = head.strip().strip('"\'“”')
        head = re.sub(r"[\s\.,;:]+$", "", head)
        return head.strip()

    def is_polar_answer(value):
        return re.sub(r"\s+", "", str(value)).lower() in {"yes", "no"}

    double_brace_matches = list(re.finditer(r"\{\{(.*?)\}\}", normalized, re.DOTALL))

    polar_index = -1
    for index, match in enumerate(double_brace_matches):
        candidate = match.group(1).strip()
        if is_polar_answer(candidate):
            polar_index = index
            break

    if polar_index >= 0:
        non_polar_candidates = []
        for match in double_brace_matches[polar_index + 1:]:
            candidate = match.group(1).strip()
            if candidate and not is_polar_answer(candidate):
                non_polar_candidates.append(candidate)

        non_polar_candidates = dedupe_keep_order(non_polar_candidates)
        if non_polar_candidates:
            if len(non_polar_candidates) == 1:
                return non_polar_candidates[0]
            return "; ".join(non_polar_candidates)

        # If all double-brace candidates are polar answers (yes/no),
        # prefer the last one because many prompts append the final decision at the end.
        polar_candidates = []
        for match in double_brace_matches:
            candidate = match.group(1).strip()
            if candidate and is_polar_answer(candidate):
                polar_candidates.append(candidate)
        if polar_candidates:
            return polar_candidates[-1]
    else:
        for match in reversed(double_brace_matches):
            candidate = match.group(1).strip()
            if candidate and not is_polar_answer(candidate):
                return candidate

    single_brace_matches = re.findall(r"(?<!\{)\{([^{}]+)\}(?!\})", normalized, re.DOTALL)
    for candidate in reversed(single_brace_matches):
        candidate = candidate.strip()
        if candidate and not is_polar_answer(candidate):
            return candidate

    marker_answer = extract_answer_after_marker(normalized)
    if marker_answer and not is_polar_answer(marker_answer):
        return marker_answer

    answer_text = extract_answer(normalized)
    if answer_text:
        return answer_text

    normalized = re.sub(r"^\s*the answer is\s*", "", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"^\s*the analyzed answer entity is\s*", "", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"^\s*answer\s*:\s*", "", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"\{\{|\}\}", "", normalized)
    return normalized.strip().strip('.')


def is_non_answer_response(answer_text):
    text = re.sub(r"\s+", " ", str(answer_text or "").strip()).lower()
    if not text:
        return True

    if text in {"yes", "no", "unknown", "n/a", "none"}:
        return True

    failure_patterns = [
        r"\bi\s*'?m sorry\b",
        r"\bi am sorry\b",
        r"\bcouldn\s*'?t find\b",
        r"\bcannot find\b",
        r"\bcan\s*'?t find\b",
        r"\bnot enough information\b",
        r"\binsufficient information\b",
        r"\bunable to (answer|determine|find)\b",
        r"\bdo not have enough information\b",
        r"\bdon\s*'?t have enough information\b",
        r"\bplease provide more context\b",
        r"\bthere seems to be a misunderstanding\b",
    ]
    return any(re.search(pattern, text) for pattern in failure_patterns)


def should_abort_subquestion_pipeline(end_mode, remark, answer_text):
    if 'generate_only_with_gpt' not in str(end_mode):
        return False
    if not is_non_answer_response(answer_text):
        return False

    remark_text = str(remark or '').lower()
    depth_related_failure = (
        'not into depth' in remark_text
        or 'no entity find in depth' in remark_text
        or 'depth' in remark_text
    )
    return depth_related_failure


def filter_valid_topic_entity(topic_entity):
    if not isinstance(topic_entity, dict):
        return {}

    def should_skip_entity_name(entity_name):
        normalized_name = str(entity_name or "").strip().lower()
        return normalized_name.startswith("template:") or normalized_name.startswith("category:")

    return {
        qid: entity_name
        for qid, entity_name in topic_entity.items()
        if isinstance(qid, str)
        and qid.startswith('Q')
        and not should_skip_entity_name(entity_name)
    }


def merge_topic_entity(base_topic_entity, extra_topic_entity):
    merged_topic_entity = dict(filter_valid_topic_entity(base_topic_entity))
    for qid, entity_name in filter_valid_topic_entity(extra_topic_entity).items():
        if qid not in merged_topic_entity:
            merged_topic_entity[qid] = entity_name
    return merged_topic_entity


def dedupe_topic_entity_by_name_keep_first(topic_entity):
    normalized_topic_entity = filter_valid_topic_entity(topic_entity)
    deduped_topic_entity = {}
    seen_name_keys = set()

    for qid, entity_name in normalized_topic_entity.items():
        name_key = normalize_title_key(entity_name)
        if name_key in seen_name_keys:
            continue
        seen_name_keys.add(name_key)
        deduped_topic_entity[qid] = entity_name

    return deduped_topic_entity


def slice_topic_entity_topk(topic_entity, top_k=3):
    normalized_topic_entity = filter_valid_topic_entity(topic_entity)
    if top_k <= 0:
        return {}
    return dict(list(normalized_topic_entity.items())[:top_k])


def rank_topic_entity_with_question(question, topic_entity, stage_level=2):
    args = _get_runtime_args()
    wiki_client = _get_runtime_wiki_client()
    normalized_topic_entity = filter_valid_topic_entity(topic_entity)

    if not getattr(args, "advanced_entity_question_prune", True):
        return normalized_topic_entity

    top_k = int(getattr(args, "advanced_entity_question_topk", 5) or 5)
    if top_k <= 0 or len(normalized_topic_entity) <= top_k:
        return normalized_topic_entity

    entity_items = list(normalized_topic_entity.items())

    def build_entity_joint_text(qid, fallback_name):
        resolved_label = str(fallback_name or "").strip()
        resolved_description = ""

        try:
            resolved_description = str(wiki_client.query_all("get_description", qid) or "").strip()
        except Exception:
            resolved_description = ""

        try:
            resolved_aliases = wiki_client.query_all("get_aliases", qid) or []
        except Exception:
            resolved_aliases = []

        prompt = resolved_label
        if resolved_description:
            prompt += f" is {resolved_description}."
        if resolved_aliases:
            unique_aliases = []
            seen_alias_keys = {normalize_title_key(resolved_label)}
            for alias in resolved_aliases:
                alias_text = str(alias or "").strip()
                alias_key = normalize_title_key(alias_text)
                if not alias_text or alias_key in seen_alias_keys:
                    continue
                seen_alias_keys.add(alias_key)
                unique_aliases.append(alias_text)
            if unique_aliases:
                prompt += f" It is also known as {', '.join(unique_aliases)}"
        return prompt

    joint_text_workers = int(getattr(args, "advanced_entity_joint_workers", 8) or 8)
    joint_text_workers = max(1, min(joint_text_workers, len(entity_items)))
    if joint_text_workers > 1 and len(entity_items) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=joint_text_workers) as executor:
            entity_joint_texts = list(executor.map(lambda item: build_entity_joint_text(item[0], item[1]), entity_items))
    else:
        entity_joint_texts = [build_entity_joint_text(qid, name) for qid, name in entity_items]
    if not any(entity_joint_texts):
        return normalized_topic_entity

    try:
        scores = biencoder_similarity(question, entity_joint_texts, args)
    except Exception as exc:
        print_stage('Topic Entity Ranking', level=stage_level)
        print_indented(f"Skip topic-entity ranking due to error: {exc}")
        return normalized_topic_entity

    scored_items = sorted(
        zip(scores, entity_items),
        key=lambda item: float(item[0]),
        reverse=True,
    )

    deduped_scored_items = []
    seen_name_keys = set()
    for score, (qid, name) in scored_items:
        name_key = normalize_title_key(name)
        if name_key in seen_name_keys:
            continue
        seen_name_keys.add(name_key)
        deduped_scored_items.append((score, (qid, name)))

    top_scored_items = deduped_scored_items[:top_k]
    ranked_topic_entity = {qid: name for _, (qid, name) in top_scored_items}

    print_stage('Advanced Topic Entity Ranking', level=stage_level)
    print_indented(
        f"Ranked {len(normalized_topic_entity)} topic entities with label:description joint text, "
        f"deduped to {len(deduped_scored_items)} by name, and kept top {len(ranked_topic_entity)}"
    )
    print_indented("Ranked topic entities with scores:")
    for idx, (score, (qid, label)) in enumerate(top_scored_items, start=1):
        print_indented(f"[{idx}] {qid} -> {label} (score={float(score):.4f})", offset=1)
    return ranked_topic_entity


def build_source_entity_map_from_merged(merged_topic_entity, bm25_entity_source_map, stage_level=2):
    source_entity_map = {}
    if not isinstance(merged_topic_entity, dict) or not isinstance(bm25_entity_source_map, dict):
        return source_entity_map

    assigned_entity_keys = set()

    for _, entity_name in merged_topic_entity.items():
        entity_text = str(entity_name or '').strip()
        entity_key = normalize_title_key(entity_text)
        if not entity_text or not entity_key or entity_key in assigned_entity_keys:
            continue

        source_candidates = list(bm25_entity_source_map.get(entity_text, []) or [])
        source_candidates = [str(item or '').strip() for item in source_candidates if str(item or '').strip()]

        owner_source = '[QUESTION]'
        for source_name in source_candidates:
            if source_name != '[QUESTION]':
                owner_source = source_name
                break

        assigned_entity_keys.add(entity_key)
        source_entity_map.setdefault(owner_source, []).append(entity_text)

    print_stage('Source Entity Map', level=stage_level)
    if source_entity_map:
        for source_name, entity_list in source_entity_map.items():
            print_indented(f"{source_name} -> {entity_list}")
    else:
        print_indented('No source-entity mapping generated.')

    return source_entity_map


def _score_entity_paragraphs(question, paragraphs, stage_level=2):
    args = _get_runtime_args()
    cleaned_paragraphs = [str(paragraph or '').strip() for paragraph in paragraphs if str(paragraph or '').strip()]
    if not cleaned_paragraphs:
        return float('-inf'), []

    related_passage = build_related_passage(cleaned_paragraphs, separator='\n\n')
    if not related_passage:
        return float('-inf'), []

    try:
        _, reranked_items = advanced_pages_embedding_search(
            question,
            related_passage,
            args,
            top_k=min(3, len(cleaned_paragraphs)) or 1,
        )
    except Exception as exc:
        print_stage('Source Group Entity Selection', level=stage_level)
        print_indented(f"Skip reranker-based paragraph scoring due to error: {exc}", offset=1)
        return float('-inf'), []

    scored_paragraphs = [
        (float(item.get('score', float('-inf'))), str(item.get('text', '') or '').strip())
        for item in reranked_items
        if str(item.get('text', '') or '').strip()
    ]
    if not scored_paragraphs:
        return float('-inf'), []

    top_scores = [score for score, _ in scored_paragraphs[:3]]
    top_weights = [1.0, 0.6, 0.3]
    aggregate_score = 0.0
    for idx, score in enumerate(top_scores):
        aggregate_score += score * top_weights[idx]

    return aggregate_score, scored_paragraphs


def select_topic_entities_by_source_group(question, topic_entity, entity_source_map, stage_level=2):
    normalized_topic_entity = filter_valid_topic_entity(topic_entity)
    normalized_source_entity_map = {
        str(source_name or '').strip(): [str(item or '').strip() for item in entity_list or [] if str(item or '').strip()]
        for source_name, entity_list in dict(entity_source_map or {}).items()
        if str(source_name or '').strip()
    }

    args = _get_runtime_args()
    if not normalized_topic_entity or not normalized_source_entity_map or not getattr(args, 'source_entity_group_top1', False):
        return normalized_topic_entity, normalized_source_entity_map, {}

    label_to_qid = {}
    for qid, label in normalized_topic_entity.items():
        label_key = normalize_title_key(label)
        if label_key and label_key not in label_to_qid:
            label_to_qid[label_key] = qid

    selected_topic_entity = {}
    selected_source_entity_map = {}
    entity_paragraph_cache = {}

    print_stage('Source Group Entity Selection', level=stage_level)
    print_indented('Keep all [QUESTION] entities; select one entity per non-question source by paragraph relevance score.')

    for source_name, entity_names in normalized_source_entity_map.items():
        if source_name == '[QUESTION]':
            for entity_name in entity_names:
                entity_key = normalize_title_key(entity_name)
                qid = label_to_qid.get(entity_key, '')
                if not qid or qid in selected_topic_entity:
                    continue
                selected_topic_entity[qid] = entity_name
                selected_source_entity_map.setdefault('[QUESTION]', []).append(entity_name)
            continue

        best_candidate = None
        for candidate_index, entity_name in enumerate(entity_names):
            entity_key = normalize_title_key(entity_name)
            qid = label_to_qid.get(entity_key, '')
            if not qid:
                continue

            candidate = {'id': qid, 'name': entity_name}
            wiki_client = _get_runtime_wiki_client()
            resolved_candidate, paragraphs = fetch_candidate_paragraphs(
                candidate,
                question,
                args,
                wiki_client,
            )
            candidate_score, scored_paragraphs = _score_entity_paragraphs(question, paragraphs, stage_level=stage_level)
            paragraph_count = len(scored_paragraphs)
            ranking_key = (candidate_score, paragraph_count, -candidate_index)

            entity_paragraph_cache[qid] = {
                'candidate': resolved_candidate,
                'paragraphs': paragraphs,
                'score': candidate_score,
                'ranking_key': ranking_key,
                'source_name': source_name,
            }

            print_indented(
                f"{source_name} -> {entity_name} | paragraph_score={candidate_score:.4f} | paragraphs={paragraph_count}",
                offset=1,
            )

            if best_candidate is None or ranking_key > best_candidate['ranking_key']:
                best_candidate = {
                    'qid': qid,
                    'name': entity_name,
                    'candidate': resolved_candidate,
                    'paragraphs': paragraphs,
                    'score': candidate_score,
                    'ranking_key': ranking_key,
                }

        if not best_candidate:
            continue

        selected_topic_entity[best_candidate['qid']] = best_candidate['name']
        selected_source_entity_map.setdefault(source_name, []).append(best_candidate['name'])
        print_indented(
            f"Selected for {source_name}: {best_candidate['name']} (score={float(best_candidate['score']):.4f})",
            offset=1,
        )

    if not selected_topic_entity:
        print_indented('No group-level entity selection succeeded; keep original topic entities.', offset=1)
        return normalized_topic_entity, normalized_source_entity_map, {}

    return selected_topic_entity, selected_source_entity_map, entity_paragraph_cache
