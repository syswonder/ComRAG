import json
import time
import argparse
import openai
import httpx
import re
import os
from prompt_list import *
from rank_bm25 import BM25Okapi
from sentence_transformers import util

VERBOSE = True
DETAILED_OUTPUT = False
LOG_INDENT = "  "
CURRENT_STAGE_LEVEL = 0

def sliding_window_type(s):
    try:
        window_size, step_size = map(int, s.split(','))
        return window_size, step_size
    except:
        raise argparse.ArgumentTypeError("Sliding window must be two integers separated by a comma, e.g., 3,2")


def str2bool(value):
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"true", "t", "yes", "y", "1"}:
        return True
    if normalized in {"false", "f", "no", "n", "0"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def set_verbose(enabled: bool):
    global VERBOSE
    VERBOSE = bool(enabled)


def set_detailed_output(enabled: bool):
    global DETAILED_OUTPUT
    DETAILED_OUTPUT = bool(enabled)


def _preview_text(text, max_chars: int = 300):
    text = str(text).replace("\n", "\\n")
    if len(text) > max_chars:
        return text[:max_chars] + "..."
    return text


def _infer_llm_task(prompt: str) -> str:
    prompt_lower = str(prompt).lower()

    if "extract only the explicit named entities" in prompt_lower or "kg-ready entities" in prompt_lower:
        return "entity-extraction"
    if "designed to output json" in prompt_lower or "json format" in prompt_lower:
        return "json"
    if "knowledge triplets" in prompt_lower or "given a question, some clues" in prompt_lower:
        return "reasoning"
    if "available relations" in prompt_lower or "topic entity:" in prompt_lower:
        return "relation-prune"
    if "entity candidates" in prompt_lower:
        return "entity-ranking"
    return "general"


def _extract_prompt_focus(prompt: str) -> str:
    prompt_text = str(prompt)
    patterns = [
        r"### Question:\s*(.+)",
        r"### Claim:\s*(.+)",
        r"Question:\s*\"?([^\n\"]+)\"?",
        r"Question:\s*(.+)",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, prompt_text, re.IGNORECASE)
        if matches:
            focus = matches[-1].strip()
            focus = re.sub(r"^Question:\s*", "", focus, flags=re.IGNORECASE)
            focus = re.sub(r"\s*Entities:\s*$", "", focus, flags=re.IGNORECASE)
            return focus.strip().strip('"')
    return ""


def print_stage(title: str, level: int = 1):
    if not VERBOSE:
        return
    global CURRENT_STAGE_LEVEL
    CURRENT_STAGE_LEVEL = max(level, 1)
    indent = LOG_INDENT * (CURRENT_STAGE_LEVEL - 1)
    print(f"\n{indent}[{title}]")


def print_indented(message, level: int | None = None, offset: int = 0):
    if not VERBOSE:
        return

    base_level = CURRENT_STAGE_LEVEL if level is None else level
    indent = LOG_INDENT * max(base_level + offset, 0)
    text = str(message)
    lines = text.splitlines() or [""]
    for line in lines:
        print(f"{indent}{line}")


def print_llm_request(prompt, engine, temperature, max_tokens):
    if not VERBOSE:
        return

    task = _infer_llm_task(prompt)
    focus = _extract_prompt_focus(prompt)
    print_indented(f"[LLM:{task}] model={engine} temperature={temperature} max_tokens={max_tokens}")
    if focus:
        focus_text = str(focus).replace("\n", "\\n") if DETAILED_OUTPUT else _preview_text(focus, 180)
        print_indented(f"focus: {focus_text}", offset=1)
    prompt_text = str(prompt).replace("\n", "\\n") if DETAILED_OUTPUT else _preview_text(prompt, 260)
    print_indented(f"prompt_preview: {prompt_text}", offset=1)


def print_llm_response(content, max_chars: int = 220):
    if not VERBOSE:
        return
    content_text = str(content).replace("\n", "\\n") if DETAILED_OUTPUT else _preview_text(content, max_chars)
    print_indented(f"response: {content_text}", offset=1)


def print_completion_contents(response, max_items: int = 3):
    if not VERBOSE:
        return
    choices = getattr(response, "choices", None) or []
    if not choices:
        return

    total = len(choices)
    display_limit = total if DETAILED_OUTPUT else max_items
    for idx, choice in enumerate(choices[:display_limit], start=1):
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        if content:
            content_text = str(content).replace("\n", "\\n") if DETAILED_OUTPUT else _preview_text(content, 220)
            print_indented(f"response[{idx}/{total}]: {content_text}", offset=1)

    if total > max_items and not DETAILED_OUTPUT:
        print_indented(f"... and {total - max_items} more sampled responses", offset=1)

def retrieve_top_docs(query, docs, model, width=3):
    query_emb = model.encode(query)
    doc_emb = model.encode(docs)

    scores = util.dot_score(query_emb, doc_emb)[0].cpu().tolist()

    doc_score_pairs = sorted(list(zip(docs, scores)), key=lambda x: x[1], reverse=True)

    top_docs = [pair[0] for pair in doc_score_pairs[:width]]
    top_scores = [pair[1] for pair in doc_score_pairs[:width]]

    return top_docs, top_scores


def compute_bm25_similarity(query, corpus):

    tokenized_corpus = [doc.split(" ") for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = query.split(" ")

    doc_scores = bm25.get_scores(tokenized_query)

    return doc_scores


def if_all_zero(topn_scores):
    return all(score == 0 for score in topn_scores)


def clean_relations_bm25_sent(topn_relations, topn_scores, entity_id, head_relations):
    relations = []
    if if_all_zero(topn_scores):
        topn_scores = [float(1/len(topn_scores))] * len(topn_scores)
    i=0
    for relation in topn_relations:
        if relation in head_relations:
            relations.append({"entity": entity_id, "relation": relation, "score": topn_scores[i], "head": True})
        else:
            relations.append({"entity": entity_id, "relation": relation, "score": topn_scores[i], "head": False})
        i+=1
    return True, relations


def print_related_sentences(total_related_senteces, preview_chars: int = 160, max_items: int = 5):
    if not VERBOSE:
        return

    display_limit = len(total_related_senteces) if DETAILED_OUTPUT else max_items

    print_indented(f"Total_Related_Senteces content (count={len(total_related_senteces)}):")
    if len(total_related_senteces) == 0:
        print_indented("[empty]", offset=1)
        return

    for idx, item in enumerate(total_related_senteces[:display_limit], start=1):
        if isinstance(item, dict):
            score = item.get("score", "N/A")
            text = str(item.get("text", "")).replace("\n", "\\n")
        else:
            score = "N/A"
            text = str(item).replace("\n", "\\n")

        preview = text if DETAILED_OUTPUT else text[:preview_chars] + ("..." if len(text) > preview_chars else "")
        if isinstance(score, (int, float)):
            score_str = f"{score:.6f}"
        else:
            score_str = str(score)
        print_indented(f"[{idx}] score={score_str} text={preview}", offset=1)

    if len(total_related_senteces) > max_items and not DETAILED_OUTPUT:
        print_indented(f"... and {len(total_related_senteces) - max_items} more items", offset=1)


def print_entity_relations(relations, max_items: int = 20):
    if not VERBOSE:
        return

    display_limit = len(relations) if DETAILED_OUTPUT else max_items

    print_indented(f"Entity relations (count={len(relations)}):")
    if len(relations) == 0:
        print_indented("[empty]", offset=1)
        return

    for idx, rel in enumerate(relations[:display_limit], start=1):
        if not isinstance(rel, dict):
            print_indented(f"[{idx}] {rel}", offset=1)
            continue

        relation = rel.get("relation", "N/A")
        score = rel.get("score", "N/A")
        entity_id = rel.get("entity_id", "N/A")
        entity_name = rel.get("entity_name", "N/A")
        head = rel.get("head", "N/A")

        if isinstance(score, (int, float)):
            score_str = f"{score:.6f}"
        else:
            score_str = str(score)

        print_indented(
            f"[{idx}] relation={relation} score={score_str} "
            f"entity_id={entity_id} entity_name={entity_name} head={head}",
            offset=1,
        )

    if len(relations) > max_items and not DETAILED_OUTPUT:
        print_indented(f"... and {len(relations) - max_items} more items", offset=1)


def print_entity_candidates(entity_candidates, max_items: int = 25, name_preview_chars: int = 120):
    if not VERBOSE:
        return

    display_limit = len(entity_candidates) if DETAILED_OUTPUT else max_items

    print_indented(f"Entity candidates (count={len(entity_candidates)}):")
    if len(entity_candidates) == 0:
        print_indented("[empty]", offset=1)
        return

    for idx, candidate in enumerate(entity_candidates[:display_limit], start=1):
        if not isinstance(candidate, dict):
            print_indented(f"[{idx}] {candidate}", offset=1)
            continue

        candidate_id = candidate.get("id", "N/A")
        candidate_name = str(candidate.get("name", "N/A")).replace("\n", "\\n")
        if len(candidate_name) > name_preview_chars and not DETAILED_OUTPUT:
            candidate_name = candidate_name[:name_preview_chars] + "..."

        print_indented(f"[{idx}] id={candidate_id} name={candidate_name}", offset=1)

    if len(entity_candidates) > max_items and not DETAILED_OUTPUT:
        print_indented(f"... and {len(entity_candidates) - max_items} more items", offset=1)


def print_topic_entity_dict(topic_entity):
    if not VERBOSE:
        return

    print_indented(f"topic_entity candidates (count={len(topic_entity)}):")
    if len(topic_entity) == 0:
        print_indented("[empty]", offset=1)
        return

    for idx, (qid, label) in enumerate(topic_entity.items(), start=1):
        print_indented(f"[{idx}] {qid} -> {label}", offset=1)


def print_topic_entity(topic_entity):
    if not VERBOSE:
        return

    if isinstance(topic_entity, dict):
        print_topic_entity_dict(topic_entity)
        return

    print_indented(f"topic_entity candidates (count={len(topic_entity)}):")
    if len(topic_entity) == 0:
        print_indented("[empty]", offset=1)
        return

    for idx, entity in enumerate(topic_entity, start=1):
        print_indented(f"[{idx}] {entity}", offset=1)


def _resolve_runtime_str(runtime_args, attr_name, default_value, empty_as_default=True):
    if runtime_args is None:
        return default_value

    value = getattr(runtime_args, attr_name, default_value)
    if value is None:
        return default_value

    value = str(value).strip()
    if value:
        return value
    return default_value if empty_as_default else ""


def run_llm(prompt, temperature, max_tokens, opeani_api_keys, engine="gpt-3.5-turbo", n=1, runtime_args=None):
    print_llm_request(prompt, engine, temperature, max_tokens)
    client_kwargs = {
        "api_key": opeani_api_keys,
        "base_url": _resolve_runtime_str(runtime_args, "openai_base_url", "https://api.openai.com/v1"),
    }
    openai_proxy = _resolve_runtime_str(runtime_args, "openai_proxy", "", empty_as_default=False)
    if openai_proxy:
        client_kwargs["http_client"] = httpx.Client(proxy=openai_proxy)
    client = openai.OpenAI(**client_kwargs)


    sys_prompt = '''You are a helpful assistant'''
    messages = [{"role":"system","content":sys_prompt}]
    message_prompt = {"role":"user","content":prompt}
    messages.append(message_prompt)

    f = 4
    while(f > 0):
        if f == 2:
            engine = "gpt-3.5-turbo-16k"    # In case of too long input
        try:
                if n > 1:
                    # Some providers do not support `n>1`, so call n times with n=1.
                    choices = []
                    single_response = client.chat.completions.create(
                                model=engine,
                                messages = messages,
                                temperature=temperature,
                                max_tokens=max_tokens,
                                frequency_penalty=0,
                                presence_penalty=0,
                                n=n)
                    print_completion_contents(single_response)
                    return single_response
                else:
                    response = client.chat.completions.create(
                            model=engine,
                            messages = messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            frequency_penalty=0,
                            presence_penalty=0,
                            n=1)
                    result = response.choices[0].message.content
                    print_llm_response(result)
                f = -1
                return result
        except Exception as e:
            print(e)
            time.sleep(10)
            f -= 1
    return ''

def all_unknown_entity(entity_candidates):
    return all(candidate == "UnName_Entity" for candidate in entity_candidates)


def del_unknown_entity(entity_candidates):
    if len(entity_candidates)==1 and entity_candidates[0]=="UnName_Entity":
        return entity_candidates
    entity_candidates = [candidate for candidate in entity_candidates if candidate != "UnName_Entity"]
    return entity_candidates


def clean_scores(string, entity_candidates):
    scores = re.findall(r'\d+\.\d+', string)
    scores = [float(number) for number in scores]
    if len(scores) == len(entity_candidates):
        return scores
    else:
        print("All entities are created equal.")
        return [1/len(entity_candidates)] * len(entity_candidates)
    

def save_2_jsonl(question,ground_truth, answer, time_cost, search_entity_list,total_related_senteces,  cluster_chain_of_entities, file_name,end_mode,remark):

    sorted_sentences = sorted(total_related_senteces, key=lambda x: x['score'], reverse=True)

    data_dict = {"question":question,'ground_truth':ground_truth,'results':answer,'time_cost':time_cost,'end_mode':end_mode,'remark':remark,'top_5_sentences':sorted_sentences[0:5],"search_entity_list":search_entity_list,"cluster_chain_of_entities":cluster_chain_of_entities}
    filename="ComRAG_{}.json".format(file_name)

    if os.path.exists(filename):

        with open(filename, "r") as f:
            content = f.read()
            if content.endswith("]"):
                content = content.strip().rstrip("]")
                content += "," + json.dumps(data_dict, indent=4) + "]"
            else:
                content = "["+json.dumps(data_dict, indent=4) + "]"
    else:
        content = "["+json.dumps(data_dict, indent=4) + "]"

    with open(filename, "w") as f:
        f.write(content)

    
def extract_answer(text):
    start_index = text.find("{")
    end_index = text.find("}")
    if start_index != -1 and end_index != -1:
        return text[start_index+1:end_index].strip()
    else:
        return ""
        
def extract_clue(text):
    def is_polar_answer(value):
        normalized = re.sub(r"\s+", "", str(value)).lower()
        return normalized in {"yes", "no"}

    # Preferred format: "The clue is {{...}}"
    clue_match = re.search(r"clue\s+is\s*\{\{(.*?)\}\}", text, re.IGNORECASE | re.DOTALL)
    if clue_match:
        clue = clue_match.group(1).strip()
        if clue and not is_polar_answer(clue):
            return clue

    # Fallback: if multiple {{...}} exist, use the last valid clue (skip yes/no).
    double_brace_matches = re.findall(r"\{\{(.*?)\}\}", text, re.DOTALL)
    for clue in reversed(double_brace_matches):
        clue = clue.strip()
        if clue and not is_polar_answer(clue):
            return clue

    # Legacy fallback for single-brace format, excluding double-brace blocks.
    single_brace_matches = re.findall(r"(?<!\{)\{([^{}]+)\}(?!\})", text, re.DOTALL)
    for clue in reversed(single_brace_matches):
        clue = clue.strip()
        if clue and not is_polar_answer(clue):
            return clue
    return ""
    

def if_true(prompt):
    text = str(prompt or "")
    return re.search(r"yes", text, re.IGNORECASE) is not None

def generate_without_explored_paths(question, args):
    prompt = cot_prompt + "\n\nQ: " + question + "\nA:"
    response = run_llm(prompt, args.temperature_reasoning, args.max_length, args.opeani_api_keys, args.LLM_type, runtime_args=args)
    return response


def generate_only_with_sentences(question,Total_Related_Senteces, args):

    sorted_sentences = sorted(Total_Related_Senteces, key=lambda x: x['score'], reverse=True)
    texts = [sentence['text'] for sentence in sorted_sentences[0:5]]
    related_sentences_prompt = '\n'.join(texts)    

    prompt = only_with_sentences_prompt + "\n\nQ: " + question +'\nRelated Information: \n' + related_sentences_prompt+"\nA:"

    response = run_llm(prompt, args.temperature_reasoning, args.max_length, args.opeani_api_keys, args.LLM_type, runtime_args=args)
    return response

def query_reformulate_clue(original_question, answer,args):
    curly_braces_pattern = re.compile(r'\{\{(.*?)\}\}')

    curly_braces_matches = curly_braces_pattern.findall(answer)
    if len(curly_braces_matches) == 0 or len(curly_braces_matches[0]) > 2:
        print("The output does not contain enough curly brace enclosed contents(0):", answer)
        return original_question
    elif len(curly_braces_matches) == 1 and (curly_braces_matches[0].lower() in ["no", "yes"]):
        print("The output does not contain enough curly brace enclosed contents(1):", answer)
        return original_question
    else:
        prompt = prompt_rq.format(original_question, answer)
        response = run_llm(prompt, 0, 20, args.opeani_api_keys, args.LLM_type, runtime_args=args)
        match = re.search(r'\{(.*?)\}', response)
        return match.group(1) if match else original_question
        
def query_reformulate_add(original_question, answer):
    curly_braces_pattern = re.compile(r'\{\{(.*?)\}\}')

    curly_braces_matches = curly_braces_pattern.findall(answer)
    if len(curly_braces_matches) == 0 or len(curly_braces_matches[0]) > 2:
        print("The output does not contain enough curly brace enclosed contents(0):", answer)
        return original_question
    elif len(curly_braces_matches) == 1 and (curly_braces_matches[0].lower() in ["no", "yes"]):
        print("The output does not contain enough curly brace enclosed contents(1):", answer)
        return original_question
    else:
        return original_question + curly_braces_matches[-1]

def generate_only_with_gpt(question, args):
    if 'fever' in args.dataset:
        prompt = fever_s1_prompt_demonstration_6_shot + question + "\nAnswer:"
    elif "creak" in args.dataset:
        prompt = vanilla_prompt_fact_check_3shot + question + "\nAnswer:"
    else:
        # prompt = cot_prompt + question + "\nAnswer:"
        prompt = hotpotqa_s1_prompt_demonstration + "Q: " + question.strip() + "\nA: "
    response = run_llm(prompt, args.temperature_reasoning, args.max_length, args.opeani_api_keys, args.LLM_type, runtime_args=args)
    return response

def self_consistency(question, data, idx, args):
    def get_s1_prompt(question, args):
        if 'fever' not in args.dataset:
            return hotpotqa_s1_prompt_demonstration + "Q: " + question.strip() + "\nA: "
        else:
            return fever_s1_prompt_demonstration + "Q: " + question.strip() + "\nA: "

    def get_cot_sc_results(data_point, cot_prompt, args, k = 10):
        cot_sc_responses = run_llm(cot_prompt, 0.7, args.max_length, args.opeani_api_keys, args.LLM_type, n=10, runtime_args=args)
        if cot_sc_responses is not None:
            all_cot_text_response = [choice.message.content.strip() for choice in cot_sc_responses.choices]
            all_cot_results = []

            for x in all_cot_text_response:
                if "The answer is" in x:
                    all_cot_results.append(x.split("The answer is")[1].strip().lower())
                else:
                    None

            all_cot_results = all_cot_results[:k]
            if len(all_cot_results) > 0:
                most_common_answer = max(set(all_cot_results), key=all_cot_results.count)
                most_common_answer_indices = [i for i, x in enumerate(all_cot_results) if x == most_common_answer]
                sc_score = float(len(most_common_answer_indices)) / k
                cot_answer = all_cot_results[0]
                cot_sc_text_response = all_cot_text_response[most_common_answer_indices[0]]
                cot_sc_answer = most_common_answer
            else:
                cot_sc_answer = ""
                cot_sc_text_response = 'No answer found'
                sc_score = 0

        else:
            raise Exception("Stage 1: OpenAI API call failed")

        data_point["cot_sc_score"] = sc_score
        data_point["cot_sc_response"] = cot_sc_text_response
        data_point["cot_sc_answer"] = cot_sc_answer
        return data_point

    def s1_reasoning_preparation(question, data_point,args):
        print_stage("Self-Consistency", level=2)
        print_indented("Question: " + question)

        cot_prompt = get_s1_prompt(question, args)

        data_point = get_cot_sc_results(data_point, cot_prompt, args)

        print_indented(f"CoT SC score: {data_point['cot_sc_score']:.3f}")
        if data_point.get("cot_sc_answer"):
            print_indented(f"Consensus answer: {data_point['cot_sc_answer']}")


        return data_point

    data_point = data
    data_point["id"] = idx
    if 'cot_sc_score' not in data_point:
        data_point = s1_reasoning_preparation(question, data_point,args)

        with open(args.output, "w") as f:
            json.dump(data_point, f)
    return data_point



def if_finish_list(lst):
    if all(elem == "[FINISH_ID]" for elem in lst):
        return True, []
    else:
        new_lst = [elem for elem in lst if elem != "[FINISH_ID]"]
        return False, new_lst


def load_json_file(file_path):
    with open(file_path, encoding='utf-8') as f:
        raw_content = f.read()

    try:
        return json.loads(raw_content)
    except json.JSONDecodeError:
        sanitized_content = re.sub(r',\s*([}\]])', r'\1', raw_content)
        return json.loads(sanitized_content)


def prepare_dataset(dataset_name):

    if dataset_name == 'cwq':
        with open('../data/cwq.json',encoding='utf-8') as f:
            datas = json.load(f)
        question_string = 'question'
    elif dataset_name == 'hotpot_e':
        with open('../data/hotpotadv_entities_azure.json',encoding='utf-8') as f:
            datas = json.load(f)
        question_string = 'question'
    elif dataset_name == 'fever':
        with open('../data/fever_1000_entities_azure.json', encoding='utf-8') as f:
            datas = json.load(f)
        question_string = 'claim'
    elif dataset_name == 'webqsp':
        with open('../data/webqsp_test.json', encoding='utf-8') as f:
            datas = json.load(f)
        question_string = 'question'
    elif dataset_name == 'grailqa':
        with open('../data/grailqa.json',encoding='utf-8') as f:
            datas = json.load(f)
        question_string = 'question'
    elif dataset_name == 'simpleqa':
        with open('../data/SimpleQA.json',encoding='utf-8') as f:
            datas = json.load(f)    
        question_string = 'question'
    elif dataset_name == 'qald':
        with open('../data/qald_10-en.json',encoding='utf-8') as f:
            datas = json.load(f) 
        question_string = 'question'   
    elif dataset_name == 'webquestions':
        with open('../data/WebQuestions.json',encoding='utf-8') as f:
            datas = json.load(f)
        question_string = 'question'
    elif dataset_name == 'trex':
        with open('../data/T-REX.json',encoding='utf-8') as f:
            datas = json.load(f)
        question_string = 'input'    
    elif dataset_name == 'zeroshotre':
        with open('../data/Zero_Shot_RE.json',encoding='utf-8') as f:
            datas = json.load(f)
        question_string = 'input'    
    elif dataset_name == 'creak':
        with open('../data/creak.json',encoding='utf-8') as f:
            datas = json.load(f)
        question_string = 'sentence'
    elif dataset_name == 'hotpot_dev':
        datas = load_json_file('../data/hotpotadv_entities_subq.json')
        question_string = 'question'
    elif dataset_name == '2wikidev_sample300':
        datas = load_json_file('../data/2wikidev_sample300_subquestions.json')
        question_string = 'question'
    elif dataset_name == 'musiquedev_sample300':
        datas = load_json_file('../data/musiquedev_sample300_subquestions.json')
        question_string = 'question'
    elif dataset_name == 'hotpottrain_sample300':
        datas = load_json_file('../data/hotpottrain_sample300_subquestions.json')
        question_string = 'question'
    else:
        print("Dataset not found.")
        exit(-1)
    return datas, question_string
