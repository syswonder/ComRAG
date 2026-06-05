import ast
import contextlib
import io
import time,openai,json,random,heapq,math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from utils import *
from search import *
from openai import OpenAI
import httpx


def _parse_entities_from_llm_response(response):
    response_text = str(response or "").strip()
    if not response_text:
        return []

    fenced_block_match = re.search(r"```(?:json|python|text)?\s*([\s\S]*?)\s*```", response_text, re.IGNORECASE)
    if fenced_block_match:
        response_text = fenced_block_match.group(1).strip()

    entity_block = None
    for pattern in (
        r"Entities\s*:\s*(\[[\s\S]*?\])",
        r'"entities"\s*:\s*(\[[\s\S]*?\])',
        r"'entities'\s*:\s*(\[[\s\S]*?\])",
    ):
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            entity_block = match.group(1)
            break

    if entity_block is None:
        bracket_match = re.search(r"(\[[\s\S]*?\])", response_text)
        if bracket_match:
            entity_block = bracket_match.group(1)

    if entity_block is not None:
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(entity_block)
                if isinstance(parsed, list):
                    deduped_entities = []
                    seen_entities = set()
                    for item in parsed:
                        if not isinstance(item, str):
                            continue
                        entity_name = item.strip()
                        if entity_name and entity_name not in seen_entities:
                            seen_entities.add(entity_name)
                            deduped_entities.append(entity_name)
                    return deduped_entities
            except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
                continue

    line_match = re.search(r"Entities\s*:\s*(.+)", response_text, re.IGNORECASE)
    candidate_text = line_match.group(1) if line_match else response_text
    raw_items = re.split(r",|\n", candidate_text)
    deduped_entities = []
    seen_entities = set()
    for item in raw_items:
        entity_name = item.strip().strip('"\'[]')
        if not entity_name or entity_name.lower().startswith("question:"):
            continue
        if entity_name not in seen_entities:
            seen_entities.add(entity_name)
            deduped_entities.append(entity_name)
    return deduped_entities


def _normalize_qid_candidates(query_result):
    if not query_result or query_result == "Not Found!":
        return []

    if isinstance(query_result, str):
        return [query_result] if query_result.startswith("Q") else []

    qids = []
    for item in query_result:
        if isinstance(item, str) and item.startswith("Q"):
            qids.append(item)
        elif isinstance(item, dict) and isinstance(item.get("qid"), str):
            qids.append(item["qid"])
        elif hasattr(item, "qid") and isinstance(item.qid, str):
            qids.append(item.qid)
    return qids


def extract_entity_from_response(response, wiki_client):
    entity_names = _parse_entities_from_llm_response(response)
    entity_dict = {}
    unresolved_index = 1

    for entity_name in entity_names:
        try:
            qid_candidates = _normalize_qid_candidates(wiki_client.query_all("label2qid", entity_name))
        except Exception:
            qid_candidates = []

        if qid_candidates:
            entity_dict[qid_candidates[0]] = entity_name
        else:
            entity_dict[f"None_{unresolved_index}"] = entity_name
            unresolved_index += 1

    return entity_dict


def transform_relation(wiki_relation):
    relation_without_prefix = wiki_relation.replace("wiki.relation.", "").replace("_", " ")
    return relation_without_prefix

def clean_relations(string, entity_id, head_relations,args):
    pattern = (
        r"{\s*(?P<relation>[^()]+?)\s*"
        r"(?:\((?:head|tail)\s*(?:->|→)\s*(?:head|tail)\)\s*)?"
        r"\(Score:\s*(?P<score>[0-9.]+)\)\s*}"
    )
    relations=[]
    for match in re.finditer(pattern, string):
        wiki_relation = match.group("relation").strip()
        wiki_relation = transform_relation(wiki_relation)
        if ';' in wiki_relation:
            continue
        score = match.group("score")
        if not wiki_relation or not score:
            return False, "output uncompleted.."
        try:
            score = float(score)
        except ValueError:
            return False, "Invalid score"
        if wiki_relation in head_relations:
            relations.append({"entity_id": entity_id, "relation": wiki_relation, "score": score, "head": True})
        else:
            relations.append({"entity_id": entity_id, "relation": wiki_relation, "score": score, "head": False})

    if not relations:
        return False, "No relations found"
    filtered_relations = [x for x in relations if x['score'] >= 0.2]
    if not filtered_relations:
        return False, "No relations found"
    sorted_data = sorted(filtered_relations, key=lambda x: x['score'], reverse=True)[0:args.width]
    return True, sorted_data

def clean_relation_all_e(results, all_entity_relations):
    entities_info = []
    entity_sections = re.split(r"Entity(?:\s*\d+)?\s*:", str(results or ""), flags=re.IGNORECASE)[1:]
    llm_entity_names = []
    # print("all_entity_relations:", all_entity_relations)
    for section in entity_sections:
        section = section.strip()
        if not section:
            continue
        header = section.splitlines()[0].strip()
        if header:
            llm_entity_names.append(header)

    logged_llm_entities = False
    pattern = (
        r"\*{0,2}\{?\s*(?P<relation>[^{}\n()]+?)\s*"
        r"(?:\((?:head|tail)\s*(?:->|→)\s*(?:head|tail)\)\s*)?"
        r"\(Score:\s*(?P<score>[0-9.]+)\)\s*\}?\*{0,2}"
    )
    for section in entity_sections:
        section = section.strip()
        try:
            entity_name = section.splitlines()[0].strip()
        except Exception:
            print("=======================No entity name found", section)
            continue
        if entity_name not in all_entity_relations.keys():
            print("Matching error for entity name", entity_name, all_entity_relations.keys())
            if not logged_llm_entities:
                print("LLM returned entities:", llm_entity_names)
                logged_llm_entities = True
            continue
        for match in re.finditer(pattern, section, flags=re.IGNORECASE):
            match_relation = match.group("relation").strip().lower()
            match_relation = transform_relation(match_relation)
            if ';' in match_relation:
                continue
            score = match.group("score")
            temp = {}
            temp["relation"] = match_relation
            temp["score"] = float(score)
            relation = [d for d in all_entity_relations[entity_name] if d["relation"] == temp["relation"]]
            if not relation:
                print("Matching error for relation", match_relation, all_entity_relations[entity_name])
                if not logged_llm_entities:
                    print("LLM returned entities:", llm_entity_names)
                    logged_llm_entities = True
                continue

            temp["entity_id"] = relation[0]["entity_id"]
            temp["entity_name"] = entity_name
            temp['head'] = relation[0]["head"]
            entities_info.append(temp)

    if not entities_info:
        return False, "No relations found"

    seen = set()
    temp_list = []
    for item in entities_info:
        entity_id = item['entity_id']
        relation = item['relation']
        if (entity_id, relation) in seen:
            continue
        seen.add((entity_id, relation))
        temp_list.append(item)
    return True, temp_list

def construct_all_relation_prune_prompt(question, all_entity_relations, args):
    temp_prompt = extract_all_relation_prompt_wiki % (args.width, args.width, args.width) + question
    for i, entity_relations in enumerate(all_entity_relations.values(), start=1):
        if len(entity_relations) > 0:
            temp_prompt += ('\nEntity %s: ' % i + entity_relations[0]['entity_name'] + '\nAvailable Relations:\n' +
                            '\n'.join([f"{i}. {item['relation']}" for i, item in enumerate(entity_relations, start=1)]))
    return temp_prompt + '\nAnswer:'


def construct_all_relation_prune_prompt_with_direction(question, all_entity_relations, args):
    temp_prompt = extract_all_relation_prompt_wiki_with_direction + question
    for i, entity_relations in enumerate(all_entity_relations.values(), start=1):
        if len(entity_relations) > 0:
            temp_prompt += '\n\nEntity %s: ' % i + entity_relations[0]['entity_name'] + '\nRelations:\n'
            relation_lines = []
            for j, item in enumerate(entity_relations, start=1):
                direction = 'head → tail' if item.get('head', False) else 'tail → head'
                relation_lines.append(f"{j}. {item['relation']} ({direction})")
            temp_prompt += '\n'.join(relation_lines)
    return temp_prompt + '\nAnswer:'

def construct_relation_prune_prompt(question, entity_name, total_relations, args):
    return extract_relation_prompt_wiki % (args.width)+question+'\nTopic Entity: '+entity_name+ '\nRelations:\n'+'\n'.join([f"{i}. {item}" for i, item in enumerate(total_relations, start=1)])+'Answer:\n'


def check_end_word(s):
    words = [" ID", " code", " number", "instance of", "website", "URL", "inception", "image", " rate", " count"]
    return any(s.endswith(word) for word in words)


def abandon_rels(relation):
    useless_relation_list = ["category's main topic", "topic\'s main category", "stack exchange site", 'main subject', 'country of citizenship', "commons category", "commons gallery", "country of origin", "country", "nationality"]
    if check_end_word(relation) or 'wikidata' in relation.lower() or 'wikimedia' in relation.lower() or relation.lower() in useless_relation_list:
        return True
    return False


def construct_entity_score_prompt0(question, relation, entity_candidates):
    return score_entity_candidates_prompt_wiki.format(question, relation) + "; ".join(entity_candidates) + '\nScore: '

def construct_entity_find_prompt(question,topic_entity_name, relation, entity_candidates):
    
    Triplet='('+'{'+topic_entity_name+'}'+'--'+'{'+relation+'}'+'--'+'?'+')'

    entities=[]
    entity_pack=[]
    for entity in entity_candidates:

        text_list = [d['text'] for d in entity['related_sentences']]

        doc=''.join(text_list)

        entity_pack.append('{Entity: '+entity['name']+'}: {Reference: '+doc[0:300]+'}')

        entities.append('{'+entity['name']+'}')
        
    Entites=",".join(entities)

    check_prompt = find_entity_candidates_prompt_wiki2.format(question, Triplet,Entites) + "; \n".join(entity_pack) + '\nA: '
    final_prompt = find_entity_candidates_prompt_wiki + check_prompt

    return final_prompt,check_prompt

def relation_prune_all(all_entity_relations, question, args):
    prompt = construct_all_relation_prune_prompt_with_direction(question, all_entity_relations, args)
    result = run_llm(prompt, args.temperature_exploration, args.max_length, args.opeani_api_keys, args.LLM_type_rp, runtime_args=args)
    # print(result)
    flag, retrieve_relations_with_scores = clean_relation_all_e(result, all_entity_relations)
    if flag:
        return retrieve_relations_with_scores
    else:
        return []

def relation_search_prune(entity_id, entity_name, pre_relations, pre_head, question, args, wiki_client):
    pre_relations = [pre_relations]
    relations = wiki_client.query_all("get_all_relations_of_an_entity", entity_id)
    head_relations = [rel.label for rel in relations['head']]
    tail_relations = [rel.label for rel in relations['tail']]
    if args.remove_unnecessary_rel:
        head_relations = [relation for relation in head_relations if not abandon_rels(relation)]
        tail_relations = [relation for relation in tail_relations if not abandon_rels(relation)]
    if pre_head:
        tail_relations = set(tail_relations) - set(pre_relations)
        head_relations = set(head_relations)
    else:
        head_relations = set(head_relations) - set(pre_relations)

    total_relations = list(head_relations|tail_relations)
    total_relations.sort()

    prompt = construct_relation_prune_prompt(question, entity_name, total_relations, args)
    result = run_llm(prompt, args.temperature_exploration, args.max_length, args.opeani_api_keys, args.LLM_type, runtime_args=args)
    flag, retrieve_relations_with_scores = clean_relations(result, entity_id, head_relations,args)
    if flag:
        return retrieve_relations_with_scores
    else:
        return []

def relation_search(entity_id, entity_name, pre_relations, pre_head, question, args, wiki_client):
    relations = wiki_client.query_all("get_all_relations_of_an_entity", entity_id)
    # print("entity_id: ", entity_id)
    # print("entity_name: ", entity_name)
    head_items = relations.get('head', []) if isinstance(relations, dict) else []
    tail_items = relations.get('tail', []) if isinstance(relations, dict) else []
    head_preview = [rel.label for rel in head_items[:10] if hasattr(rel, 'label')]
    tail_preview = [rel.label for rel in tail_items[:10] if hasattr(rel, 'label')]
    # print("Relation counts: head=", len(head_items), "tail=", len(tail_items))
    # print("Relation preview (head<=10):", head_items)
    # print("Relation preview (tail<=10):", tail_items)
    head_relations = [rel.label.lower() for rel in relations['head']]
    tail_relations = [rel.label.lower() for rel in relations['tail']]
    if args.remove_unnecessary_rel:
        head_relations = [relation for relation in head_relations if not abandon_rels(relation)]
        tail_relations = [relation for relation in tail_relations if not abandon_rels(relation)]
    if pre_head:
        tail_relations = set(tail_relations) - set(pre_relations)
    else:
        head_relations = set(head_relations) - set(pre_relations)

    head_relations = list(set(head_relations))
    h = [{"relation": s, 'head': True, 'entity_name': entity_name, 'entity_id': entity_id} for s in head_relations]
    tail_relations = list(set(tail_relations))
    t = [{"relation": s, 'head': False, 'entity_name': entity_name, 'entity_id': entity_id} for s in tail_relations]
    total_relations = h + t
    return total_relations


def _runtime_str(runtime_args, attr_name, default_value, empty_as_default=True):
    if runtime_args is None:
        return default_value

    value = getattr(runtime_args, attr_name, default_value)
    if value is None:
        return default_value

    value = str(value).strip()
    if value:
        return value
    return default_value if empty_as_default else ""


def _get_llama_base_url(runtime_args):
    return _runtime_str(runtime_args, "llama_base_url", "http://localhost:7788/v1")


def _normalize_title_key(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _build_topic_entity_joint_text(qid, fallback_name, wiki_client=None):
    resolved_label = str(fallback_name or "").strip()
    resolved_description = ""
    resolved_aliases = []

    if wiki_client is not None and isinstance(qid, str) and qid.startswith("Q"):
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
        prompt += f". {resolved_description}."
    if resolved_aliases:
        unique_aliases = []
        seen_alias_keys = {_normalize_title_key(resolved_label)}
        for alias in resolved_aliases:
            alias_text = str(alias or "").strip()
            alias_key = _normalize_title_key(alias_text)
            if not alias_text or alias_key in seen_alias_keys:
                continue
            seen_alias_keys.add(alias_key)
            unique_aliases.append(alias_text)
        if unique_aliases:
            prompt += f" It is also known as {', '.join(unique_aliases)}."
    return prompt


def construct_topic_prune_prompt(question, entities, wiki_client=None, use_advanced=False):
    if use_advanced and isinstance(entities, dict):
        enriched_entities = {}
        for qid, fallback_name in entities.items():
            qid_text = str(qid)
            enriched_entities[qid_text] = _build_topic_entity_joint_text(qid_text, fallback_name, wiki_client)
        entities_json_string = json.dumps(enriched_entities, ensure_ascii=False)
    elif use_advanced:
        entities_json_string = json.dumps(entities, ensure_ascii=False)
    else:
        entities_json_string = json.dumps(entities)

    prompt = 'question: ' + question + '\ntopic entities:\n' + entities_json_string + '\nOutput:'
    return prompt


def _build_openai_client_kwargs(api_key, runtime_args, default_base_url):
    client_kwargs = {
        "api_key": api_key,
        "base_url": str(default_base_url).strip() if default_base_url else "",
    }

    if not client_kwargs["base_url"]:
        client_kwargs["base_url"] = "https://api.openai.com/v1"

    openai_proxy = _runtime_str(runtime_args, "openai_proxy", "", empty_as_default=False)
    if openai_proxy:
        client_kwargs["http_client"] = httpx.Client(proxy=openai_proxy)
    return client_kwargs

def run_llm_json(prompt, temperature, max_tokens, openai_api_keys, args, engine="gpt-3.5-turbo"):
    print_llm_request(prompt, engine, temperature, max_tokens)
    runtime_args = args

    client_kwargs = _build_openai_client_kwargs(
        openai_api_keys,
        runtime_args,
        default_base_url=getattr(runtime_args, "openai_base_url", "https://api.openai.com/v1"),
    )
    client = openai.OpenAI(**client_kwargs)
    res_format = {"type": "json_object"}

    sys_prompt = '''You are a helpful assistant designed to output JSON.'''
    messages = [{"role": "system", "content": sys_prompt}]
    message_prompt = {"role": "user", "content": prompt}
    messages.append(message_prompt)

    f = 3
    while (f > 0):
        try:
            response = client.chat.completions.create(
                model=engine,
                response_format=res_format,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                frequency_penalty=0,
                presence_penalty=0)
            result = response.choices[0].message.content
            print_llm_response(result)
            f = -1
        except Exception as e:
            print(e)
            f -= 1
            time.sleep(5)

    return result

def topic_e_prune(question, entities, args, wiki_client=None, use_advanced=False):
    def extract_output(text):

        match = re.search(r'Output:\s*(\{.*?\})', text, re.DOTALL)
        if match:
            return match.group(1)
        else:
            return ""
    prompt = construct_topic_prune_prompt(
        question,
        entities,
        wiki_client=wiki_client,
        use_advanced=use_advanced,
    )
    demo_prompt = advanced_topic_prune_demos if use_advanced else topic_prune_demos
    prompt = demo_prompt + '\n' + prompt
    results = run_llm_json(prompt, args.temperature_exploration, args.max_length, args.opeani_api_keys, args,args.LLM_type)
    if 'llama' in args.LLM_type:
        json_str = extract_output(results).strip()
        try:
            results = json.loads(json_str)
        except ValueError:
            print("Entity prune failed, output original entities")
            return entities
    else:
        try:
            results = json.loads(results)
        except Exception as e:
            print("Entity prune failed, output original entities. Error result:{}. Error Info{}".format(results, e))
            return entities

    print_indented('Select:')
    print_indented(' '.join(results), offset=1)
    return results


def all_zero(topn_scores):
    return all(score == 0 for score in topn_scores)


def entity_search(entity_id, relation, wiki_client, head):
    rid = wiki_client.query_all("label2pid", relation)
    if not rid or rid == "Not Found!":
        return []

    rid_str = rid.pop()
    # print("Retrieved relation id:", rid_str)

    entities = wiki_client.query_all("get_tail_entities_given_head_and_relation", entity_id, rid_str)
    # print("Retrieved entities:", entities)

    if head:
        entities_set = entities['tail']
    else:
        entities_set = entities['head']

    if not entities_set:
        values = wiki_client.query_all("get_tail_values_given_head_and_relation", entity_id, rid_str)
        candidate_list = [{'name': name, 'id': '[FINISH_ID]'} for name in list(values)]
    else:
        candidate_list = []
        for item in entities_set:
            if item.label != "N/A":
                find_entity_name = item.label
                find_entity_id = item.qid
                candidate_list.append({'name': find_entity_name, 'id': find_entity_id})

    if len(candidate_list) >= 50:
        candidate_list = random.sample(candidate_list, 50)

    return candidate_list


def entity_find(question, entity_candidates, topic_entity_name, relation, args):
    if len(entity_candidates) < 3:
        print('entity_candidates<3')
        return entity_candidates
    if len(entity_candidates) == 0:
        return []

    prompt , check_prompt= construct_entity_find_prompt(question, topic_entity_name, relation, entity_candidates)
    
    print('-----------entity_find check_prompt-----------')
    print(check_prompt)
    print('-----------entity_find end check_prompt-----------')

    result = run_llm(prompt, args.temperature_exploration, args.max_length, args.opeani_api_keys, args.LLM_type, runtime_args=args)
    
    print('-----------entity_find result-----------')
    print(result)

    pattern = r'\{([^}]*)\}'
    find_re = re.findall(pattern, result)

    top2_entities=[]
    for string in find_re:
        if ',' in string:
            result = string.split(',')
            top2_entities.extend(result)
        else:
            top2_entities.append(string)

    print('-----------entity_find-----------')
    print(top2_entities)

    entity_candidates_find = match_top2_entities(top2_entities,entity_candidates)

    return entity_candidates_find

def contains_yes_regex(text):
    words = re.findall(r'\b\w+\b', text.lower())

    first_100_words = words[:100]
    if 'yes' in first_100_words:
        return True
    else:
        return False
def match_top2_entities(top2_entities,entity_candidates):
    entity_candidates_find=[]

    for entity in top2_entities:
        flag=False
        for entity_candidate in entity_candidates:
            if entity==entity_candidate['name']:
                flag=True
                entity_candidates_find.append(entity_candidate)
        if not flag:
            print('top2_entities not match entity_candidate[name]')
            print('entity_candidate[name]: '+','.join([d['name'] for d in entity_candidates]))
            
    print('\n---------------check top2_entities match back entity_candidates_name ---------------')

    print(','.join([d['name'] for d in entity_candidates_find]))

    return entity_candidates_find

      
def update_history_find_entity(entity_candidates_find, relation, total_candidates):
    def normalize_relation_context(source_relation):
        relation_context = {
            'relation': str(source_relation.get('relation', '') or '').strip(),
            'topic_entities': str(source_relation.get('entity_name', '') or '').strip(),
            'head': bool(source_relation.get('head', False)),
        }
        if 'pre_path' in source_relation:
            relation_context['pre_path'] = source_relation['pre_path']
        return relation_context

    def relation_context_key(relation_context):
        return (
            str(relation_context.get('relation', '') or '').strip().lower(),
            str(relation_context.get('topic_entities', '') or '').strip().lower(),
            bool(relation_context.get('head', False)),
            str(relation_context.get('pre_path', '') or '').strip(),
        )

    def triplet_key(triplet_dict):
        return (
            str(triplet_dict.get('head_entity', '') or '').strip().lower(),
            str(triplet_dict.get('relation', '') or '').strip().lower(),
            str(triplet_dict.get('tail_entity', '') or '').strip().lower(),
        )

    relation_contexts = relation.get('relation_contexts') if isinstance(relation, dict) else None
    if not isinstance(relation_contexts, list) or not relation_contexts:
        relation_contexts = [relation]

    normalized_relation_contexts = []
    seen_relation_context_keys = set()
    for source_relation in relation_contexts:
        if not isinstance(source_relation, dict):
            continue
        relation_context = normalize_relation_context(source_relation)
        context_key = relation_context_key(relation_context)
        if context_key in seen_relation_context_keys:
            continue
        seen_relation_context_keys.add(context_key)
        normalized_relation_contexts.append(relation_context)

    for entity_candidate in entity_candidates_find:
        candidate_id = entity_candidate['id']
        candidate_name = entity_candidate['name']

        existing_candidate = None
        for stored_candidate in total_candidates:
            if stored_candidate.get('id') == candidate_id and stored_candidate.get('name') == candidate_name:
                existing_candidate = stored_candidate
                break

        if existing_candidate is None:
            existing_candidate = {
                'id': candidate_id,
                'name': candidate_name,
                'related_paragraphs': entity_candidate['related_paragraphs'],
                'relation_contexts': [],
                'triplets': [],
            }
            total_candidates.append(existing_candidate)
        elif not existing_candidate.get('related_paragraphs'):
            existing_candidate['related_paragraphs'] = entity_candidate['related_paragraphs']

        if not isinstance(existing_candidate.get('triplets'), list):
            existing_candidate['triplets'] = []

        if 'pre_path' in entity_candidate and 'pre_path' not in existing_candidate:
            existing_candidate['pre_path'] = entity_candidate['pre_path']

        if existing_candidate.get('relation_contexts'):
            existing_context_keys = {
                relation_context_key(item)
                for item in existing_candidate['relation_contexts']
                if isinstance(item, dict)
            }
        else:
            existing_candidate['relation_contexts'] = []
            existing_context_keys = set()

        for relation_context in normalized_relation_contexts:
            context_key = relation_context_key(relation_context)
            if context_key in existing_context_keys:
                continue
            existing_candidate['relation_contexts'].append(relation_context)
            existing_context_keys.add(context_key)

        relation_names = []
        topic_entities = []
        head_values = []
        for relation_context in existing_candidate['relation_contexts']:
            relation_name = str(relation_context.get('relation', '') or '').strip()
            topic_entity_name = str(relation_context.get('topic_entities', '') or '').strip()
            if relation_name and relation_name not in relation_names:
                relation_names.append(relation_name)
            if topic_entity_name and topic_entity_name not in topic_entities:
                topic_entities.append(topic_entity_name)
            head_values.append(bool(relation_context.get('head', False)))

        if relation_names:
            existing_candidate['relation'] = relation_names[0] if len(relation_names) == 1 else ' | '.join(relation_names)
        if topic_entities:
            existing_candidate['topic_entities'] = topic_entities[0] if len(topic_entities) == 1 else ' | '.join(topic_entities)
        if head_values:
            existing_candidate['head'] = head_values[0] if len(head_values) == 1 else any(head_values)

        existing_triplet_keys = {
            triplet_key(item)
            for item in existing_candidate['triplets']
            if isinstance(item, dict)
        }

        # relation_names/topic_entities were normalized above; group by head and iterate over both dimensions here.
        grouped_topic_entities = {True: [], False: []}
        grouped_relations = {True: [], False: []}
        for relation_context in existing_candidate['relation_contexts']:
            if not isinstance(relation_context, dict):
                continue

            is_head = bool(relation_context.get('head', False))
            topic_entity_value = str(relation_context.get('topic_entities', '') or '').strip()
            relation_value = str(relation_context.get('relation', '') or '').strip()

            if topic_entity_value and topic_entity_value not in grouped_topic_entities[is_head]:
                grouped_topic_entities[is_head].append(topic_entity_value)
            if relation_value and relation_value not in grouped_relations[is_head]:
                grouped_relations[is_head].append(relation_value)

        for topic_entity_value in grouped_topic_entities[True]:
            for relation_value in grouped_relations[True]:
                triplet_dict = {
                    'head_entity': topic_entity_value,
                    'relation': relation_value,
                    'tail_entity': candidate_name,
                }
                key = triplet_key(triplet_dict)
                if key in existing_triplet_keys:
                    continue
                existing_candidate['triplets'].append(triplet_dict)
                existing_triplet_keys.add(key)

        for topic_entity_value in grouped_topic_entities[False]:
            for relation_value in grouped_relations[False]:
                triplet_dict = {
                    'head_entity': candidate_name,
                    'relation': relation_value,
                    'tail_entity': topic_entity_value,
                }
                key = triplet_key(triplet_dict)
                if key in existing_triplet_keys:
                    continue
                existing_candidate['triplets'].append(triplet_dict)
                existing_triplet_keys.add(key)
        


    return total_candidates


def build_relation_context_key(relation_context):
    if not isinstance(relation_context, dict):
        return ()
    return (
        str(relation_context.get('entity_id', '') or '').strip(),
        str(relation_context.get('entity_name', '') or '').strip().lower(),
        str(relation_context.get('relation', '') or '').strip().lower(),
        bool(relation_context.get('head', False)),
    )


_PROCESS_ENTITY_CANDIDATES_ARGS = None
_PROCESS_ENTITY_CANDIDATES_WIKI_CLIENT = None


def _process_entity_candidates_worker(task):
    task_index, candidate, question_text = task
    log_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(log_buffer), contextlib.redirect_stderr(log_buffer):
            resolved_candidate, paragraphs = fetch_candidate_paragraphs(
                dict(candidate or {}),
                question_text,
                _PROCESS_ENTITY_CANDIDATES_ARGS,
                _PROCESS_ENTITY_CANDIDATES_WIKI_CLIENT,
            )
        return {
            'index': task_index,
            'candidate': dict(resolved_candidate or candidate or {}),
            'paragraphs': list(paragraphs or []),
            'logs': log_buffer.getvalue(),
            'error': '',
        }
    except Exception as exc:
        return {
            'index': task_index,
            'candidate': dict(candidate or {}),
            'paragraphs': [],
            'logs': log_buffer.getvalue(),
            'error': str(exc),
        }


def _run_candidate_fetch_tasks(fetch_tasks, args, wiki_client):
    """Execute wiki-fetch tasks (possibly in parallel) and return results keyed by task index."""
    if not fetch_tasks:
        return {}

    global _PROCESS_ENTITY_CANDIDATES_ARGS, _PROCESS_ENTITY_CANDIDATES_WIKI_CLIENT
    _PROCESS_ENTITY_CANDIDATES_ARGS = args
    _PROCESS_ENTITY_CANDIDATES_WIKI_CLIENT = wiki_client

    parallel_workers = int(getattr(args, 'advanced_kg_source_parallel_workers', 0) or 0)
    if parallel_workers <= 0:
        parallel_workers = len(fetch_tasks)
    parallel_workers = max(1, min(parallel_workers, len(fetch_tasks)))
    print_indented(f"Processing {len(fetch_tasks)} candidates with {parallel_workers} parallel workers...", offset=1)

    if parallel_workers > 1:
        try:
            mp_context = get_context('fork')
            with ProcessPoolExecutor(max_workers=parallel_workers, mp_context=mp_context) as executor:
                fetched_results = list(executor.map(_process_entity_candidates_worker, fetch_tasks))
        except Exception as exc:
            print_indented(f'Process pool fetch failed, fallback to serial: {exc}', offset=1)
            fetched_results = [_process_entity_candidates_worker(task) for task in fetch_tasks]
    else:
        fetched_results = [_process_entity_candidates_worker(task) for task in fetch_tasks]

    fetched_results_by_index = {}
    for fetched_result in fetched_results:
        logs = str(fetched_result.get('logs', '') or '')
        if logs:
            print(logs, end='' if logs.endswith('\n') else '\n')
        if fetched_result.get('error'):
            print_indented(
                f"Process pool task failed for index {fetched_result.get('index')}: {fetched_result.get('error')}",
                offset=1,
            )
            continue
        fetched_results_by_index[fetched_result['index']] = fetched_result

    return fetched_results_by_index


def fetch_paragraphs_for_candidates(candidates, processed_question, args, wiki_client, stage_level=0):
    """Fill in `related_paragraphs` for candidates that don't have it yet.

    Candidates are updated in place. Intended for use after a pre-ranking step
    has already narrowed the candidate set, to avoid wasting wiki fetches on
    candidates that will be discarded.
    """
    if not candidates:
        return candidates

    fetch_tasks = []
    task_index_to_candidate = {}
    for candidate_index, candidate in enumerate(candidates):
        if candidate.get('related_paragraphs'):
            continue
        fetch_tasks.append((candidate_index, dict(candidate), processed_question))
        task_index_to_candidate[candidate_index] = candidate

    if not fetch_tasks:
        return candidates

    print_stage('Fetch Candidate Docs (post-rank)', level=stage_level + 1)
    fetched_results_by_index = _run_candidate_fetch_tasks(fetch_tasks, args, wiki_client)

    for task_index, candidate in task_index_to_candidate.items():
        fetched_result = fetched_results_by_index.get(task_index)
        if not fetched_result:
            continue
        resolved = fetched_result.get('candidate') or {}
        for key, value in resolved.items():
            if key == 'related_paragraphs':
                continue
            if key not in candidate or not candidate[key]:
                candidate[key] = value
        candidate['related_paragraphs'] = fetched_result.get('paragraphs', []) or []

    return candidates


def process_entity_candidates(
    entity_candidates,
    relation_context,
    indepth_total_candidates,
    each_relation_right_entity_list,
    apply_name_length_filter,
    processed_question,
    args,
    wiki_client,
    stage_level,
    defer_fetch=False,
):
    if not entity_candidates:
        return indepth_total_candidates

    print_stage('Entity Candidates', level=stage_level + 3)
    print_entity_candidates(entity_candidates)

    def find_existing_candidate(candidate):
        candidate_id = str(candidate.get('id', '') or '').strip()
        candidate_name = str(candidate.get('name', '') or '').strip()
        for existing_candidate in indepth_total_candidates:
            existing_id = str(existing_candidate.get('id', '') or '').strip()
            existing_name = str(existing_candidate.get('name', '') or '').strip()
            if candidate_id and existing_id == candidate_id:
                return existing_candidate
            if candidate_name and existing_name == candidate_name:
                return existing_candidate
        return None

    if apply_name_length_filter:
        entity_candidates = [
            candidate for candidate in entity_candidates
            if len(str(candidate.get('name', ''))) > 2
        ]
        if not entity_candidates:
            return indepth_total_candidates

    if defer_fetch:
        # Skip expensive wiki fetch; build triplet structure only so that
        # the caller can re-rank candidates and fetch paragraphs for the
        # winning subset afterwards via fetch_paragraphs_for_candidates.
        candidates_to_update = []
        for candidate in entity_candidates:
            existing_candidate = find_existing_candidate(candidate)
            if existing_candidate:
                merged_candidate = dict(existing_candidate)
                merged_candidate.update(candidate)
                merged_candidate['related_paragraphs'] = existing_candidate.get('related_paragraphs', []) or []
                candidates_to_update.append(merged_candidate)
            else:
                candidate_copy = dict(candidate)
                candidate_copy.setdefault('related_paragraphs', [])
                candidates_to_update.append(candidate_copy)

        if not candidates_to_update:
            return indepth_total_candidates

        indepth_total_candidates = update_history_find_entity(
            candidates_to_update,
            relation_context,
            indepth_total_candidates,
        )
        each_relation_right_entity_list.append({
            'current_relation': relation_context,
            'right_entity': candidates_to_update,
        })
        return indepth_total_candidates

    print_stage('Collect Candidate Docs', level=stage_level + 3)
    candidate_entries = []
    fetch_tasks = []
    for candidate_index, candidate in enumerate(entity_candidates):
        existing_candidate = find_existing_candidate(candidate)
        if existing_candidate and existing_candidate.get('related_paragraphs'):
            merged_candidate = dict(existing_candidate)
            merged_candidate.update(candidate)
            merged_candidate['related_paragraphs'] = existing_candidate['related_paragraphs']
            candidate_entries.append({
                'kind': 'existing',
                'index': candidate_index,
                'candidate': merged_candidate,
            })
        else:
            candidate_copy = dict(candidate)
            candidate_entries.append({
                'kind': 'fetch',
                'index': candidate_index,
                'candidate': candidate_copy,
            })
            fetch_tasks.append((candidate_index, candidate_copy, processed_question))

    fetched_results_by_index = _run_candidate_fetch_tasks(fetch_tasks, args, wiki_client)

    candidates_to_update = []
    for entry in candidate_entries:
        if entry['kind'] == 'existing':
            candidates_to_update.append(entry['candidate'])
            continue

        fetched_result = fetched_results_by_index.get(entry['index'])
        if not fetched_result:
            continue

        candidate = dict(fetched_result.get('candidate', {}) or {})
        candidate['related_paragraphs'] = fetched_result.get('paragraphs', [])
        if candidate.get('related_paragraphs'):
            candidates_to_update.append(candidate)

    if not candidates_to_update:
        return indepth_total_candidates

    indepth_total_candidates = update_history_find_entity(
        candidates_to_update,
        relation_context,
        indepth_total_candidates,
    )
    each_relation_right_entity_list.append({
        'current_relation': relation_context,
        'right_entity': candidates_to_update,
    })

    return indepth_total_candidates



def para_rank_topk(question, Indepth_total_candidates, args, k=10):

    def normalize_relation_contexts(candidate):
        relation_contexts = candidate.get('relation_contexts')
        if isinstance(relation_contexts, list) and relation_contexts:
            normalized_contexts = []
            seen_context_keys = set()
            for relation_context in relation_contexts:
                if not isinstance(relation_context, dict):
                    continue
                context_key = (
                    str(relation_context.get('relation', '') or '').strip().lower(),
                    str(relation_context.get('topic_entities', '') or '').strip().lower(),
                    bool(relation_context.get('head', False)),
                    str(relation_context.get('pre_path', '') or '').strip(),
                )
                if context_key in seen_context_keys:
                    continue
                seen_context_keys.add(context_key)
                normalized_contexts.append(relation_context)
            return normalized_contexts

        fallback_context = {
            'relation': candidate.get('relation', ''),
            'topic_entities': candidate.get('topic_entities', ''),
            'head': candidate.get('head', False),
        }
        if 'pre_path' in candidate:
            fallback_context['pre_path'] = candidate['pre_path']
        return [fallback_context]

    paras = []
    for candidate in Indepth_total_candidates:
        paras.extend(candidate['related_paragraphs'])
    scores = s2p_relevance_scores(paras, question, args)
    top_paragraphs_heap = []
    cnt = 0
    for candidate in Indepth_total_candidates:
        for paragraph in candidate['related_paragraphs']:
            heapq.heappush(top_paragraphs_heap, (scores[cnt], paragraph, candidate['name'], candidate['id'], candidate['relation'], candidate['topic_entities'], candidate['head']))
            cnt += 1
            if len(top_paragraphs_heap) > k:
                heapq.heappop(top_paragraphs_heap)
    top_k_paragraphs = []
    while top_paragraphs_heap:
        score, text, e_name, e_id, rel, topic_e, h, = heapq.heappop(top_paragraphs_heap)
        top_k_paragraphs.append({'entity_name': e_name, 'paragraph': text, 'score': score, 'entity_id': e_id, 'relation': rel, 'topic_entitie': topic_e, 'head': h})

    top_k_paragraphs.reverse()
    entities_with_score = {}
    alpha = 0.8
    for rank, paragraph in enumerate(top_k_paragraphs, start=1):

        score = float(paragraph['score'])
        weight = math.exp(-alpha * rank)
        name_idx = paragraph['entity_name']
        if name_idx in entities_with_score:
            entities_with_score[name_idx] += score * weight
        else:
            entities_with_score[name_idx] = score * weight

    sorted_entities = sorted(entities_with_score.items(), key=lambda x: x[1], reverse=True)
    sorted_entity_list = []

    for i in range(min(args.width, len(sorted_entities))):
        ename = sorted_entities[i][0]
        score = sorted_entities[i][1]
        flg = 0
        sents = []
        relation_contexts = []
        for j, paragraph in enumerate(top_k_paragraphs):
            if ename == paragraph['entity_name']:
                if flg == 0:
                    eid = paragraph['entity_id']
                    tpc_e = paragraph['topic_entitie']
                    rel = paragraph['relation']
                    h = paragraph['head']
                    flg = 1
                splited_sentences = split_sentences_windows(paragraph['paragraph'], *args.sliding_window)
                sents.extend(splited_sentences)
        sents_dict = [{'text': s, 'score': 0} for s in sents]

        for candidate in Indepth_total_candidates:
            if candidate['name'] == ename:
                relation_contexts = normalize_relation_contexts(candidate)
                break

        entity_triplets = []
        if relation_contexts:
            relation_names = []
            topic_entities = []
            head_values = []
            for relation_context in relation_contexts:
                relation_name = str(relation_context.get('relation', '') or '').strip()
                topic_entity_name = str(relation_context.get('topic_entities', '') or '').strip()
                if relation_name and relation_name not in relation_names:
                    relation_names.append(relation_name)
                if topic_entity_name and topic_entity_name not in topic_entities:
                    topic_entities.append(topic_entity_name)
                head_values.append(bool(relation_context.get('head', False)))
                triplet_topic = topic_entity_name or tpc_e
                triplet_relation = relation_name or rel
                entity_triplets.append((triplet_topic, triplet_relation, ename))
            if relation_names:
                rel = relation_names[0] if len(relation_names) == 1 else ' | '.join(relation_names)
            if topic_entities:
                tpc_e = topic_entities[0] if len(topic_entities) == 1 else ' | '.join(topic_entities)
            if head_values:
                h = head_values[0] if len(head_values) == 1 else any(head_values)
        else:
            entity_triplets.append((tpc_e, rel, ename))

        entity_info = {
            'id': eid,
            'name': ename,
            'entity_score': score,
            'topic_entities': tpc_e,
            'relation': rel,
            'head': h,
            'relation_contexts': relation_contexts,
            'entity_triplets': entity_triplets,
        }
        Indepth_total_candidates.append(entity_info)
        entity_info['sentences'] = sents_dict
        sorted_entity_list.append(entity_info)


    entities_id = [d['id'] for d in sorted_entity_list]
    relations = [d['relation'] for d in sorted_entity_list]
    entities_name = [d['name'] for d in sorted_entity_list]
    topics = [d['topic_entities'] for d in sorted_entity_list]
    heads = [d['head'] for d in sorted_entity_list]

    if len(entities_id) ==0:
        return False, [], [], [], [],[]

    cluster_chain_of_entities = [
        candidate.get('entity_triplets')
        if isinstance(candidate.get('entity_triplets'), list) and candidate.get('entity_triplets')
        else [(candidate.get('topic_entities'), candidate.get('relation'), candidate.get('name'))]
        for candidate in sorted_entity_list
    ]

    return True, cluster_chain_of_entities, entities_id, relations, heads, sorted_entity_list, Indepth_total_candidates


def question_clearify(question, args, clue = ''):
    system_prompt = prompt_requery_clue + question + "\nClues:"+ clue +'\nOutput:'
    result = run_llm(system_prompt, 0, 512, args.opeani_api_keys, args.LLM_type, runtime_args=args)
    result = extract_answer(result)
    if result:
        return result
    else:
        return question


def reasoning_with_global_selection(question, global_selected_sentences, global_selected_triplets, args, clue=''):
    """Use globally selected triplets/sentences for a lightweight reasoning step."""
    triplet_lines = []
    for triplet in global_selected_triplets or []:
        if not isinstance(triplet, dict):
            continue
        head_entity = str(triplet.get('head_entity', '') or '').strip()
        relation_name = str(triplet.get('relation', '') or '').strip()
        tail_entity = str(triplet.get('tail_entity', '') or '').strip()
        if not head_entity or not relation_name or not tail_entity:
            continue
        triplet_lines.append(f"({head_entity}, {relation_name}, {tail_entity})")
    chain_prompt = '\n'.join(triplet_lines) if triplet_lines else '(None, None, None)'

    reference_lines = []
    for item in global_selected_sentences or []:
        if isinstance(item, dict):
            sentence_text = str(item.get('text', '') or '').strip()
            sentence_entity = str(item.get('name', '') or '').strip()
            if sentence_text:
                if sentence_entity:
                    reference_lines.append(f"Entity: {sentence_entity} Referrence: {sentence_text}")
                else:
                    reference_lines.append(sentence_text)
        else:
            sentence_text = str(item or '').strip()
            if sentence_text:
                reference_lines.append(sentence_text)
    related_sentences_prompt = '\n'.join(reference_lines)

    clues_text = str(clue or '').strip() or 'None'
    # check_prompt = (
    #     '### Claim:' + question
    #     + '\n### Clues:\n' + clues_text
    #     + '\n### Knowledge Triplets:\n' + chain_prompt
    #     + '\n### Retrieved References:\n' + related_sentences_prompt
    #     + '\n### Answer:'
    # )

    # final_prompt = prompt_reasoning_creak_query_change_3shot + check_prompt
    check_prompt = (
        '### Question: ' + question
        + '\n(Clues):\n' + clues_text
        + '\n(Knowledge Triplets):\n' + chain_prompt
        + '\n(Retrieved References):\n' + related_sentences_prompt
        + '\n### Answer:'
    )

    final_prompt = prompt_reasoning_qa_query_clue_2shot_triple + check_prompt
    response = run_llm(final_prompt, args.temperature_reasoning, args.max_length, args.opeani_api_keys, args.LLM_type, runtime_args=args)

    print_indented('Global selection reasoning result:')
    print_indented(response, offset=1)

    result = extract_answer(response)
    # if if_true(result) or contains_yes_regex(response):
    if if_true(result):
        return True, response, final_prompt, clue

    new_clue = extract_clue(response)
    if new_clue and new_clue not in clue:
        print_indented('New clue extracted from global selection reasoning:')
        print_indented(new_clue, offset=1)
        clue = (str(clue or '').strip() + '\n' + new_clue).strip()
    return False, response, final_prompt, clue

def reasoning(question, Indepth_total_candidates, Total_Related_Senteces, cluster_chain_of_entities, args, clue):
    def num_tokens_from_string(string: str) -> int:
        """Returns the number of tokens in a text string."""
        import tiktoken
        encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
        num_tokens = len(encoding.encode(string))
        return num_tokens

    chain_prompt = '('+')\n('.join([', '.join([str(x) for x in chain]) for sublist in cluster_chain_of_entities for chain in sublist])+')'

    if ('fever' or 'creak') in args.dataset:
        check_prompt = '### Claim:' + question

        if "fever" in args.dataset:
            if args.clue_query:
                chain_prompt += '\n' + 'clue:' + clue + '\n'
                system_prompt = prompt_reasoning_fever_query_change_3shot_2
            else:
                system_prompt = prompt_reasoning_fever_3shot_2
        else:
            if args.clue_query:
                chain_prompt += '\n' + 'clue:' + clue + '\n'
                system_prompt = prompt_reasoning_creak_query_change_3shot
            else:
                system_prompt = vanilla_prompt_fact_check_3shot


    # elif 'webqsp' in args.dataset:
    #     check_prompt = '### Question:' + question
    #     if args.clue_query:
    #         chain_prompt += '\n' + 'clue:' + clue + '\n'
    #         system_prompt = prompt_reasoning_webqsp_query_clue_2shot
    #     else:
    #         system_prompt = prompt_reasoning_qa_2shot

    else:
        check_prompt = '### Question:' + question
        if args.clue_query:
            chain_prompt += '\n' + 'clue:' + clue + '\n'
            system_prompt = prompt_reasoning_qa_query_clue_2shot
        else:
            system_prompt = prompt_reasoning_qa_2shot


    sorted_sentences = Total_Related_Senteces[0:args.num_sents_for_reasoning]
    texts=[]
    for sentence in sorted_sentences:
        have_name=False
        for candidate in Indepth_total_candidates:
            if 'related_sentences' in candidate.keys(): 
                for related_sentence in candidate['related_sentences']:
                    if sentence['text'] == related_sentence['text']:
                        have_name=True
                        texts.append('Entity: '+candidate['name']+' Referrence: '+sentence['text'])
        if not have_name:
            texts.append(sentence['text'])

    num_tokens = num_tokens_from_string(system_prompt + "\nKnowledge Triplets:\n" + chain_prompt + '\nRetrieved sentences:\n' + '\nAnswer:')
    related_sentences_prompt = ''
    if len(texts) > 0:
        for i in range(min(args.num_sents_for_reasoning, len(texts))):
            num_tokens += num_tokens_from_string(texts[i]) + 1
            if num_tokens < 4060:
                related_sentences_prompt += '\n' + texts[i]
            else:
                break

    check_prompt += "\n### Knowledge Triplets:\n" + chain_prompt +'\n### Retrieved References:\n' + related_sentences_prompt + '\n### Answer:'

    final_prompt = system_prompt + check_prompt
    response = run_llm(final_prompt, args.temperature_reasoning, args.max_length, args.opeani_api_keys, args.LLM_type, runtime_args=args)

    print_indented('Reasoning result:')
    print_indented(response, offset=1)

    result = extract_answer(response)
    # if if_true(result) or contains_yes_regex(response):
    if if_true(result):
        return True, response, final_prompt, clue
    else:
        new_clue = extract_clue(response)
        if new_clue and new_clue not in clue:
            print_indented('New clue extracted:')
            print_indented(new_clue, offset=1)
            clue = clue + '\n' + new_clue
        return False, response, final_prompt, clue


docs_folder='docs_pages/'

def get_wikipedia_page(wiki_client,entity_dict):

    related_passage = wiki_client.query_all(
        "get_wikipedia_page", entity_dict
    )
    related_passage = "".join(related_passage)

    filename=os.path.join(docs_folder,'{}.txt'.format(entity_dict['name']))
    try:
        if not os.path.exists(filename):
            with open(filename, 'w') as f:
                f.write(str(related_passage))
    except:
        print(filename+' failed to save！')
    return str(related_passage)


def score_and_select_best_page(question_text, page_candidates, args):
    """Score full-page texts against the question and return the top page metadata."""
    valid_pages = []
    for page in page_candidates:
        page_text = str(page.get('page_text', '') or '').strip()
        if page_text:
            valid_pages.append({
                'qid': page.get('qid', ''),
                'title': page.get('title', ''),
                'page_text': page_text,
            })

    if not valid_pages:
        return None

    page_texts = [item['page_text'] for item in valid_pages]
    page_scores = s2p_relevance_scores(page_texts, question_text, args)
    ranked_pages = scores_rank(page_scores, page_texts)
    if not ranked_pages:
        return None

    top_page_text = ranked_pages[0]['text']
    top_page_score = float(ranked_pages[0]['score'])
    for item in valid_pages:
        if item['page_text'] == top_page_text:
            selected = dict(item)
            selected['score'] = top_page_score
            return selected
    return None


def merge_page_candidates(page_candidates):
    """Merge duplicate page candidates by (qid, title) before ranking."""
    merged = {}
    for page in page_candidates:
        qid = str(page.get('qid', '') or '').strip()
        title = str(page.get('title', '') or '').strip()
        key = (qid, title)
        page_text = str(page.get('page_text', '') or '').strip()
        if key not in merged:
            merged[key] = {
                'qid': qid,
                'title': title,
                'page_text': page_text,
            }
            continue

        existing_text = str(merged[key].get('page_text', '') or '').strip()
        if page_text and page_text != existing_text:
            if existing_text:
                merged[key]['page_text'] = existing_text + '\n\n' + page_text
            else:
                merged[key]['page_text'] = page_text
    return list(merged.values())


def fetch_candidate_paragraphs(candidate, question_text, args, wiki_client):
    """Fetch candidate docs; in advanced mode keep only the highest-scoring page content."""
    # print("question_text: ", question_text)
    paragraphs = []
    candidate_id = str(candidate.get('id', '') or '').strip().lower()
    if candidate_id == '[finish_id]' or candidate_id.startswith('[finish]'):
        return candidate, []
    try:
        if args.advanced_wiki_search:
            use_local_text = bool(getattr(args, "advanced_local_search", True))
            candidate_name = str(candidate.get('name', '')).strip()
            qid_candidates_raw = wiki_client.query_all("label2qid", candidate_name) if candidate_name else []
            if isinstance(qid_candidates_raw, list):
                qid_candidates = qid_candidates_raw
            else:
                qid_candidates = []

            if args.advanced_wiki_search_topk > 0:
                qid_candidates = qid_candidates[:args.advanced_wiki_search_topk]

            expanded_pages = []
            for qid in qid_candidates:
                wiki_name = ""
                wiki_text = ""
                try:
                    wiki_payload = wiki_client.query_all("get_wikipedia", qid)
                except Exception:
                    wiki_payload = "Not Found!"

                if isinstance(wiki_payload, dict):
                    wiki_name = str(wiki_payload.get('wiki_name', '') or '').strip()
                    wiki_text = str(wiki_payload.get('text', '') or '').strip()

                if not use_local_text:
                    wiki_text = ""

                if not wiki_name and not wiki_text:
                    continue
                    
                expanded_pages.append({
                    'qid': qid,
                    'title': wiki_name,
                    'page_text': wiki_text,
                })

            # Fallback: if no expanded titles are found, try the original candidate directly.
            if not expanded_pages:
                fallback_qid = str(candidate.get('id', '') or '')
                fallback_title = candidate_name
                if fallback_title:
                    expanded_pages.append({
                        'qid': fallback_qid,
                        'title': fallback_title,
                        'page_text': '',
                    })
                    if args.verbose:
                        print_indented(
                            "[Advanced Wiki Search] "
                            f"no expanded title found; fallback to candidate qid={fallback_qid or 'N/A'}, "
                            f"title='{fallback_title}'",
                            offset=1,
                        )

            if args.verbose:
                print_indented(
                    "[Advanced Wiki Search] "
                    f"candidate={candidate_name or 'N/A'} "
                    f"matched_qids={len(qid_candidates)} "
                    f"expanded_titles={len(expanded_pages)}"
                )
                if expanded_pages:
                    print_indented(
                        "[Find All Wiki Pages] matched: "
                        + ", ".join([
                            f"{page.get('qid', 'N/A')}:{page.get('title', 'N/A')}"
                            for page in expanded_pages
                        ]),
                        offset=1,
                    )

            page_candidates = []
            for page in expanded_pages:
                qid = str(page.get('qid', '') or '').strip()
                title = str(page.get('title', '') or '').strip()
                wiki_name = title
                related_passage_extra = str(page.get('page_text', '') or '').strip()
                source = "get_wikipedia"

                if not related_passage_extra:
                    source = "get_wikipedia_page"
                    related_candidate = {'name': wiki_name or title, 'id': qid}
                    related_passage_extra = str(get_wikipedia_page(wiki_client, related_candidate) or '').strip()

                if args.verbose:
                    print_indented(
                        "[Get One Wiki Page] "
                        f"qid={qid or 'N/A'} source={source} "
                        f"title='{wiki_name or title or 'N/A'}' "
                        f"text_len={len(related_passage_extra)}",
                        offset=1,
                    )

                page_candidates.append({
                    'qid': qid,
                    'title': wiki_name or title,
                    'page_text': str(related_passage_extra or ''),
                })

            page_candidates = merge_page_candidates(page_candidates)

    
            if isinstance(page_candidates, list) and len(page_candidates) == 1:
                best_page = dict(page_candidates[0])
                best_page['score'] = float(best_page.get('score', 1.0))
            else:
                # Keep all content from only the best page after question-page scoring.
                best_page = score_and_select_best_page(question_text, page_candidates, args)
            if best_page:
                best_page_text = best_page['page_text']
                best_paragraphs = pages_embedding_search_only_para(best_page_text)
                paragraphs = best_paragraphs if best_paragraphs else [best_page_text]
                if args.verbose:
                    print_indented(
                        "[Select Best Page] "
                        f"selected top page qid={best_page.get('qid', 'N/A')}, "
                        f"title='{best_page.get('title', 'N/A')}', "
                        f"score={best_page.get('score', 0):.4f}, "
                        f"kept_paragraphs={len(paragraphs)}",
                        offset=2,
                    )
                if candidate.get('id') != best_page.get('qid'):
                    candidate['id'] = best_page.get('qid', candidate['id'])
                    print_indented(
                        "Updated candidate id to best page qid={}".format(candidate['id']),
                        offset=2,
                    )
                
        else:
            related_passage = get_wikipedia_page(wiki_client, candidate)
            paragraphs = pages_embedding_search_only_para(related_passage)

        return candidate, paragraphs
    except Exception as e:
        print_indented(
            "Failed to fetch candidate paragraphs: "
            f"{candidate.get('id', 'N/A')} {candidate.get('name', 'N/A')} {e}"
        )
        return candidate, []


def build_related_passage(paragraphs, separator='\n\n'):
    """Join cleaned paragraph blocks into one passage string for downstream ranking/reasoning."""
    normalized_paragraphs = []
    for paragraph in paragraphs:
        paragraph_text = str(paragraph or '').strip()
        if paragraph_text:
            normalized_paragraphs.append(paragraph_text)
    return separator.join(normalized_paragraphs)


def collect_candidate_selected_sentences(task):
    candidate = task.get('candidate') or {}
    candidate_index = int(task.get('candidate_index', -1))
    candidate_score = float(task.get('candidate_score', 0.0) or 0.0)
    question = str(task.get('question', '') or '').strip()
    args = task.get('args')
    finish_id_prefix = str(task.get('finish_id_prefix', '[finish]') or '[finish]').strip().lower()

    candidate_id = str(candidate.get('id', '') or '').strip()
    candidate_name = str(candidate.get('name', '') or '').strip()

    if candidate_id.lower().startswith(finish_id_prefix):
        return {
            'candidate_index': candidate_index,
            'candidate_score': candidate_score,
            'id': candidate_id,
            'name': candidate_name,
            'selected_sentences': [],
        }

    related_passage = build_related_passage(candidate.get('related_paragraphs', []))
    selected_paragraph, selected_sentences = advanced_pages_embedding_search(
        question,
        related_passage,
        args,
        top_k=3,
    )

    normalized_sentences = []
    if selected_sentences:
        for item in selected_sentences:
            sentence_text = str(item.get('text', '') or '').strip()
            if not sentence_text:
                continue
            normalized_sentences.append({
                'text': sentence_text,
                'score': float(item.get('score', 0.0) or 0.0),
            })
    elif selected_paragraph:
        selected_paragraph = str(selected_paragraph or '').strip()
        if selected_paragraph:
            normalized_sentences.append({'text': selected_paragraph, 'score': 0.0})

    return {
        'candidate_index': candidate_index,
        'candidate_score': candidate_score,
        'id': candidate_id,
        'name': candidate_name,
        'selected_sentences': normalized_sentences,
    }
