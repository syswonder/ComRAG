import re
import os
import json
import io
import contextlib
import numpy as np
import torch
from blingfire import text_to_sentences_and_offsets
from utils import print_indented, print_stage

docs_folder='docs_pages/'

if not os.path.exists(docs_folder):
    os.makedirs(docs_folder)

def scores_rank(scores,texts):
    items=[]
    for i in range(len(scores)):
        item={}
        item['score']=float(scores[i])
        item['text']=texts[i]
        items.append(item)

    sorted_data = sorted(items, key=lambda x: x['score'], reverse=True)

    return sorted_data


def _print_ranked_preview(stage_name, ranked_items, preview_k=3):
    preview_count = min(preview_k, len(ranked_items))
    print_indented(f"{stage_name} preview (top {preview_count}/{len(ranked_items)}):")
    for idx, item in enumerate(ranked_items[:preview_count], start=1):
        raw_text = str(item.get('text', '') or '')
        text = re.sub(r'\s+', ' ', raw_text.replace('\n', '\\n')).strip()
        if len(text) > 180:
            text = text[:180] + '...'
        print_indented(f"[{idx}] score={float(item.get('score', 0.0)):.4f} text={text}", offset=1)


def _is_oom_error(exc):
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return 'out of memory' in str(exc).lower()


def crossencoder_similarity(question, texts, args):
    if len(texts) == 0:
        return []

    if _should_use_model_server(args):
        try:
            remote_scores = _remote_crossencoder_similarity(question, texts, args)
            if len(remote_scores) == len(texts):
                return remote_scores
        except Exception as exc:
            raise RuntimeError(f"[Model Server] crossencoder request failed: {exc}") from exc

    raise RuntimeError('Model server is disabled for crossencoder_similarity')


_BGE_RERANKER = None
_MODEL_SERVICE_CLIENT = None


def set_bge_reranker(model):
    global _BGE_RERANKER
    _BGE_RERANKER = model


def set_model_service_client(client):
    global _MODEL_SERVICE_CLIENT
    _MODEL_SERVICE_CLIENT = client


def _call_quietly(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return func(*args, **kwargs)


def _encode_without_progress(encode_func, inputs, **kwargs):
    candidate_kwargs = []
    base_kwargs = dict(kwargs)
    base_kwargs["show_progress_bar"] = False
    base_kwargs["show_progress"] = False
    candidate_kwargs.append(base_kwargs)

    without_show_progress = dict(base_kwargs)
    without_show_progress.pop("show_progress", None)
    candidate_kwargs.append(without_show_progress)

    without_show_progress_bar = dict(base_kwargs)
    without_show_progress_bar.pop("show_progress_bar", None)
    candidate_kwargs.append(without_show_progress_bar)

    candidate_kwargs.append(dict(kwargs))
    candidate_kwargs.append({})

    last_type_error = None
    for try_kwargs in candidate_kwargs:
        try:
            return _call_quietly(encode_func, inputs, **try_kwargs)
        except TypeError as e:
            last_type_error = e
            continue

    if last_type_error is not None:
        raise last_type_error
    return _call_quietly(encode_func, inputs)


def _supports_biencoder(model):
    return hasattr(model, 'encode_queries') and hasattr(model, 'encode')


def _supports_crossencoder(model):
    return hasattr(model, 'compute_score') or hasattr(model, 'predict')


def _should_use_model_server(args):
    return bool(getattr(args, 'use_model_server', True))


def _model_server_debug_enabled(args):
    return bool(
        getattr(args, 'model_server_debug', False)
        or getattr(args, 'verbose', False)
        or getattr(args, 'detailed_output', False)
    )


def _debug_model_server(args, message):
    if not _model_server_debug_enabled(args):
        return
    print_stage('Model Server Debug', level=2)
    print_indented(str(message), offset=1)


def _preview_vector_shape(item):
    if isinstance(item, (list, tuple)):
        if not item:
            return 'list(len=0)'
        if isinstance(item[0], (list, tuple)):
            return f'nested(len={len(item)}, inner_len={len(item[0])})'
        return f'flat(len={len(item)})'
    try:
        arr = np.asarray(item)
        return f'ndarray(shape={arr.shape})'
    except Exception:
        return f'{type(item).__name__}'


def _safe_repr_preview(value, max_len=600):
    try:
        text = repr(value)
    except Exception as exc:
        text = f'<repr failed: {exc}>'
    text = text.replace('\n', '\\n')
    if len(text) > max_len:
        return text[:max_len] + '...<truncated>'
    return text


def _numeric_head_preview(value, max_items=8):
    try:
        arr = np.asarray(value, dtype=np.float32).reshape(-1)
    except Exception:
        return []
    if arr.size == 0:
        return []
    return [float(x) for x in arr[:max_items]]


def _remote_embed_vectors(texts, args):
    if _MODEL_SERVICE_CLIENT is None or not hasattr(_MODEL_SERVICE_CLIENT, 'gpu_pool_embed'):
        _debug_model_server(args, 'gpu_pool_embed is unavailable on model service client')
        return []

    timeout = int(getattr(args, 'model_server_timeout', 120) or 120)
    batch_size = int(getattr(args, 'model_server_embed_batch_size', 32) or 32)
    batch_size = max(1, batch_size)

    all_vectors = []
    for start_idx in range(0, len(texts), batch_size):
        batch_texts = texts[start_idx:start_idx + batch_size]
        batch_end = start_idx + len(batch_texts)
        # _debug_model_server(
        #     args,
        #     f'gpu_pool_embed request batch [{start_idx}:{batch_end}] size={len(batch_texts)} timeout={timeout}',
        # )
        batch_vectors = _MODEL_SERVICE_CLIENT.gpu_pool_embed(batch_texts, timeout=timeout)
        if not isinstance(batch_vectors, list) or len(batch_vectors) != len(batch_texts):
            result_len = len(batch_vectors) if isinstance(batch_vectors, list) else 'N/A'
            first_shape = _preview_vector_shape(batch_vectors[0]) if isinstance(batch_vectors, list) and batch_vectors else 'empty'
            text_len_preview = [len(str(text or '')) for text in batch_texts[:3]]
            response_preview = _safe_repr_preview(batch_vectors)
            first_item_preview = _safe_repr_preview(batch_vectors[0], max_len=300) if isinstance(batch_vectors, list) and batch_vectors else 'empty'
            first_item_numeric_head = _numeric_head_preview(batch_vectors[0]) if isinstance(batch_vectors, list) and batch_vectors else []
            _debug_model_server(
                args,
                'gpu_pool_embed invalid response '
                f'(expected list length={len(batch_texts)}, got type={type(batch_vectors).__name__}, len={result_len}, '
                f'first_item_shape={first_shape}, text_len_preview={text_len_preview}, '
                f'first_item_numeric_head={first_item_numeric_head}, '
                f'first_item_preview={first_item_preview}, '
                f'response_preview={response_preview})',
            )
            raise RuntimeError(
                'Invalid embedding response shape from gpu_pool_embed '
                f'(expected={len(batch_texts)}, got_type={type(batch_vectors).__name__}, got_len={result_len})'
            )

        if batch_vectors:
            preview_shapes = [_preview_vector_shape(item) for item in batch_vectors[:2]]
            # _debug_model_server(
            #     args,
            #     f'gpu_pool_embed response batch [{start_idx}:{batch_end}] ok len={len(batch_vectors)} preview_shapes={preview_shapes}',
            # )
        all_vectors.extend(batch_vectors)

    return all_vectors


def _remote_biencoder_similarity(question, passages, args):
    input_texts = [question] + list(passages)
    _debug_model_server(args, f'biencoder embed input size={len(input_texts)} (1 question + {len(passages)} passages)')
    vectors = _remote_embed_vectors(input_texts, args)
    if len(vectors) != len(input_texts):
        _debug_model_server(
            args,
            f'biencoder embedding length mismatch expected={len(input_texts)} got={len(vectors)}',
        )
        raise RuntimeError('Remote embedding result length mismatch')

    q_vec = np.asarray(vectors[0], dtype=np.float32).reshape(1, -1)
    p_vecs = np.asarray(vectors[1:], dtype=np.float32)
    if p_vecs.ndim != 2:
        _debug_model_server(args, f'unexpected passage embedding ndim={p_vecs.ndim}, shape={p_vecs.shape}')
        raise RuntimeError(f'Unexpected remote passage embedding shape: {p_vecs.shape}')

    scores = q_vec @ p_vecs.T
    return scores[0]


def _remote_crossencoder_similarity(question, texts, args):
    if _MODEL_SERVICE_CLIENT is None or not hasattr(_MODEL_SERVICE_CLIENT, 'gpu_pool_rerank'):
        return []

    timeout = int(getattr(args, 'model_server_timeout', 120) or 120)
    batch_size = int(getattr(args, 'model_server_rerank_batch_size', 32) or 32)
    batch_size = max(1, batch_size)

    all_scores = []
    for start_idx in range(0, len(texts), batch_size):
        batch_texts = texts[start_idx:start_idx + batch_size]
        batch_scores = _MODEL_SERVICE_CLIENT.gpu_pool_rerank(question, batch_texts, timeout=timeout)
        if not isinstance(batch_scores, list) or len(batch_scores) != len(batch_texts):
            raise RuntimeError('Invalid rerank response shape from gpu_pool_rerank')
        all_scores.extend(batch_scores)
    return all_scores

def biencoder_similarity(question, passages, args):
    if len(passages) == 0:
        return []

    if _should_use_model_server(args):
        try:
            remote_scores = _remote_biencoder_similarity(question, passages, args)
            if len(remote_scores) == len(passages):
                return remote_scores
        except Exception as exc:
            _debug_model_server(args, f'biencoder request failed: {exc}')
            raise RuntimeError(f"[Model Server] biencoder request failed: {exc}") from exc

    raise RuntimeError('Model server is disabled for biencoder_similarity')

def s2p_relevance_scores(texts, question, args):
    if len(texts) == 0:
        return []

    if args.embedding_model_name in ('minilm', 'bge-ce'):
        return crossencoder_similarity(question, texts, args)
    return biencoder_similarity(question, texts, args)


def split_paragraphs(text):
    paragraphs = []
    current_paragraph = ''
    for line in text.splitlines():
        if line.strip() == '':
            if current_paragraph != '':
                paragraphs.append(current_paragraph)
                current_paragraph = ''
        else:
            current_paragraph += line + '\n'

    paragraphs_final=[]
    for p in paragraphs:
        p=re.sub(r'\[\d+\]', '', p)
        p=p.rstrip('\n')
        paragraphs_final.append(p)

    filtered_paragraphs=[]
    for p in paragraphs_final:
        if not p.strip().startswith('^') :
            if len(p.strip().split('\n')) > 1:
                if len(p)>=50 :
                    rows = p.split('\n')
                    if len(p)/len(rows) >= 50:
                        filtered_paragraphs.append(p)
    return filtered_paragraphs

def split_sentences_1(text):
    sentences=re.split('\.', text)
    filtered_sentences = [sentence for sentence in sentences if len(sentence) >= 20]
    filtered_sentences = [sentence.strip() for sentence in filtered_sentences if sentence.strip()]
    return filtered_sentences


def split_sentences_windows(text, window_size=5, step_size=1):
    all_sentences = []
    if len(text) > 0:
        offsets = text_to_sentences_and_offsets(text)[1]
        for ofs in offsets:
            sentence = text[ofs[0]: ofs[1]]
            all_sentences.append(
                sentence
            )
    else:
        all_sentences.append("")
    if window_size > 1 and len(all_sentences) >= (window_size + step_size):
        all_windows = []

        for i in range(0, len(all_sentences) - window_size + 1, step_size):
            window = all_sentences[i:i + window_size]
            combined_sentence = ' '.join(window)
            all_windows.append(combined_sentence)
        all_sentences = all_windows
    return all_sentences

def split_sentences(text):

    paragraphs = text.split('\n')

    filtered_paragraphs = [paragraph for paragraph in paragraphs if len(paragraph) >= 10]
    all_text = '.'.join(filtered_paragraphs)

    sentences = re.split('\.', all_text)
    filtered_sentences = [sentence for sentence in sentences if len(sentence) >= 10]

    filtered_sentences = [sentence.strip() for sentence in filtered_sentences if sentence.strip()]

    return filtered_sentences

def pages_embedding_search(question,related_passage, args, top_k=3):
    content=related_passage

    if content!='Not Found!':

        splited_paragraphs = split_paragraphs(content)
        if len(splited_paragraphs) < 1:
            fallback_text = str(content or '').strip()
            if not fallback_text:
                return '',[]
            # Keep a single-block fallback when paragraph filters are too strict.
            splited_paragraphs = [fallback_text]
        scores = s2p_relevance_scores(splited_paragraphs, question, args)
        sorted_splited_paragraphs = scores_rank(scores, splited_paragraphs)

        if len(sorted_splited_paragraphs) >= 3:
            paragraph = sorted_splited_paragraphs[0]['text'] + sorted_splited_paragraphs[1]['text'] + sorted_splited_paragraphs[2]['text']
        else:
            paragraph = ''.join([p['text'] for p in sorted_splited_paragraphs])

        splited_sentences=split_sentences_windows(paragraph)
        scores = s2p_relevance_scores(splited_sentences, question, args)
        sorted_sentences = scores_rank(scores, splited_sentences)

        return paragraph,sorted_sentences[0:top_k]
    else:
        return '',[]


def advanced_pages_embedding_search(question,related_passage, args, top_k=3):
    content=related_passage

    if content!='Not Found!':
        fallback_text = str(content or '').strip()
        if not fallback_text:
            return '',[]

        # 1) Sentence-level recall first.
        splited_sentences = split_sentences_windows(fallback_text, 1, 1)
        if len(splited_sentences) < 1:
            return '',[]

        coarse_scores = s2p_relevance_scores(splited_sentences, question, args)
        ranked_sentences = scores_rank(coarse_scores, splited_sentences)

        recall_k = min(30, len(ranked_sentences))
        if recall_k < 1:
            return '',[]

        sentence_to_indices = {}
        for idx, sentence in enumerate(splited_sentences):
            sentence_to_indices.setdefault(sentence, []).append(idx)

        # 2) Expand local context for each recalled sentence (i-2 to i+2).
        expanded_candidates = []
        seen_text = set()
        for item in ranked_sentences[:recall_k]:
            sentence = item['text']
            if sentence not in sentence_to_indices or len(sentence_to_indices[sentence]) < 1:
                continue

            center_idx = sentence_to_indices[sentence].pop(0)
            left = max(0, center_idx - 2)
            right = min(len(splited_sentences), center_idx + 3)
            expanded_text = ' '.join(splited_sentences[left:right]).strip()
            if not expanded_text or expanded_text in seen_text:
                continue

            seen_text.add(expanded_text)
            expanded_candidates.append(expanded_text)

        if len(expanded_candidates) < 1:
            return '',[]

        # 3) Fine-grained rerank with bge-reranker.
        # reranker = _BGE_RERANKER
        # if reranker is None:
        #     raise RuntimeError('bge-reranker is not initialized. Call set_bge_reranker(...) before advanced_pages_embedding_search.')
        rerank_scores = crossencoder_similarity(question, expanded_candidates, args)
        reranked = scores_rank(rerank_scores, expanded_candidates)

        final_top_k = min(top_k, len(reranked))
        paragraph = '\n'.join([item['text'] for item in reranked[:final_top_k]])
        print_indented(
            "[Advanced Page Reranking] "
            f"text_len={len(fallback_text)}, "
            f"total_sentences={len(splited_sentences)}, "
            f"recall_top={recall_k}, "
            f"expanded_candidates={len(expanded_candidates)}, "
            f"reranked={len(reranked)}, "
            f"return_top_k={final_top_k}"
        )

        if bool(getattr(args, 'detailed_output', False)):
            _print_ranked_preview('recall_stage', ranked_sentences)
            _print_ranked_preview('rerank_stage', reranked)

        return paragraph, reranked[:final_top_k]
    else:
        return '',[]

def pages_embedding_search_only_para(related_passage):
    content=related_passage

    if content!='Not Found!':

        splited_paragraphs = split_paragraphs(content)

        return splited_paragraphs
    else:
        return []

def save_2_jsonl_simplier(question,ground_truth, answer, search_entity_list,Total_Related_Senteces, cluster_chain_of_entities, dataset,end_mode,remark,args):
    data_dict = {"question": question,
                 'ground_truth': ground_truth,
                 'answer':answer,
                 "end_mode":end_mode,
                 "remark":remark,
                 }

    tp = '_TP' if args.topic_prune else ''
    rc = '_RC' if args.relation_prune_combination else ''
    filename = "shot-{}-{}-{}-w{}d{}s{}sw{}_{}".format(
        args.LLM_type,
        args.dataset,
        args.embedding_model_name,
        args.width,
        args.depth,
        args.num_sents_for_reasoning,
        args.sliding_window[0],
        args.sliding_window[1]
    )
    if args.self_consistency:
        filename += '_slf{}'.format(args.self_consistency_threshold)
    filename += tp + rc + '.json'
    if args.gpt_only:
        filename = '{}_{}.json'.format(args.LLM_type,args.dataset)

    if os.path.exists(filename):
        with open(filename, "r") as f:
            content = f.read()
            if content.endswith("]"):

                content = content.strip().rstrip("]")

                content += "," + json.dumps(data_dict, ensure_ascii=False, indent=4) + "]"
            else:
                content = "["+json.dumps(data_dict, ensure_ascii=False, indent=4) + "]"
    else:
        content = "["+json.dumps(data_dict, ensure_ascii=False, indent=4) + "]"

    with open(filename, "w") as f:
        f.write(content)



