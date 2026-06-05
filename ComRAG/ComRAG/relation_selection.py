from search import biencoder_similarity
from wiki_func import relation_prune_all


def _normalize_relation_key(label):
    return str(label or "").strip().lower()


def _select_relations_bge(relation_query, all_relations, args, top_k=3):
    relation_labels = [item["label"] for item in all_relations]
    scores = biencoder_similarity(relation_query, relation_labels, args)
    scored_items = sorted(
        zip(scores, all_relations),
        key=lambda x: float(x[0]),
        reverse=True,
    )

    k = max(int(top_k or 0), 0)
    top_scored_items = scored_items[:k] if k > 0 else []
    selected_relations = [item for _, item in top_scored_items]
    return selected_relations, top_scored_items


def _select_relations_llm_prune_all(relation_query, entity_qid, entity_name, all_relations, args, top_k=3):
    relation_candidates = []
    for item in all_relations:
        relation_label = str(item.get("label", "") or "").strip()
        relation_candidates.append(
            {
                # clean_relation_all_e lower-cases extracted relations before matching.
                # Keep candidate relation lower-cased to ensure deterministic match.
                "relation": relation_label.lower(),
                "head": str(item.get("direction", "")).strip().lower() == "head",
                "entity_name": str(entity_name or "").strip() or str(entity_qid or "").strip(),
                "entity_id": str(entity_qid or "").strip(),
            }
        )

    all_entity_relations = {
        str(entity_name or entity_qid or "entity"): relation_candidates,
    }

    pruned_relations = relation_prune_all(all_entity_relations, relation_query, args) or []
    if not isinstance(pruned_relations, list):
        return [], []

    relation_lookup = {}
    relation_label_lookup = {}
    for item in all_relations:
        normalized_label = _normalize_relation_key(item.get("label", ""))
        is_head = str(item.get("direction", "")).strip().lower() == "head"
        key = (
            normalized_label,
            is_head,
        )
        relation_lookup[key] = item
        relation_label_lookup.setdefault(normalized_label, item)

    selected_relations = []
    scored_items = []
    for rel in pruned_relations:
        relation_text = _normalize_relation_key(rel.get("relation", ""))
        is_head = bool(rel.get("head", False))
        score = float(rel.get("score", 0.0))
        matched = relation_lookup.get((relation_text, is_head))
        if matched is None:
            matched = relation_label_lookup.get(relation_text)
        if matched is None:
            continue
        selected_relations.append(matched)
        scored_items.append((score, matched))

    # For LLM prune mode, return all relations selected by the model without top-k truncation.
    return selected_relations, scored_items


def select_relations(
    relation_query,
    all_relations,
    args,
    entity_qid,
    entity_name,
    top_k=3,
):
    if not relation_query:
        k = max(int(top_k or 0), 0)
        selected_relations = all_relations[:k]
        return selected_relations, []

    module_name = str(getattr(args, "advanced_kg_relation_selector", "bge_topk") or "bge_topk").strip().lower()
    if module_name == "llm_prune_all":
        selected_relations, scored_items = _select_relations_llm_prune_all(
            relation_query,
            entity_qid,
            entity_name,
            all_relations,
            args,
            top_k=top_k,
        )
        return selected_relations, scored_items

    return _select_relations_bge(
        relation_query,
        all_relations,
        args,
        top_k=top_k,
    )
