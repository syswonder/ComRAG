import json
from pathlib import Path

old_path = Path('eval/old_semantic_judged.json')
new_path = Path('eval/new_semantic_judged.json')
out_path = Path('eval/compare_semantic_changes.json')

old_data = json.loads(old_path.read_text())
new_data = json.loads(new_path.read_text())


def by_question(arr):
    d = {}
    dup = []
    for x in arr:
        q = (x.get('question') or '').strip()
        if q in d:
            dup.append(q)
        d[q] = x
    return d, dup


old_map, old_dup = by_question(old_data)
new_map, new_dup = by_question(new_data)

common_questions = sorted(set(old_map.keys()) & set(new_map.keys()))
only_old = sorted(set(old_map.keys()) - set(new_map.keys()))
only_new = sorted(set(new_map.keys()) - set(old_map.keys()))

became_correct = []
became_wrong = []
unchanged_correct = 0
unchanged_wrong = 0

for q in common_questions:
    o = old_map[q]
    n = new_map[q]
    o_ok = bool(((o.get('semantic_judge') or {}).get('is_correct', False)))
    n_ok = bool(((n.get('semantic_judge') or {}).get('is_correct', False)))

    item = {
        'question': q,
        'old_output_data_index': o.get('output_data_index'),
        'new_output_data_index': n.get('output_data_index'),
        'old_is_correct': o_ok,
        'new_is_correct': n_ok,
        'old_prediction_answer': ((o.get('prediction') or {}).get('answer')),
        'new_prediction_answer': ((n.get('prediction') or {}).get('answer')),
        'ground_truth_answer_old': ((o.get('ground_truth') or {}).get('answer')),
        'ground_truth_answer_new': ((n.get('ground_truth') or {}).get('answer')),
        'old_end_mode': ((o.get('prediction') or {}).get('end_mode')),
        'new_end_mode': ((n.get('prediction') or {}).get('end_mode')),
    }

    if (not o_ok) and n_ok:
        became_correct.append(item)
    elif o_ok and (not n_ok):
        became_wrong.append(item)
    elif o_ok and n_ok:
        unchanged_correct += 1
    else:
        unchanged_wrong += 1

result = {
    'align_key': 'question',
    'old_file': old_path.name,
    'new_file': new_path.name,
    'summary': {
        'old_total': len(old_data),
        'new_total': len(new_data),
        'common_question_count': len(common_questions),
        'only_in_old_count': len(only_old),
        'only_in_new_count': len(only_new),
        'became_correct_count': len(became_correct),
        'became_wrong_count': len(became_wrong),
        'unchanged_correct_count': unchanged_correct,
        'unchanged_wrong_count': unchanged_wrong,
    },
    'only_in_old_questions': only_old,
    'only_in_new_questions': only_new,
    'became_correct': became_correct,
    'became_wrong': became_wrong,
    'duplicate_questions_warning': {
        'old_duplicates_count': len(old_dup),
        'new_duplicates_count': len(new_dup),
        'old_duplicates': sorted(set(old_dup)),
        'new_duplicates': sorted(set(new_dup)),
    }
}

out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(out_path)
print(json.dumps(result['summary'], ensure_ascii=False, indent=2))
