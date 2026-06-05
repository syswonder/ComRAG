import argparse
import json
import os
from utils import *


def _parse_bool_argument(value):
    if isinstance(value, bool):
        return value
    normalized_value = str(value).strip().lower()
    if normalized_value in ('true', '1', 'yes', 'y'):
        return True
    if normalized_value in ('false', '0', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError("expected a boolean value: true/false")


def _normalize_question(question):
    if isinstance(question, str):
        return question.strip()
    return question

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str,
                        default="", help="choose the dataset.")
    parser.add_argument("--output_file", type=str,
                        default="", help="the output file name.")
    parser.add_argument("--data_question_string", type=str,
                        default='question', help="key to access the question in output.")
    parser.add_argument("--correct_output_file", type=str,
                        default="", help="file path to save correct predictions as JSON.")
    parser.add_argument("--error_output_file", type=str,
                        default="", help="file path to save incorrect predictions as JSON.")
    parser.add_argument("--output_ground_truth", type=_parse_bool_argument,
                        default=True, help="whether to include ground_truth in saved output JSON, true/false.")
    args = parser.parse_args()

    ground_truth_datas, question_string, output_datas = prepare_dataset_for_eval(args.dataset, args.output_file)
    ground_truth_datas_question2id = {v[question_string]: i for i, v in enumerate(ground_truth_datas)}
    data_question_string = args.data_question_string

    num_right = 0
    num_error = 0
    err_list = []
    right_list = []
    wrong_list = []
    output_ground_truth = args.output_ground_truth

    for data_i, data in enumerate(output_datas):
        cur_question = data[data_question_string]
        print("question: {}".format(cur_question))
        origin_data_i = ground_truth_datas_question2id[cur_question]
        origin_data = ground_truth_datas[origin_data_i]
        answers = align(args.dataset, question_string, data, ground_truth_datas, origin_data=origin_data, data_question_string=data_question_string)

        results = data['answer'] if 'answer' in data else ''
        if 'fever' in args.dataset:
            if ("no entity find in depth" or "Last situation.Not into depth. whether it trigger") in data['remark']:
                results = 'NOT ENOUGH INFO'
        matched = False
        response = results

        if check_string(results):
            if exact_match(response, answers):
                matched = True
        else:
            if exact_match(response, answers):
                matched = True

        prediction_clean = dict(data)
        prediction_clean.pop(data_question_string, None)
        if prediction_clean.get('ground_truth', None) in ('', None):
            prediction_clean.pop('ground_truth', None)
        if output_ground_truth and 'ground_truth' not in prediction_clean and 'answer' in origin_data:
            prediction_clean['ground_truth'] = origin_data['answer']

        sample_with_ground_truth = {
            "output_data_index": data_i,
            "question": cur_question,
            "matched": matched,
            "prediction": prediction_clean,
        }

        if output_ground_truth:
            ground_truth_clean = {}
            if 'answer' in origin_data:
                ground_truth_clean['answer'] = origin_data['answer']
            for key, value in origin_data.items():
                if key in (question_string, 'rationale', 'answer'):
                    continue
                ground_truth_clean[key] = value
            sample_with_ground_truth["ground_truth"] = ground_truth_clean

        if matched:
            num_right += 1
            right_list.append(sample_with_ground_truth)
        else:
            num_error += 1
            err_list.append(data_i)
            wrong_list.append(sample_with_ground_truth)

    print("Exact Match: {}".format(float(num_right/len(output_datas))))
    print("right: {}, error: {}".format(num_right, num_error))

    base_output = os.path.splitext(args.output_file)[0] if args.output_file else "eval_result"
    correct_output_file = args.correct_output_file if args.correct_output_file else "{}_correct.json".format(base_output)
    error_output_file = args.error_output_file if args.error_output_file else "{}_error.json".format(base_output)

    with open(correct_output_file, 'w', encoding='utf-8') as f:
        json.dump(right_list, f, ensure_ascii=False, indent=2)

    with open(error_output_file, 'w', encoding='utf-8') as f:
        json.dump(wrong_list, f, ensure_ascii=False, indent=2)

    print("correct samples saved to: {}".format(correct_output_file))
    print("error samples saved to: {}".format(error_output_file))
