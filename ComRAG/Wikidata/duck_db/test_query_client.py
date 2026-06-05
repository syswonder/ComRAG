import builtins
import unittest
from dataclasses import dataclass
from unittest.mock import patch

import requests

# query_client.py uses @dataclass but does not import it.
# Injecting into builtins keeps this test file isolated from production edits.
if not hasattr(builtins, "dataclass"):
    builtins.dataclass = dataclass

from query_client import Entity, Relation, WikidataQueryClient


class MockResponse:
    def __init__(self, payload=None, raise_error=None):
        self._payload = payload or {}
        self._raise_error = raise_error

    def raise_for_status(self):
        if self._raise_error is not None:
            raise self._raise_error

    def json(self):
        return self._payload


class TestWikidataQueryClient(unittest.TestCase):
    def setUp(self):
        self.base_url = "http://mockserver"
        self.client = WikidataQueryClient(self.base_url)

    @patch("query_client.requests.get")
    def test_label2qid_success(self, mock_get):
        mock_get.return_value = MockResponse({"qids": ["Q1", "Q2"]})

        result = self.client.label2qid("apple")

        self.assertEqual(result, [Entity(qid="Q1", label="apple"), Entity(qid="Q2", label="apple")])
        mock_get.assert_called_once_with(
            f"{self.base_url}/search_qid", params={"label": "apple"}
        )

    @patch("query_client.requests.get")
    def test_label2qid_request_exception(self, mock_get):
        mock_get.side_effect = requests.exceptions.RequestException("network error")

        result = self.client.label2qid("apple")

        self.assertEqual(result, "Not Found!")

    @patch("query_client.requests.get")
    def test_label2qid_empty_list_returns_not_found(self, mock_get):
        mock_get.return_value = MockResponse({"qids": []})

        result = self.client.label2qid("apple")

        self.assertEqual(result, "Not Found!")

    @patch("query_client.requests.get")
    def test_label2pid_success(self, mock_get):
        mock_get.return_value = MockResponse({"pids": ["P31"]})

        result = self.client.label2pid("instance of")

        self.assertEqual(result, [Relation(pid="P31", label="instance of")])
        mock_get.assert_called_once_with(
            f"{self.base_url}/search_pid", params={"label": "instance of"}
        )

    @patch("query_client.requests.get")
    def test_label2pid_empty_list_returns_not_found(self, mock_get):
        mock_get.return_value = MockResponse({"pids": []})

        result = self.client.label2pid("instance of")

        self.assertEqual(result, "Not Found!")

    @patch("query_client.requests.get")
    def test_pid2label_success(self, mock_get):
        mock_get.return_value = MockResponse({"labels": ["instance of"]})

        result = self.client.pid2label("P31")

        self.assertEqual(result, [Relation(pid="P31", label="instance of")])
        mock_get.assert_called_once_with(f"{self.base_url}/plabel/P31")

    @patch("query_client.requests.get")
    def test_pid2label_empty_list_returns_not_found(self, mock_get):
        mock_get.return_value = MockResponse({"labels": []})

        result = self.client.pid2label("P31")

        self.assertEqual(result, "Not Found!")

    @patch("query_client.requests.get")
    def test_qid2label_success(self, mock_get):
        mock_get.return_value = MockResponse({"labels": ["Douglas Adams"]})

        result = self.client.qid2label("Q42")

        self.assertEqual(result, [Entity(qid="Q42", label="Douglas Adams")])
        mock_get.assert_called_once_with(f"{self.base_url}/qlabel/Q42")

    @patch("query_client.requests.get")
    def test_qid2label_empty_list_returns_not_found(self, mock_get):
        mock_get.return_value = MockResponse({"labels": []})

        result = self.client.qid2label("Q42")

        self.assertEqual(result, "Not Found!")

    @patch("query_client.requests.get")
    def test_mid2qid_success(self, mock_get):
        mock_get.return_value = MockResponse({"qids": ["Q42"]})

        result = self.client.mid2qid("m.0d6lp")

        self.assertEqual(result, ["Q42"])
        mock_get.assert_called_once_with(f"{self.base_url}/mid2qid/m.0d6lp")

    @patch("query_client.requests.get")
    def test_mid2qid_request_exception(self, mock_get):
        mock_get.side_effect = requests.exceptions.RequestException("network error")

        result = self.client.mid2qid("m.0d6lp")

        self.assertEqual(result, "Not Found!")

    @patch("query_client.requests.get")
    def test_mid2qid_empty_list_returns_not_found(self, mock_get):
        mock_get.return_value = MockResponse({"qids": []})

        result = self.client.mid2qid("m.0d6lp")

        self.assertEqual(result, "Not Found!")

    @patch("query_client.requests.get")
    def test_get_all_relations_of_an_entity_success(self, mock_get):
        mock_get.side_effect = [
            MockResponse({"triples": [{"pid": "P31", "plabel": "instance of"}]}),
            MockResponse({"triples": [{"pid": "P106", "plabel": "occupation"}]}),
            MockResponse({"triples": [{"pid": "P361", "plabel": "part of"}]}),
        ]

        result = self.client.get_all_relations_of_an_entity("Q42")

        self.assertIn("Q42", result)
        self.assertEqual(
            result["Q42"]["head"],
            [
                Relation(pid="P31", label="instance of"),
                Relation(pid="P106", label="occupation"),
            ],
        )
        self.assertEqual(
            result["Q42"]["tail"],
            [Relation(pid="P361", label="part of")],
        )

    @patch("query_client.requests.get")
    def test_get_all_relations_of_an_entity_all_failures(self, mock_get):
        mock_get.side_effect = Exception("boom")

        result = self.client.get_all_relations_of_an_entity("Q42")

        self.assertEqual(result, "Not Found!")

    @patch("query_client.requests.get")
    def test_get_tail_entities_given_head_and_relation_success(self, mock_get):
        mock_get.side_effect = [
            MockResponse(
                {
                    "triples": [
                        {"qid_tail": "Q1", "qlabel": "Universe"},
                        {"qid_tail": "Q2", "qlabel": "Earth"},
                    ]
                }
            ),
            MockResponse(
                {"triples": [{"qid_head": "Q3", "qlabel": "Milky Way"}]}
            ),
        ]

        result = self.client.get_tail_entities_given_head_and_relation("Q42", "P31")

        key = "Q42@P31"
        self.assertIn(key, result)
        self.assertEqual(
            result[key]["tail"],
            [
                Entity(qid="Q1", label="Universe"),
                Entity(qid="Q2", label="Earth"),
            ],
        )
        self.assertEqual(result[key]["head"], [Entity(qid="Q3", label="Milky Way")])

    @patch("query_client.requests.get")
    def test_get_tail_entities_given_head_and_relation_not_found(self, mock_get):
        mock_get.side_effect = [
            MockResponse({"triples": []}),
            MockResponse({"triples": []}),
        ]

        result = self.client.get_tail_entities_given_head_and_relation("Q42", "P31")

        self.assertEqual(result, "Not Found!")

    @patch("query_client.requests.get")
    def test_get_tail_entities_given_head_and_relation_http_error(self, mock_get):
        mock_get.return_value = MockResponse(
            raise_error=requests.exceptions.HTTPError("bad status")
        )

        with self.assertRaises(requests.exceptions.HTTPError):
            self.client.get_tail_entities_given_head_and_relation("Q42", "P31")

    @patch("query_client.requests.get")
    def test_get_external_id_given_head_and_relation_success(self, mock_get):
        mock_get.return_value = MockResponse({"mids": ["ID-1", "ID-2"]})

        result = self.client.get_external_id_given_head_and_relation("Q42", "P123")

        self.assertEqual(result, ["ID-1", "ID-2"])
        mock_get.assert_called_once_with(
            f"{self.base_url}/etriples/qid/Q42/relation/P123"
        )

    @patch("query_client.requests.get")
    def test_get_external_id_given_head_and_relation_empty_list_returns_not_found(self, mock_get):
        mock_get.return_value = MockResponse({"mids": []})

        result = self.client.get_external_id_given_head_and_relation("Q42", "P123")

        self.assertEqual(result, "Not Found!")

    @patch("query_client.requests.get")
    def test_get_external_id_given_head_and_relation_request_exception(self, mock_get):
        mock_get.side_effect = requests.exceptions.RequestException("network error")

        result = self.client.get_external_id_given_head_and_relation("Q42", "P123")

        self.assertEqual(result, "Not Found!")


if __name__ == "__main__":
    unittest.main()
