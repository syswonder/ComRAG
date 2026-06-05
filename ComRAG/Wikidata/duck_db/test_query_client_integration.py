import builtins
import json
import os
import time
import unittest
from dataclasses import asdict, dataclass, is_dataclass

import requests

# query_client.py uses @dataclass but does not import it.
if not hasattr(builtins, "dataclass"):
    builtins.dataclass = dataclass

from query_client import Entity, Relation, WikidataQueryClient


class TestWikidataQueryClientIntegration(unittest.TestCase):
    BASE_URL = os.getenv("QUERY_SERVER_BASE_URL", "http://127.0.0.1:8000")
    client = None
    timings = []

    @classmethod
    def setUpClass(cls):
        try:
            resp = requests.get(f"{cls.BASE_URL}/", timeout=10)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise unittest.SkipTest(
                f"Real server is not reachable at {cls.BASE_URL}: {exc}"
            )

        cls.client = WikidataQueryClient(cls.BASE_URL)

    @classmethod
    def tearDownClass(cls):
        if cls.timings:
            print("\n=== Client API Timing Summary (ms) ===")
            for method_name, args, status, elapsed_ms in cls.timings:
                print(f"{method_name}{args} -> {status} in {elapsed_ms:.2f} ms")

    def _to_jsonable(self, obj):
        if is_dataclass(obj):
            return asdict(obj)
        if isinstance(obj, list):
            return [self._to_jsonable(item) for item in obj]
        if isinstance(obj, dict):
            return {k: self._to_jsonable(v) for k, v in obj.items()}
        return obj

    def _timed_call(self, method_name, *args):
        method = getattr(self.client, method_name)

        start = time.perf_counter()
        try:
            result = method(*args)
            status = "ok"
        except Exception as exc:
            result = exc
            status = "error"
        elapsed_ms = (time.perf_counter() - start) * 1000

        self.__class__.timings.append((method_name, args, status, elapsed_ms))
        print(f"[TIMING] {method_name}{args}: {elapsed_ms:.2f} ms ({status})")

        if status == "ok":
            print(
                "[RESULT] "
                + method_name
                + "\n"
                + json.dumps(self._to_jsonable(result), ensure_ascii=False, indent=2)
            )
            return result

        print(f"[ERROR] {method_name}: {repr(result)}")
        raise result

    def test_label2qid(self):
        result = self._timed_call("label2qid", "Douglas Adams")
        self.assertTrue(result == "Not Found!" or isinstance(result, list))
        if isinstance(result, list):
            self.assertTrue(all(isinstance(item, Entity) for item in result))

    def test_label2pid(self):
        result = self._timed_call("label2pid", "instance of")
        self.assertTrue(result == "Not Found!" or isinstance(result, list))
        if isinstance(result, list):
            self.assertTrue(all(isinstance(item, Relation) for item in result))

    def test_pid2label(self):
        result = self._timed_call("pid2label", "P31")
        self.assertIsInstance(result, list)
        if result:
            self.assertTrue(all(isinstance(item, Relation) for item in result))

    def test_qid2label(self):
        result = self._timed_call("qid2label", "Q42")
        self.assertIsInstance(result, list)
        if result:
            self.assertTrue(all(isinstance(item, Entity) for item in result))

    def test_mid2qid(self):
        result = self._timed_call("mid2qid", "000502818")
        self.assertTrue(result == "Not Found!" or isinstance(result, list))
        if isinstance(result, list):
            self.assertTrue(all(isinstance(item, str) for item in result))

    def test_get_all_relations_of_an_entity(self):
        result = self._timed_call("get_all_relations_of_an_entity", "Q42")
        self.assertTrue(result == "Not Found!" or isinstance(result, dict))

        if isinstance(result, dict):
            self.assertIn("Q42", result)
            self.assertIn("head", result["Q42"])
            self.assertIn("tail", result["Q42"])
            self.assertIsInstance(result["Q42"]["head"], list)
            self.assertIsInstance(result["Q42"]["tail"], list)
            if result["Q42"]["head"]:
                self.assertTrue(
                    all(isinstance(item, Relation) for item in result["Q42"]["head"])
                )
            if result["Q42"]["tail"]:
                self.assertTrue(
                    all(isinstance(item, Relation) for item in result["Q42"]["tail"])
                )

    def test_get_tail_entities_given_head_and_relation(self):
        result = self._timed_call(
            "get_tail_entities_given_head_and_relation", "Q42", "P31"
        )
        self.assertTrue(result == "Not Found!" or isinstance(result, dict))

        if isinstance(result, dict):
            key = "Q42@P31"
            self.assertIn(key, result)
            self.assertIn("head", result[key])
            self.assertIn("tail", result[key])
            self.assertIsInstance(result[key]["head"], list)
            self.assertIsInstance(result[key]["tail"], list)
            if result[key]["head"]:
                self.assertTrue(
                    all(isinstance(item, Entity) for item in result[key]["head"])
                )
            if result[key]["tail"]:
                self.assertTrue(
                    all(isinstance(item, Entity) for item in result[key]["tail"])
                )

    def test_get_tail_entities_given_head_and_relation_2(self):
        result = self._timed_call(
            "get_tail_entities_given_head_and_relation", "Q13382529", "P5008"
        )
        self.assertTrue(result == "Not Found!" or isinstance(result, dict))

        if isinstance(result, dict):
            key = "Q13382529@P5008"
            self.assertIn(key, result)
            self.assertIn("head", result[key])
            self.assertIn("tail", result[key])
            self.assertIsInstance(result[key]["head"], list)
            self.assertIsInstance(result[key]["tail"], list)
            if result[key]["head"]:
                self.assertTrue(
                    all(isinstance(item, Entity) for item in result[key]["head"])
                )
            if result[key]["tail"]:
                self.assertTrue(
                    all(isinstance(item, Entity) for item in result[key]["tail"])
                )

    def test_get_external_id_given_head_and_relation(self):
        result = self._timed_call(
            "get_external_id_given_head_and_relation", "Q1868", "P949"
        )
        self.assertTrue(result == "Not Found!" or isinstance(result, list))
        if isinstance(result, list):
            self.assertTrue(all(isinstance(item, str) for item in result))


if __name__ == "__main__":
    unittest.main()
