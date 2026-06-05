import os
import json
import time
import unittest
from urllib.parse import urlencode

import requests


class TestQueryServerRealServer(unittest.TestCase):
    BASE_URL = os.getenv("QUERY_SERVER_BASE_URL", "http://127.0.0.1:8000")
    session = None
    timings = []

    @classmethod
    def setUpClass(cls):
        cls.session = requests.Session()
        try:
            resp = cls.session.get(f"{cls.BASE_URL}/", timeout=10)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise unittest.SkipTest(
                f"Real server is not reachable at {cls.BASE_URL}: {exc}"
            )

    @classmethod
    def tearDownClass(cls):
        if cls.session is not None:
            cls.session.close()

        if cls.timings:
            print("\n=== API Timing Summary (ms) ===")
            for method, path, status, elapsed_ms in cls.timings:
                print(f"{method} {path} -> {status} in {elapsed_ms:.2f} ms")

    def _timed_get(self, path, params=None):
        query = f"?{urlencode(params)}" if params else ""
        display_path = f"{path}{query}"
        url = f"{self.BASE_URL}{path}"

        start = time.perf_counter()
        response = self.session.get(url, params=params, timeout=30)
        elapsed_ms = (time.perf_counter() - start) * 1000

        self.__class__.timings.append(("GET", display_path, response.status_code, elapsed_ms))
        print(f"[TIMING] GET {display_path}: {elapsed_ms:.2f} ms")

        self.assertEqual(
            response.status_code,
            200,
            msg=f"GET {display_path} failed with {response.status_code}: {response.text[:300]}",
        )

        payload = response.json()
        print(f"[RESPONSE] GET {display_path}:\n{json.dumps(payload, ensure_ascii=False, indent=2)}")
        return payload

    def _assert_triples_shape(self, data, item_keys):
        self.assertIn("triples", data)
        self.assertIsInstance(data["triples"], list)
        if data["triples"]:
            self.assertIsInstance(data["triples"][0], dict)
            for key in item_keys:
                self.assertIn(key, data["triples"][0])

    def test_root(self):
        data = self._timed_get("/")
        self.assertEqual(data, {"status": "DuckDB KG server running"})

    def test_search_qid(self):
        data = self._timed_get("/search_qid", params={"label": "Douglas Adams"})
        self.assertIn("qids", data)
        self.assertIsInstance(data["qids"], list)

    def test_search_pid(self):
        data = self._timed_get("/search_pid", params={"label": "instance of"})
        self.assertIn("pids", data)
        self.assertIsInstance(data["pids"], list)

    def test_get_plabel(self):
        data = self._timed_get("/plabel/P31")
        self.assertIn("labels", data)
        self.assertIsInstance(data["labels"], list)

    def test_get_qlabel(self):
        data = self._timed_get("/qlabel/Q42")
        self.assertIn("labels", data)
        self.assertIsInstance(data["labels"], list)

    def test_mid2qid(self):
        data = self._timed_get("/mid2qid/m.0d6lp")
        self.assertIn("qids", data)
        self.assertIsInstance(data["qids"], list)

    def test_qtriples_by_qid_tail(self):
        data = self._timed_get("/qtriples/qid_tail/Q1")
        self.assertEqual(data.get("qid_tail"), "Q1")
        self._assert_triples_shape(data, ["qid_head", "pid"])

    def test_qtriples_with_plabel_by_qid_tail(self):
        data = self._timed_get("/qtriples/qid_tail/Q1/with_plabel")
        self.assertEqual(data.get("qid_tail"), "Q1")
        self._assert_triples_shape(data, ["pid", "plabel"])

    def test_qtriples_by_qid_head(self):
        data = self._timed_get("/qtriples/qid_head/Q42")
        self.assertEqual(data.get("qid_head"), "Q42")
        self._assert_triples_shape(data, ["qid_tail", "pid"])

    def test_qtriples_with_plabel_by_qid_head(self):
        data = self._timed_get("/qtriples/qid_head/Q42/with_plabel")
        self.assertEqual(data.get("qid_head"), "Q42")
        self._assert_triples_shape(data, ["pid", "plabel"])

    def test_qtriples_by_qid_head_pid(self):
        data = self._timed_get("/qtriples/qid_head/Q42/relation/P31/with_qlabel")
        self.assertEqual(data.get("qid_head"), "Q42")
        self.assertEqual(data.get("pid"), "P31")
        self._assert_triples_shape(data, ["qid_tail", "qlabel"])

    def test_qtriples_by_qid_tail_pid(self):
        data = self._timed_get("/qtriples/qid_tail/Q1/relation/P31/with_qlabel")
        self.assertEqual(data.get("qid_tail"), "Q1")
        self.assertEqual(data.get("pid"), "P31")
        self._assert_triples_shape(data, ["qid_head", "qlabel"])

    def test_vtriples_by_qid(self):
        data = self._timed_get("/vtriples/qid/Q42")
        self.assertEqual(data.get("qid"), "Q42")
        self._assert_triples_shape(data, ["pid", "value"])

    def test_vtriples_with_plabel_by_qid(self):
        data = self._timed_get("/vtriples/qid/Q42/with_plabel")
        self.assertEqual(data.get("qid"), "Q42")
        self._assert_triples_shape(data, ["pid", "plabel"])

    def test_vtriples_by_value(self):
        data = self._timed_get("/vtriples/value/1952-03-11")
        self.assertEqual(data.get("value"), "1952-03-11")
        self._assert_triples_shape(data, ["qid", "pid"])

    def test_vtriples_by_qid_pid(self):
        data = self._timed_get("/vtriples/qid/Q42/relation/P569")
        self.assertEqual(data.get("qid"), "Q42")
        self.assertEqual(data.get("pid"), "P569")
        self.assertIn("values", data)
        self.assertIsInstance(data["values"], list)

    def test_etriples_by_qid_pid(self):
        data = self._timed_get("/etriples/qid/Q42/relation/P646")
        self.assertEqual(data.get("qid"), "Q42")
        self.assertEqual(data.get("pid"), "P646")
        self.assertIn("mids", data)
        self.assertIsInstance(data["mids"], list)


if __name__ == "__main__":
    unittest.main()
