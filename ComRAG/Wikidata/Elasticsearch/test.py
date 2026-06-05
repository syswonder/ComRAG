import argparse
import json
import os
import sys
import unittest

from elasticsearch import Elasticsearch


INDEX_NAME = os.getenv("WIKIDATA_ES_INDEX", "wikidata-entities")


def _to_printable_response(resp):
    if hasattr(resp, "body"):
        return resp.body
    if hasattr(resp, "to_dict"):
        return resp.to_dict()
    return resp

class TestQueryIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.es = Elasticsearch("http://localhost:9200")
        cls.es.info()
        cls.index_name = INDEX_NAME

    def test_query_existing_index(self):
        self.assertTrue(
            self.es.indices.exists(index=self.index_name),
            f"Index does not exist: {self.index_name}",
        )

        # Exact query on label.keyword
        term_res = self.es.search(
            index=self.index_name,
            query={"term": {"label.keyword": "Jack Bauer"}},
        )
        print("\n[ES term query response]")
        print(json.dumps(_to_printable_response(term_res), ensure_ascii=False, indent=2, default=str))
        self.assertGreaterEqual(term_res["hits"]["total"]["value"], 1)

        # Full-text query on aliases
        match_res = self.es.search(
            index=self.index_name,
            query= {
                "multi_match": {
                    "query": "Fosgaard", 
                    "fields": ["name^2", "description", "aliases"]
                }
            },
        )
        print("\n[ES match query response]")
        print(json.dumps(_to_printable_response(match_res), ensure_ascii=False, indent=2, default=str))

        self.assertGreaterEqual(match_res["hits"]["total"]["value"], 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--index-name", default=INDEX_NAME)
    args, remaining = parser.parse_known_args()
    INDEX_NAME = args.index_name

    unittest.main(argv=[sys.argv[0], *remaining])
