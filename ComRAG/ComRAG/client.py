import itertools
import xmlrpc.client
import typing as tp
import requests
from bs4 import BeautifulSoup
from dataclasses import dataclass
from utils import print_indented
import json
@dataclass
class Entity:
    qid: str
    label: str

@dataclass
class Relation:
    pid: str
    label: str

def format_entity_name_for_wikipedia(entity_name):
    return entity_name.replace(' ', '_')


class WikidataQueryClient:
    def __init__(self, url: str, wiki_http_proxy: str = ""):
        self.url = url
        proxy_value = str(wiki_http_proxy or "").strip()
        self.requests_proxies = {
            "http": proxy_value,
            "https": proxy_value,
        } if proxy_value else None

    @staticmethod
    def _non_empty_list_or_not_found(values):
        if not isinstance(values, list) or len(values) == 0:
            return "Not Found!"
        return values

    def label2qid(self, label: str) -> tp.List[str]:
        try:
            response = requests.get(f"{self.url}/search_qid", params={"label": label})
            response.raise_for_status()
            data = response.json()
            qids = self._non_empty_list_or_not_found(data.get("qids"))
            if qids == "Not Found!":
                return "Not Found!"
            return qids
        except requests.exceptions.RequestException:
            return "Not Found!"

    def label2pid(self, label: str) -> tp.List[str]:
        try:
            response = requests.get(f"{self.url}/search_pid", params={"label": label})
            response.raise_for_status()
            data = response.json()
            pids = self._non_empty_list_or_not_found(data.get("pids"))
            if pids == "Not Found!":
                return "Not Found!"
            return pids
        except requests.exceptions.RequestException:
            return "Not Found!"

    def pid2label(self, pid: str) -> str:
        try:
            response = requests.get(f"{self.url}/plabel/{pid}")
            response.raise_for_status()
            data = response.json()
            labels = self._non_empty_list_or_not_found(data.get("labels"))
            if labels == "Not Found!":
                return "Not Found!"
            if len(labels) > 1:
                print(f"Warning: Multiple labels found for PID {pid}. Returning the first one.")
            return [labels[0]]
        except requests.exceptions.RequestException:
            return "Not Found!"

    def qid2label(self, qid: str) -> str:
        try:
            response = requests.get(f"{self.url}/qlabel/{qid}")
            response.raise_for_status()
            data = response.json()
            labels = self._non_empty_list_or_not_found(data.get("labels"))
            if labels == "Not Found!":
                return "Not Found!"
            if len(labels) > 1:
                print(f"Warning: Multiple labels found for QID {qid}. Returning the first one.")
            return [labels[0]]
        except requests.exceptions.RequestException:
            return "Not Found!"

    def mid2qid(self, mid: str) -> tp.List[str]:
        try:
            response = requests.get(f"{self.url}/mid2qid/{mid}")
            response.raise_for_status()
            data = response.json()
            return self._non_empty_list_or_not_found(data.get("qids"))
        except requests.exceptions.RequestException:
            return "Not Found!"

    def get_tail_values_given_head_and_relation(
        self, head_qid: str, relation_pid: str
    ) -> tp.List[str]:
        url = f"{self.url}/vtriples/qid/{head_qid}/relation/{relation_pid}"
        try:
            resp = requests.get(url)
            resp.raise_for_status()
            data = resp.json()
            return self._non_empty_list_or_not_found(data.get("values"))
        except requests.exceptions.RequestException:
            return "Not Found!"

    def get_all_relations_of_an_entity(
        self, entity_qid: str
    ) -> tp.Dict[str, tp.List[Relation]]:
        def deduplicate_relations(relations: tp.List[Relation]) -> tp.List[Relation]:
            seen = set()
            deduplicated = []
            for relation in relations:
                key = (relation.pid, relation.label)
                if key in seen:
                    continue
                seen.add(key)
                deduplicated.append(relation)
            return deduplicated

        result = {}
        head_relations = []
        tail_relations = []
        # head: Relations where the entity appears as subject
        try:
            resp_head = requests.get(f"{self.url}/qtriples/qid_head/{entity_qid}/with_plabel")
            resp_head.raise_for_status()
            data_head = resp_head.json()
            head_relations.extend([Relation(pid=triple["pid"], label=triple["plabel"]) for triple in data_head.get("triples", [])])
        except Exception:
            pass

        try:
            resp_head = requests.get(f"{self.url}/vtriples/qid/{entity_qid}/with_plabel")
            resp_head.raise_for_status()
            data_head = resp_head.json()
            head_relations.extend([Relation(pid=triple["pid"], label=triple["plabel"]) for triple in data_head.get("triples", [])])
        except Exception:
            pass

        head_relations = deduplicate_relations(head_relations)

        # tail: Relations where the entity appears as object
        try:
            resp_tail = requests.get(f"{self.url}/qtriples/qid_tail/{entity_qid}/with_plabel")
            resp_tail.raise_for_status()
            data_tail = resp_tail.json()
            tail_relations.extend([Relation(pid=triple["pid"], label=triple["plabel"]) for triple in data_tail.get("triples", [])])
        except Exception:
            pass

        tail_relations = deduplicate_relations(tail_relations)

        result["head"] = head_relations
        result["tail"] = tail_relations
        # print(f"get_all_relations_of_an_entity: head_relations={len(head_relations)}, tail_relations={len(tail_relations)}")
        if len(head_relations) == 0 and len(tail_relations) == 0:
            print(f"Warning: No relations found for entity {entity_qid}.")
        return result

    def get_tail_entities_given_head_and_relation(
        self, qid: str, relation_pid: str
    ) -> tp.Dict[str, tp.List]:
        key = f"{qid}@{relation_pid}"
        result = {
            "head": [],
            "tail": []
        }
        url_tail = f"{self.url}/qtriples/qid_head/{qid}/relation/{relation_pid}/with_qlabel"
        resp = requests.get(url_tail)
        resp.raise_for_status()

        data = resp.json()

        for item in data.get("triples", []):
            result["tail"].append(
                Entity(qid=item["qid_tail"], label=item["qlabel"])
            )
        url_head = f"{self.url}/qtriples/qid_tail/{qid}/relation/{relation_pid}/with_qlabel"
        resp = requests.get(url_head)
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("triples", []):
            result["head"].append(
                Entity(qid=item["qid_head"], label=item["qlabel"])
            )
        return result

    def get_external_id_given_head_and_relation(
        self, head_qid: str, relation_pid: str
    ) -> tp.List[str]:
        url = f"{self.url}/etriples/qid/{head_qid}/relation/{relation_pid}"
        try:
            resp = requests.get(url)
            resp.raise_for_status()
            data = resp.json()
            return self._non_empty_list_or_not_found(data.get("mids"))
        except requests.exceptions.RequestException:
            return "Not Found!"


    def get_wikipedia_page(self, ent_dict, section: str = None) -> str:
        try:
            if ent_dict.get('name') and ent_dict['name'] != "Not Found!":
                entity_name = format_entity_name_for_wikipedia(ent_dict['name'])
            elif ent_dict['id'] != 'None':
                qid = ent_dict['id']
                entity_name = self.server.get_wikipedia_link(qid)
                entity_name = entity_name[0]
            else:
                return "Not Found!"

            if entity_name == "Not Found!":
                return "Not Found!"
            else:
                wikipedia_url = 'https://en.wikipedia.org/wiki/{}'.format(entity_name)
                print_indented('[Wiki] ' + wikipedia_url)

                request_kwargs = {
                    "headers": {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/120.0 Safari/537.36",
                "Connection": "close"
                },
                    "timeout": 180,
                }
                if self.requests_proxies is not None:
                    request_kwargs["proxies"] = self.requests_proxies

                response = requests.get(wikipedia_url, **request_kwargs)
                response.raise_for_status()  

                soup = BeautifulSoup(response.content, "html.parser")
                content_div = soup.find("div", {"id": "bodyContent"})

                # Remove script and style elements
                for script_or_style in content_div.find_all(["script", "style"]):
                    script_or_style.decompose()

                if section:
                    header = content_div.find(
                        lambda tag: tag.name == "h2" and section in tag.get_text()
                    )
                    if header:
                        content = ""
                        for sibling in header.find_next_siblings():
                            if sibling.name == "h2":
                                break
                            content += sibling.get_text()
                        return content.strip()
                    else:
                        return f"Section '{section}' not found."

                summary_content = ""
                for element in content_div.find_all(recursive=False):
                    if element.name == "h2":
                        break
                    summary_content += element.get_text()

                return summary_content.strip()
        
        except requests.exceptions.RequestException as e:
            print_indented(f"Error fetching Wikipedia page: {e}")
            return "Not Found!"
    
    def get_wikipedia_link(self, qid: str) -> str:
        try:
            response = requests.get(f"{self.url}/wikilinks/qid/{qid}")
            response.raise_for_status()
            data = response.json()
            wiki_titles = self._non_empty_list_or_not_found(data.get("wiki_titles"))
            if wiki_titles == "Not Found!":
                return "Not Found!"
            return wiki_titles[0]
        except requests.exceptions.RequestException:
            return "Not Found!"

    def get_wikipedia(self, qid: str):
        try:
            response = requests.get(f"{self.url}/wikilinks/qid/text/{qid}")
            response.raise_for_status()
            data = response.json()
            wiki_titles = self._non_empty_list_or_not_found(data.get("wiki_titles"))
            wiki_texts = self._non_empty_list_or_not_found(data.get("texts"))

            if wiki_titles == "Not Found!" or wiki_texts == "Not Found!":
                return "Not Found!"

            def flatten_texts(items):
                result = []
                if isinstance(items, list):
                    for sub in items:
                        result.extend(flatten_texts(sub))
                else:
                    text = str(items or "").strip()
                    if text:
                        result.append(text)
                return result

            wiki_texts = json.loads(wiki_texts[0])
            flattened_texts = flatten_texts(wiki_texts)

            if not flattened_texts:
                return "Not Found!"
                
            return {
                "wiki_name": wiki_titles[0],
                "text": "\n\n".join(flattened_texts),
            }
        except requests.exceptions.RequestException:
            return "Not Found!"


    def get_entity_using_vector_search(self, query: str, top_n: int = 10) -> tp.Dict[str, str]:
        query_text = str(query or "").strip()
        if not query_text or top_n <= 0:
            return {}

        try:
            response = requests.get(
                f"{self.url}/faiss/search",
                params={"label": query_text},
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            hits = data

        except (requests.exceptions.RequestException, ValueError):
            return {}

        entities: tp.Dict[str, str] = {}
        for item in hits or []:
            if len(entities) >= top_n:
                break
            if not isinstance(item, dict):
                continue

            qid = item.get("qid")
            raw_label = item.get("label")
            label = raw_label.strip()
            if ":" in label:
                label = label.rsplit(":", 1)[0].strip()
            if qid not in entities:
                entities[qid] = label
        return entities

    def get_entity_using_BM25_search(self, query: str, top_n: int = 10):
        query_text = str(query or "").strip()
        if not query_text or top_n <= 0:
            return {}
        try:
            response = requests.get(
                f"{self.url}/es/search",
                params={"text": query_text},
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            hits = data if isinstance(data, list) else data.get("hits", [])
        except (requests.exceptions.RequestException, ValueError, AttributeError):
            return {}

        entities: tp.Dict[str, str] = {}
        for item in hits or []:
            if len(entities) >= top_n:
                break
            if not isinstance(item, dict):
                continue

            qid = item.get("qid")
            raw_label = item.get("label")
            if not isinstance(qid, str) or not qid.startswith("Q"):
                continue
            if not isinstance(raw_label, str):
                continue

            label = raw_label.strip()
            if not label:
                continue
            if qid not in entities:
                entities[qid] = label

        return entities
    
    def get_description(self, qid: str) -> str:
        try:
            response = requests.get(f"{self.url}/description/qid/{qid}")
            response.raise_for_status()
            data = response.json()
            descriptions = self._non_empty_list_or_not_found(data.get("descriptions"))
            if descriptions == "Not Found!":
                return ""
            if len(descriptions) > 1:
                print(f"Warning: Multiple descriptions found for QID {qid}. Returning the first one.")
            return descriptions[0]
        except requests.exceptions.RequestException:
            return ""

    def get_aliases(self, qid: str) -> tp.List[str]:
        try:
            response = requests.get(f"{self.url}/aliases/qid/{qid}")
            response.raise_for_status()
            data = response.json()
            aliases = self._non_empty_list_or_not_found(data.get("aliases"))
            if aliases == "Not Found!":
                return []
            return aliases
        except requests.exceptions.RequestException:
            return []

    def get_gpu_pool_status(self):
        try:
            response = requests.get(f"{self.url}/gpu_pool/status", timeout=30)
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, dict) else {}
        except (requests.exceptions.RequestException, ValueError):
            return {}

    def gpu_pool_embed(self, texts: tp.List[str], timeout: int = 120):
        normalized_texts = [str(text or "") for text in texts or []]
        normalized_texts = [text for text in normalized_texts if text]
        if not normalized_texts:
            return []

        def parse_embeddings(response):
            data = response.json()
            if not isinstance(data, dict):
                return []
            embeddings = data.get("embeddings", [])
            return embeddings if isinstance(embeddings, list) else []

        # Preferred path: send texts in JSON body to avoid oversized URL query strings.
        try:
            response = requests.post(
                f"{self.url}/gpu_pool/embed",
                json={"texts": normalized_texts},
                timeout=timeout,
            )
            response.raise_for_status()
            return parse_embeddings(response)
        except (requests.exceptions.RequestException, ValueError):
            pass

        # Backward-compatible fallback for legacy servers expecting query params.
        query_params = [("texts", text) for text in normalized_texts]
        try:
            response = requests.post(
                f"{self.url}/gpu_pool/embed",
                params=query_params,
                timeout=timeout,
            )
            response.raise_for_status()
            return parse_embeddings(response)
        except (requests.exceptions.RequestException, ValueError):
            return []

    def gpu_pool_rerank(self, query: str, passages: tp.List[str], timeout: int = 120):
        query_text = str(query or "").strip()
        normalized_passages = [str(passage or "") for passage in passages or []]
        normalized_passages = [passage for passage in normalized_passages if passage]
        if not query_text or not normalized_passages:
            return []

        def parse_scores(response):
            data = response.json()
            if not isinstance(data, dict):
                return []
            scores = data.get("scores", [])
            if not isinstance(scores, list):
                return []
            return [float(score) for score in scores]

        # Preferred path: send query/passages in JSON body.
        try:
            response = requests.post(
                f"{self.url}/gpu_pool/rerank",
                json={"query": query_text, "passages": normalized_passages},
                timeout=timeout,
            )
            response.raise_for_status()
            return parse_scores(response)
        except (requests.exceptions.RequestException, ValueError, TypeError):
            pass

        # Backward-compatible fallback for legacy servers expecting query params.
        query_params = [("query", query_text)] + [("passages", passage) for passage in normalized_passages]
        try:
            response = requests.post(
                f"{self.url}/gpu_pool/rerank",
                params=query_params,
                timeout=timeout,
            )
            response.raise_for_status()
            return parse_scores(response)
        except (requests.exceptions.RequestException, ValueError, TypeError):
            return []
    
    

import time


# Adapter for the ComRAG query format; provides a pseudo multi-server query client.
class MultiServerWikidataQueryClient:
    def __init__(self, url: str, wiki_http_proxy: str = ""):
        self.client = WikidataQueryClient(url, wiki_http_proxy=wiki_http_proxy)
       

    def test_connections(self):
        def test_url(client):
            try:
                response = requests.get(f"{client.url}/")
                return response.status_code == 200
            except Exception as e:
                print(f"Failed to connect to {client.url}. Error: {str(e)}")
                return False

        start_time = time.perf_counter()
        ans = test_url(self.client)
        end_time = time.perf_counter()
        print(f"Testing connections took {end_time - start_time} seconds")
       
        if not ans:
            raise Exception("Failed to connect to the server")
        else:
            print("Successfully connected to the server")

   
    
    def query_all(self, method, *args):
        # Single-server mode: call the only client directly in the current process.
        query_method = getattr(self.client, method)
        return query_method(*args)


import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Query Wikidata with a single server address.')
    parser.add_argument('addr', help='Server address')
    args = parser.parse_args()
    
    server_addr = args.addr
    print(f"Server address: {server_addr}")
    wiki_client = MultiServerWikidataQueryClient(server_addr)
    wiki_client.test_connections()



