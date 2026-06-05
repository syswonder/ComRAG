import itertools
import xmlrpc.client
import typing as tp
import requests
from bs4 import BeautifulSoup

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
    def __init__(self, url: str):
        self.url = url

    @staticmethod
    def _non_empty_list_or_not_found(values):
        if not isinstance(values, list) or len(values) == 0:
            return "Not Found!"
        return values

    def label2qid(self, label: str) -> tp.List[Entity]:
        try:
            response = requests.get(f"{self.url}/search_qid", params={"label": label})
            response.raise_for_status()
            data = response.json()
            qids = self._non_empty_list_or_not_found(data.get("qids"))
            if qids == "Not Found!":
                return "Not Found!"
            return [Entity(qid=qid, label=label) for qid in qids]
        except requests.exceptions.RequestException:
            return "Not Found!"

    def label2pid(self, label: str) -> tp.List[Relation]:
        try:
            response = requests.get(f"{self.url}/search_pid", params={"label": label})
            response.raise_for_status()
            data = response.json()
            pids = self._non_empty_list_or_not_found(data.get("pids"))
            if pids == "Not Found!":
                return "Not Found!"
            return [Relation(pid=pid, label=label) for pid in pids]
        except requests.exceptions.RequestException:
            return "Not Found!"

    def pid2label(self, pid: str) -> tp.List[Relation]:
        try:
            response = requests.get(f"{self.url}/plabel/{pid}")
            response.raise_for_status()
            data = response.json()
            labels = self._non_empty_list_or_not_found(data.get("labels"))
            if labels == "Not Found!":
                return "Not Found!"
            return [Relation(pid=pid, label=label) for label in labels]
        except requests.exceptions.RequestException:
            return "Not Found!"

    def qid2label(self, qid: str) -> tp.List[Entity]:
        try:
            response = requests.get(f"{self.url}/qlabel/{qid}")
            response.raise_for_status()
            data = response.json()
            labels = self._non_empty_list_or_not_found(data.get("labels"))
            if labels == "Not Found!":
                return "Not Found!"
            return [Entity(qid=qid, label=label) for label in labels]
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

    def get_all_relations_of_an_entity(
        self, entity_qid: str
    ) -> tp.Dict[str, tp.Dict[str, tp.List[Relation]]]:
        result = {}
        # head: Relations where the entity appears as subject
        try:
            resp_head = requests.get(f"{self.url}/qtriples/qid_head/{entity_qid}/with_plabel")
            resp_head.raise_for_status()
            data_head = resp_head.json()
            head_relations = [Relation(pid=triple["pid"], label=triple["plabel"]) for triple in data_head.get("triples", [])]
        except Exception:
            head_relations = []

        try:
            resp_head = requests.get(f"{self.url}/vtriples/qid/{entity_qid}/with_plabel")
            resp_head.raise_for_status()
            data_head = resp_head.json()
            head_relations.extend([Relation(pid=triple["pid"], label=triple["plabel"]) for triple in data_head.get("triples", [])])
        except Exception:
            head_relations = []

        # tail: Relations where the entity appears as object
        try:
            resp_tail = requests.get(f"{self.url}/qtriples/qid_tail/{entity_qid}/with_plabel")
            resp_tail.raise_for_status()
            data_tail = resp_tail.json()
            tail_relations = [Relation(pid=triple["pid"], label=triple["plabel"]) for triple in data_tail.get("triples", [])]
        except Exception:
            tail_relations = []

        result[entity_qid] = {
            "head": head_relations,
            "tail": tail_relations
        }
        if len(head_relations) == 0 and len(tail_relations) == 0:
            return "Not Found!"
        return result

    def get_tail_entities_given_head_and_relation(
        self, qid: str, relation_pid: str
    ) -> tp.Dict[str, tp.List]:
        key = f"{qid}@{relation_pid}"
        result = {
            key: {
                "head": [],
                "tail": []
            }
        }
        url_tail = f"{self.url}/qtriples/qid_head/{qid}/relation/{relation_pid}/with_qlabel"
        resp = requests.get(url_tail)
        resp.raise_for_status()

        data = resp.json()

        for item in data.get("triples", []):
            result[key]["tail"].append(
                Entity(qid=item["qid_tail"], label=item["qlabel"])
            )
        url_head = f"{self.url}/qtriples/qid_tail/{qid}/relation/{relation_pid}/with_qlabel"
        resp = requests.get(url_head)
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("triples", []):
            result[key]["head"].append(
                Entity(qid=item["qid_head"], label=item["qlabel"])
            )
        if len(result[key]["head"]) == 0 and len(result[key]["tail"]) == 0:
            return "Not Found!"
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
                print('wikipedia_url  ' + wikipedia_url)

                response = requests.get(wikipedia_url, headers={'Connection': 'close'}, timeout=180)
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
            print(f"Error fetching Wikipedia page: {e}")
            return "Not Found!"

import time
import typing as tp
from concurrent.futures import ThreadPoolExecutor


# Adapter for the ComRAG query format; provides a pseudo multi-server query client.
class MultiServerWikidataQueryClient:
    def __init__(self, url: str):
        self.client = WikidataQueryClient(url)
       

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
        # start_time = time.perf_counter()
        futures = [
            self.executor.submit(getattr(client, method), *args) for client in self.clients
        ]
      
        is_dict_return = method in [
            "get_all_relations_of_an_entity",
            "get_tail_entities_given_head_and_relation",
        ]
        results = [f.result() for f in futures]
        # end_time = time.perf_counter()
      

        # start_time = time.perf_counter()
        real_results = (
            set() if not is_dict_return else {"head": [], "tail": []}
        )
        for res in results:
            if isinstance(res, str) and res == "Not Found!":
                continue
            elif isinstance(res, tp.List):
                if len(res) == 0:
                    continue
                if isinstance(res[0], tp.List):
                    res_flattened = itertools.chain(*res)
                    real_results.update(res_flattened)
                    continue
                real_results.update(res)
            elif is_dict_return:
                real_results["head"].extend(res["head"])
                real_results["tail"].extend(res["tail"])
            else:
                real_results.add(res)
        # end_time = time.perf_counter()

        return real_results if len(real_results) > 0 else "Not Found!"


import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Query Wikidata with a single server address.')
    parser.add_argument('addr', help='Server address')
    args = parser.parse_args()
    
    server_addr = args.addr
    print(f"Server address: {server_addr}")
    wiki_client = MultiServerWikidataQueryClient(server_addr)
    wiki_client.test_connections()



