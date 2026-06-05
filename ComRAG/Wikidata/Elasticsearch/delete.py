import argparse

from elasticsearch import Elasticsearch


def delete_index(es: Elasticsearch, index_name: str) -> None:
    if not es.indices.exists(index=index_name):
        print(f"Index does not exist: {index_name}")
        return

    es.indices.delete(index=index_name)
    print(f"Index deleted: {index_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete an Elasticsearch index")
    parser.add_argument("--index", required=True, help="Index name to delete")
    parser.add_argument("--host", default="http://localhost:9200", help="Elasticsearch address")
    args = parser.parse_args()

    es = Elasticsearch(args.host)
    try:
        es.info()
    except Exception as exc:
        raise RuntimeError(f"Failed to connect to Elasticsearch: {exc}") from exc

    delete_index(es=es, index_name=args.index)


if __name__ == "__main__":
    main()
