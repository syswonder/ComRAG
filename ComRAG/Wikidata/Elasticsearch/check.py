from elasticsearch import Elasticsearch

es = Elasticsearch("http://localhost:9200")

try:
    info = es.info()
    print("Connected to Elasticsearch.")
except Exception as e:
    print("Failed to connect to Elasticsearch:", e)
    exit(1)

index_name = "test-index"

try:
    if not es.indices.exists(index=index_name):
        es.indices.create(index=index_name)
        print(f"Index '{index_name}' created")
    else:
        print(f"Index '{index_name}' already exists")

    # Insert documents.
    docs = [{"name": "Alice", "age": 25}, {"name": "Bob", "age": 30}]
    for doc in docs:
        es.index(index=index_name, document=doc)

    # Refresh index.
    es.indices.refresh(index=index_name)
    print("Documents inserted and index refreshed")

    # Query documents.
    res = es.search(index=index_name, query={"match_all": {}})
    print("Query results:")
    for hit in res['hits']['hits']:
        print(hit['_source'])

finally:
    if es.indices.exists(index=index_name):
        es.indices.delete(index=index_name)
        print(f"Index '{index_name}' deleted; test state restored")
