import os
from contextlib import contextmanager
from typing import List, Optional

import duckdb
from fastapi import Body, FastAPI, HTTPException, Query
from elasticsearch import Elasticsearch
from pydantic import BaseModel
import torch
from config import base_folder, db_path
from query_server_pools import (
    DuckDBConnectionPool,
    GPUModelPool,
    env_bool,
    parse_gpu_ids,
)
from query_server_faiss import init_faiss_components, encode_query_text

# -----------------------------
# Initialize FastAPI
# -----------------------------
app = FastAPI(title="DuckDB Wikidata KG Server")


@app.on_event("shutdown")
def close_duckdb_pool_on_shutdown():
    DUCKDB_POOL.close()
    if GPU_MODEL_POOL is not None:
        GPU_MODEL_POOL.close()


DUCKDB_POOL_SIZE = int(os.getenv("DUCKDB_POOL_SIZE", "32"))
DUCKDB_POOL_ACQUIRE_TIMEOUT = float(os.getenv("DUCKDB_POOL_ACQUIRE_TIMEOUT", "30"))
DUCKDB_POOL = DuckDBConnectionPool(duckdb, db_path, pool_size=DUCKDB_POOL_SIZE)


@contextmanager
def duckdb_connection():
    with DUCKDB_POOL.connection(timeout_seconds=DUCKDB_POOL_ACQUIRE_TIMEOUT) as conn:
        yield conn

# -----------------------------
# FAISS retrieval configuration (overridable with environment variables)
# -----------------------------
FAISS_INDEX_PATH = os.path.join(base_folder, "wikidata_labels_ivfpq.faiss")
FAISS_META_PATH = os.path.join(base_folder, "wikidata_labels_ivfpq_meta.jsonl")
FAISS_EMB_BACKEND = os.getenv("FAISS_EMB_BACKEND", "flagembedding")
FAISS_MODEL_NAME = os.getenv("FAISS_MODEL_NAME", "BAAI/bge-large-en-v1.5")
FAISS_EMB_NORMALIZE = env_bool("FAISS_EMB_NORMALIZE", False, os.getenv)
FAISS_MODEL_GPU_ID = 1
FAISS_TOP_K = 50
FAISS_NPROBE = 2048

# ----------------------------
# Elasticsearch configuration
# ----------------------------
ES_URL = os.getenv("WIKIDATA_ES_URL", "http://localhost:9200")
ES_INDEX_NAME = "wikidata-entities"
ES_TOP_K = 50
es = Elasticsearch(ES_URL)

# flagembedding sentence_transformers
# BAAI/bge-large-en-v1.5 sentence-transformers/all-mpnet-base-v2
GPU_POOL_ENABLED = env_bool("GPU_POOL_ENABLED", True, os.getenv)
GPU_POOL_IDS = os.getenv("GPU_POOL_IDS", "0,1")
GPU_POOL_EMB_INSTANCES_PER_GPU = int(os.getenv("GPU_POOL_EMB_INSTANCES_PER_GPU", "2"))
GPU_POOL_RERANK_INSTANCES_PER_GPU = int(os.getenv("GPU_POOL_RERANK_INSTANCES_PER_GPU", "2"))
GPU_POOL_EMB_BACKEND = os.getenv("GPU_POOL_EMB_BACKEND", "flagembedding")
GPU_POOL_EMB_MODEL_NAME = os.getenv("GPU_POOL_EMB_MODEL_NAME", "BAAI/bge-large-en-v1.5")
GPU_POOL_EMB_NORMALIZE = env_bool("GPU_POOL_EMB_NORMALIZE", True, os.getenv)
GPU_POOL_RERANK_MODEL_NAME = os.getenv("GPU_POOL_RERANK_MODEL_NAME", "BAAI/bge-reranker-large")
GPU_POOL_RERANK_USE_FP16 = env_bool("GPU_POOL_RERANK_USE_FP16", False, os.getenv)

GPU_MODEL_POOL = None
if GPU_POOL_ENABLED:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU_POOL_ENABLED=true but CUDA is not available")
    parsed_gpu_ids = parse_gpu_ids(GPU_POOL_IDS)
    if not parsed_gpu_ids:
        raise RuntimeError("GPU_POOL_ENABLED=true but GPU_POOL_IDS is empty")

    GPU_MODEL_POOL = GPUModelPool(
        gpu_ids=parsed_gpu_ids,
        emb_instances_per_gpu=max(1, GPU_POOL_EMB_INSTANCES_PER_GPU),
        rerank_instances_per_gpu=max(1, GPU_POOL_RERANK_INSTANCES_PER_GPU),
        emb_backend=GPU_POOL_EMB_BACKEND,
        emb_model_name=GPU_POOL_EMB_MODEL_NAME,
        rerank_model_name=GPU_POOL_RERANK_MODEL_NAME,
        rerank_use_fp16=GPU_POOL_RERANK_USE_FP16,
        emb_normalize=GPU_POOL_EMB_NORMALIZE,
    )
    GPU_MODEL_POOL.startup()


@app.get("/gpu_pool/status")
def gpu_pool_status():
    return {
        "enabled": bool(GPU_MODEL_POOL is not None),
        "gpu_ids": parse_gpu_ids(GPU_POOL_IDS) if GPU_POOL_IDS else [],
        "embed_instances_per_gpu": GPU_POOL_EMB_INSTANCES_PER_GPU,
        "rerank_instances_per_gpu": GPU_POOL_RERANK_INSTANCES_PER_GPU,
        "emb_backend": GPU_POOL_EMB_BACKEND,
        "emb_normalize": GPU_POOL_EMB_NORMALIZE,
        "emb_model": GPU_POOL_EMB_MODEL_NAME,
        "rerank_model": GPU_POOL_RERANK_MODEL_NAME,
    }


class EmbedRequest(BaseModel):
    texts: List[str]


class RerankRequest(BaseModel):
    query: str
    passages: List[str]


@app.post("/gpu_pool/embed")
def gpu_pool_embed(
    payload: Optional[EmbedRequest] = Body(None),
    texts: Optional[List[str]] = Query(None),
):
    if GPU_MODEL_POOL is None:
        raise HTTPException(status_code=503, detail="GPU model pool is disabled")

    normalized_texts = payload.texts if payload is not None else texts
    normalized_texts = [str(item or "") for item in (normalized_texts or [])]
    normalized_texts = [item for item in normalized_texts if item]
    if not normalized_texts:
        raise HTTPException(status_code=422, detail="texts is required and cannot be empty")

    try:
        return GPU_MODEL_POOL.embed(normalized_texts)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/gpu_pool/rerank")
def gpu_pool_rerank(
    payload: Optional[RerankRequest] = Body(None),
    query: Optional[str] = Query(None),
    passages: Optional[List[str]] = Query(None),
):
    if GPU_MODEL_POOL is None:
        raise HTTPException(status_code=503, detail="GPU model pool is disabled")

    query_text = payload.query if payload is not None else query
    normalized_query = str(query_text or "").strip()

    raw_passages = payload.passages if payload is not None else passages
    normalized_passages = [str(item or "") for item in (raw_passages or [])]
    normalized_passages = [item for item in normalized_passages if item]

    if not normalized_query or not normalized_passages:
        raise HTTPException(status_code=422, detail="query and passages are required and cannot be empty")

    try:
        return GPU_MODEL_POOL.rerank(normalized_query, normalized_passages)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

FAISS_ENABLED = env_bool("FAISS_ENABLED", False, os.getenv)
FAISS_INDEX = None
FAISS_MODEL = None
FAISS_METADATA = None
FAISS_MODULE = None
NP_MODULE = None
FAISS_QUERY_NORMALIZE = False

if FAISS_ENABLED:
    (
        FAISS_INDEX,
        FAISS_MODEL,
        FAISS_METADATA,
        FAISS_MODULE,
        NP_MODULE,
        FAISS_QUERY_NORMALIZE,
    ) = init_faiss_components(
        index_path=FAISS_INDEX_PATH,
        meta_path=FAISS_META_PATH,
        emb_backend=FAISS_EMB_BACKEND,
        model_name=FAISS_MODEL_NAME,
        emb_normalize=FAISS_EMB_NORMALIZE,
        nprobe=FAISS_NPROBE,
        model_gpu_id=FAISS_MODEL_GPU_ID,
    )

# Optional optimizations
# conn.execute("PRAGMA threads=64")
# conn.execute("PRAGMA enable_object_cache")

# -----------------------------
# Health check
# -----------------------------
@app.get("/")
def root():
    return {"status": "DuckDB KG server running"}


# -----------------------------
# Lookup ID by label
# -----------------------------
@app.get("/search_qid")
def search_qid(label: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT qid
            FROM qlabels
            WHERE label = ?
            """,
            [label],
        ).fetchall()

    qids = [row[0] for row in result]
    return {"qids": qids}


@app.get("/search_similar_qlabel")
def search_similar_qlabel(qlabel: str):
    query_text = str(qlabel or "").strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="qlabel must not be empty")

    # Example: "South China F.C." -> "%South%China%F.C.%"
    similar_pattern = "%" + "%".join(query_text.split()) + "%"

    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT qid, label
            FROM qlabels
            WHERE label IS NOT NULL
              AND label ILIKE ?
            LIMIT 5
            """,
            [similar_pattern],
        ).fetchall()

    hits = [
        {
            "qid": row[0],
            "qlabel": row[1],
        }
        for _, row in enumerate(result, start=1)
    ]
    return hits


@app.get("/search_pid")
def search_pid(label: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT pid
            FROM plabels
            WHERE label = ?
            """,
            [label],
        ).fetchall()

    pids = [row[0] for row in result]
    return {"pids": pids}


# -----------------------------
# Lookup label by ID
# -----------------------------
@app.get("/plabel/{pid}")
def get_plabel(pid: str):

    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT label
            FROM plabels
            WHERE pid = ?
            """,
            [pid],
        ).fetchall()

    labels = [row[0] for row in result]
    return {"labels": labels}


@app.get("/qlabel/{qid}")
def get_qlabel(qid: str):

    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT label
            FROM qlabels
            WHERE qid = ?
            """,
            [qid],
        ).fetchall()

    labels = [row[0] for row in result]
    return {"labels": labels}


# -----------------------------
# Lookup QID by MID
# -----------------------------
@app.get("/mid2qid/{mid}")
def mid2qid(mid: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT qid
            FROM etriples
            WHERE mid = ?
            """,
            [mid],
        ).fetchall()

    qids = [row[0] for row in result]
    return {"qids": qids}

# -----------------------------
# Query qtriples by qid_tail
# -----------------------------
@app.get("/qtriples/qid_tail/{qid_tail}")
def qtriples_by_qid_tail(qid_tail: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT qid_head, pid
            FROM qtriples
            WHERE qid_tail = ?
            """,
            [qid_tail],
        ).fetchall()

    triples = [{"qid_head": row[0], "pid": row[1]} for row in result]
    return {"qid_tail": qid_tail, "triples": triples}

# -----------------------------
# Query qtriples/plabels by qid_tail for pid and plabel
# todo: This endpoint may need deduplication because one qid_tail can map to multiple rows with the same pid and plabel.
# -----------------------------
@app.get("/qtriples/qid_tail/{qid_tail}/with_plabel")
def qtriples_with_plabel_by_qid_tail(qid_tail: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT plabels.pid, plabels.label
            FROM qtriples
            JOIN plabels ON qtriples.pid = plabels.pid
            WHERE qid_tail = ?
            """,
            [qid_tail],
        ).fetchall()
    triples = [{"pid": row[0], "plabel": row[1]} for row in result]
    return {"qid_tail": qid_tail, "triples": triples}


# -----------------------------
# Query qtriples by qid_head
# -----------------------------
@app.get("/qtriples/qid_head/{qid_head}")
def qtriples_by_qid_head(qid_head: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT qid_tail, pid
            FROM qtriples
            WHERE qid_head = ?
            """,
            [qid_head],
        ).fetchall()

    triples = [{"qid_tail": row[0], "pid": row[1]} for row in result]
    return {"qid_head": qid_head, "triples": triples}

# -----------------------------
# Query qtriples/plabels by qid_head for pid and plabel
# -----------------------------
@app.get("/qtriples/qid_head/{qid_head}/with_plabel")
def qtriples_with_plabel_by_qid_head(qid_head: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT plabels.pid, plabels.label
            FROM qtriples
            JOIN plabels ON qtriples.pid = plabels.pid
            WHERE qid_head = ?
            """,
            [qid_head],
        ).fetchall()
    triples = [{"pid": row[0], "plabel": row[1]} for row in result]
    return {"qid_head": qid_head, "triples": triples}


# -----------------------------
# Query qtriples/qlabel by qid_head and pid for qid_tail and qlabel
# -----------------------------
@app.get("/qtriples/qid_head/{qid_head}/relation/{pid}/with_qlabel")
def qtriples_by_qid_head_pid(qid_head: str, pid: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT qid_tail, label
            FROM qtriples
            JOIN qlabels ON qtriples.qid_tail = qlabels.qid
            WHERE qid_head = ? AND qtriples.pid = ?
            """,
            [qid_head, pid],
        ).fetchall()
    triples = [{"qid_tail": row[0], "qlabel": row[1]} for row in result]
    return {"qid_head": qid_head, "pid": pid, "triples": triples}


# -----------------------------
# Query qtriples/qlabel by qid_tail and pid for qid_head
# -----------------------------
@app.get("/qtriples/qid_tail/{qid_tail}/relation/{pid}/with_qlabel")
def qtriples_by_qid_tail_pid(qid_tail: str, pid: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT qid_head, label
            FROM qtriples
            JOIN qlabels ON qtriples.qid_head = qlabels.qid
            WHERE qid_tail = ? AND pid = ?
            """,
            [qid_tail, pid],
        ).fetchall()
    triples = [{"qid_head": row[0], "qlabel": row[1]} for row in result]
    return {"qid_tail": qid_tail, "pid": pid, "triples": triples}



# -----------------------------
# Query vtriples by qid
# -----------------------------
@app.get("/vtriples/qid/{qid}")
def vtriples_by_qid(qid: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT pid, value
            FROM vtriples
            WHERE qid = ?
            """,
            [qid],
        ).fetchall()

    triples = [{"pid": row[0], "value": row[1]} for row in result]
    return {"qid": qid, "triples": triples}

# -----------------------------
# Query vtriples/plabel by qid for pid and plabel
# -----------------------------
@app.get("/vtriples/qid/{qid}/with_plabel")
def vtriples_with_plabel_by_qid(qid: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT plabels.pid, plabels.label
            FROM vtriples
            JOIN plabels ON vtriples.pid = plabels.pid
            WHERE qid = ?
            """,
            [qid],
        ).fetchall()
    triples = [{"pid": row[0], "plabel": row[1]} for row in result]
    return {"qid": qid, "triples": triples}

# -----------------------------
# Query vtriples by value
# -----------------------------
@app.get("/vtriples/value/{value}")
def vtriples_by_value(value: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT qid, pid
            FROM vtriples
            WHERE value = ?
            """,
            [value],
        ).fetchall()

    triples = [{"qid": row[0], "pid": row[1]} for row in result]
    return {"value": value, "triples": triples}



# ---------------------------------
# Query vtriples by pid and qid for value
# ---------------------------------
@app.get("/vtriples/qid/{qid}/relation/{pid}")
def vtriples_by_qid_pid(qid: str, pid: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT value
            FROM vtriples
            WHERE qid = ? AND pid = ?
            """,
            [qid, pid],
        ).fetchall()

    values = [row[0] for row in result]
    return {"qid": qid, "pid": pid, "values": values}

# ---------------------------------
# Query etriples by pid and qid for mid
# ---------------------------------
@app.get("/etriples/qid/{qid}/relation/{pid}")
def etriples_by_qid_pid(qid: str, pid: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT mid
            FROM etriples
            WHERE qid = ? AND pid = ?
            """,
            [qid, pid],
        ).fetchall()
    mids = [row[0] for row in result]
    return {"qid": qid, "pid": pid, "mids": mids}


# -----------------------------
# Query wikilinks by qid for wiki_title
# -----------------------------
@app.get("/wikilinks/qid/{qid}")
def wikilinks_by_qid(qid: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT wiki_title
            FROM wikilinks
            WHERE qid = ?
            """,
            [qid],
        ).fetchall()
    wiki_titles = [row[0] for row in result]
    return {"qid": qid, "wiki_titles": wiki_titles}


# -----------------------------
# FAISS retrieval: recall Top-20 by label
# -----------------------------
@app.get("/faiss/search")
def faiss_search_top10(label: str):
    if not FAISS_ENABLED or FAISS_INDEX is None:
        raise HTTPException(status_code=503, detail="FAISS is disabled")

    query_text = label.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="label must not be empty")

    try:
        qvec = encode_query_text(query_text, FAISS_MODEL, NP_MODULE, FAISS_MODULE, FAISS_QUERY_NORMALIZE)
        distances, indices = FAISS_INDEX.search(qvec, FAISS_TOP_K)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    hits = []
    for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        idx = int(idx)
        if idx < 0:
            continue

        item = FAISS_METADATA.get(idx)
        hits.append(
            {
                "rank": rank,
                "score": float(score),
                "qid": item.get("qid"),
                "label": item.get("label"),
            }
        )
    return hits


# -----------------------------
# Description retrieval: query description by qid
# -----------------------------
@app.get("/description/qid/{qid}")
def description_by_qid(qid: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT description
            FROM descriptions
            WHERE qid = ?
            """,
            [qid],
        ).fetchall()

    descriptions = [row[0] for row in result]
    return {"qid": qid, "descriptions": descriptions}


# -----------------------------
# Elasticsearch retrieval: recall Top-20 by label
# -----------------------------
@app.get("/es/search")
def es_search_top10(text: str):
    query_text = text.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="text must not be empty")

    try:
        match_res = es.search(
            index=ES_INDEX_NAME,
            query={
                "multi_match": {
                    "query": query_text,
                    "fields": ["name^2", "description", "aliases"],
                }
            },
            size=ES_TOP_K,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    hits = []
    raw_hits = match_res.get("hits", {}).get("hits", [])
    for rank, hit in enumerate(raw_hits, start=1):
        source = hit.get("_source", {}) if isinstance(hit, dict) else {}
        hits.append(
            {
                "rank": rank,
                "score": float(hit.get("_score", 0.0)) if isinstance(hit, dict) else 0.0,
                "qid": source.get("qid"),
                "label": source.get("label"),
                "description": source.get("description"),
                "aliases": source.get("aliases"),
            }
        )
    return hits
    

# -----------------------------
# Query wikilinks by qid for wiki_title and text
# -----------------------------
@app.get("/wikilinks/qid/text/{qid}")
def wiki_by_qid(qid: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT wiki_title, text
            FROM wikilinks
            WHERE qid = ?
            """,
            [qid],
        ).fetchall()
    wiki_titles = [row[0] for row in result]
    texts = [row[1] for row in result]
    return {"qid": qid, "wiki_titles": wiki_titles, "texts": texts}


# -------------------------------
# Query aliases by qid
# -------------------------------
@app.get("/aliases/qid/{qid}")
def aliases_by_qid(qid: str):
    with duckdb_connection() as conn:
        result = conn.execute(
            """
            SELECT alias
            FROM aliases
            WHERE qid = ?
            """,
            [qid],
        ).fetchall()
    aliases = [row[0] for row in result]
    return {"qid": qid, "aliases": aliases}