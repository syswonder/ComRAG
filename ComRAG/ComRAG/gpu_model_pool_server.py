import argparse
import asyncio
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from queue import Queue
from typing import Any, Dict, List

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class EmbedRequest(BaseModel):
    texts: List[str] = Field(default_factory=list)


class RerankRequest(BaseModel):
    query: str
    passages: List[str] = Field(default_factory=list)


@dataclass
class InferenceTask:
    payload: Dict[str, Any]
    future: Future


class ModelSlot:
    def __init__(self, slot_id: str, model_type: str, model: Any, gpu_id: int):
        self.slot_id = slot_id
        self.model_type = model_type
        self.model = model
        self.gpu_id = gpu_id


class OrderedInferencePool:
    def __init__(self, model_type: str, slots: List[ModelSlot]):
        self.model_type = model_type
        self.slots = slots
        self.request_queue: Queue = Queue()
        self.available_slot_queue: Queue = Queue()
        self.executor = ThreadPoolExecutor(max_workers=len(slots))
        self._stop_event = threading.Event()
        self._dispatcher_thread = threading.Thread(target=self._dispatch_loop, daemon=True)

        for idx, _ in enumerate(self.slots):
            self.available_slot_queue.put(idx)

        self._dispatcher_thread.start()

    def submit(self, payload: Dict[str, Any]) -> Future:
        future = Future()
        self.request_queue.put(InferenceTask(payload=payload, future=future))
        return future

    def _dispatch_loop(self):
        while not self._stop_event.is_set():
            task = self.request_queue.get()
            if task is None:
                return

            slot_index = self.available_slot_queue.get()
            self.executor.submit(self._run_task_on_slot, slot_index, task)

    def _run_task_on_slot(self, slot_index: int, task: InferenceTask):
        slot = self.slots[slot_index]
        try:
            result = self._infer(slot, task.payload)
            task.future.set_result(result)
        except Exception as exc:
            task.future.set_exception(exc)
        finally:
            self.available_slot_queue.put(slot_index)

    def _infer(self, slot: ModelSlot, payload: Dict[str, Any]) -> Dict[str, Any]:
        started_at = time.time()

        if self.model_type == "embed":
            texts = payload.get("texts", [])
            embeddings = slot.model.encode(texts)
            return {
                "slot_id": slot.slot_id,
                "gpu_id": slot.gpu_id,
                "latency_sec": round(time.time() - started_at, 4),
                "embeddings": embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings,
            }

        if self.model_type == "rerank":
            query = str(payload.get("query", "") or "").strip()
            passages = payload.get("passages", [])
            pairs = [[query, str(passage or "")] for passage in passages]
            scores = slot.model.compute_score(pairs)
            if not isinstance(scores, list):
                scores = [scores]
            return {
                "slot_id": slot.slot_id,
                "gpu_id": slot.gpu_id,
                "latency_sec": round(time.time() - started_at, 4),
                "scores": [float(item) for item in scores],
            }

        raise ValueError(f"Unsupported model_type: {self.model_type}")

    def shutdown(self):
        self._stop_event.set()
        self.request_queue.put(None)
        self._dispatcher_thread.join(timeout=2)
        self.executor.shutdown(wait=True)


class GPUModelPoolService:
    def __init__(
        self,
        gpu_ids: List[int],
        emb_instances_per_gpu: int,
        rerank_instances_per_gpu: int,
        emb_backend: str,
        emb_model_name: str,
        rerank_model_name: str,
        emb_normalize: bool,
        use_fp16: bool,
    ):
        self.gpu_ids = gpu_ids
        self.emb_instances_per_gpu = emb_instances_per_gpu
        self.rerank_instances_per_gpu = rerank_instances_per_gpu
        self.emb_backend = str(emb_backend or "flagembedding").strip().lower()
        self.emb_model_name = emb_model_name
        self.rerank_model_name = rerank_model_name
        self.emb_normalize = bool(emb_normalize)
        self.use_fp16 = use_fp16

        self.embed_pool = None
        self.rerank_pool = None

    @staticmethod
    def _load_embed_model(model_name: str, gpu_id: int, backend: str, normalize: bool):
        backend = str(backend or "flagembedding").strip().lower()
        if backend in {"flagembedding", "flag"}:
            from FlagEmbedding import FlagModel

            try:
                return FlagModel(model_name, use_fp16=False, device=f"cuda:{gpu_id}")
            except TypeError:
                torch.cuda.set_device(gpu_id)
                return FlagModel(model_name, use_fp16=False)

        if backend in {"sentence_transformers", "sentence-transformers", "st"}:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Missing dependency for sentence-transformers backend. Please install sentence-transformers."
                ) from exc

            class _SentenceTransformerEmbedder:
                def __init__(self, model, use_normalize: bool):
                    self._model = model
                    self._normalize = use_normalize

                def encode(self, texts: List[str]):
                    return self._model.encode(
                        texts,
                        batch_size=32,
                        normalize_embeddings=self._normalize,
                        convert_to_numpy=True,
                    )

            model = SentenceTransformer(model_name, device=f"cuda:{gpu_id}")
            return _SentenceTransformerEmbedder(model=model, use_normalize=normalize)

        raise ValueError(f"Unsupported embedding backend: {backend}")

    @staticmethod
    def _load_rerank_model(model_name: str, gpu_id: int, use_fp16: bool):
        from FlagEmbedding import FlagReranker

        try:
            return FlagReranker(model_name, use_fp16=use_fp16, device=f"cuda:{gpu_id}")
        except TypeError:
            torch.cuda.set_device(gpu_id)
            return FlagReranker(model_name, use_fp16=use_fp16)

    def startup(self):
        embed_slots: List[ModelSlot] = []
        rerank_slots: List[ModelSlot] = []

        for gpu_id in self.gpu_ids:
            for idx in range(self.emb_instances_per_gpu):
                slot_id = f"embed-gpu{gpu_id}-{idx}"
                model = self._load_embed_model(self.emb_model_name, gpu_id, self.emb_backend, self.emb_normalize)
                embed_slots.append(ModelSlot(slot_id=slot_id, model_type="embed", model=model, gpu_id=gpu_id))
                print(f"Loaded {slot_id}: {self.emb_model_name}")

            for idx in range(self.rerank_instances_per_gpu):
                slot_id = f"rerank-gpu{gpu_id}-{idx}"
                model = self._load_rerank_model(self.rerank_model_name, gpu_id, self.use_fp16)
                rerank_slots.append(ModelSlot(slot_id=slot_id, model_type="rerank", model=model, gpu_id=gpu_id))
                print(f"Loaded {slot_id}: {self.rerank_model_name}")

        self.embed_pool = OrderedInferencePool(model_type="embed", slots=embed_slots)
        self.rerank_pool = OrderedInferencePool(model_type="rerank", slots=rerank_slots)

    def shutdown(self):
        if self.embed_pool is not None:
            self.embed_pool.shutdown()
        if self.rerank_pool is not None:
            self.rerank_pool.shutdown()


def create_app(pool_service: GPUModelPoolService) -> FastAPI:
    app = FastAPI(title="GPU Model Pool Service")

    @app.on_event("startup")
    def _on_startup():
        pool_service.startup()

    @app.on_event("shutdown")
    def _on_shutdown():
        pool_service.shutdown()

    @app.get("/")
    def root():
        return {
            "status": "ok",
            "gpu_ids": pool_service.gpu_ids,
            "embed_instances_per_gpu": pool_service.emb_instances_per_gpu,
            "rerank_instances_per_gpu": pool_service.rerank_instances_per_gpu,
        }

    @app.post("/embed")
    async def embed(req: EmbedRequest):
        texts = [str(text or "") for text in req.texts]
        if not texts:
            raise HTTPException(status_code=400, detail="texts must not be empty")

        future = pool_service.embed_pool.submit({"texts": texts})
        try:
            result = await asyncio.wrap_future(future)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return result

    @app.post("/rerank")
    async def rerank(req: RerankRequest):
        query = str(req.query or "").strip()
        passages = [str(passage or "") for passage in req.passages]
        if not query:
            raise HTTPException(status_code=400, detail="query must not be empty")
        if not passages:
            raise HTTPException(status_code=400, detail="passages must not be empty")

        future = pool_service.rerank_pool.submit({"query": query, "passages": passages})
        try:
            result = await asyncio.wrap_future(future)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return result

    return app


def parse_gpu_ids(raw_value: str) -> List[int]:
    parsed = []
    for item in str(raw_value or "").split(","):
        item = item.strip()
        if not item:
            continue
        if not item.isdigit():
            raise ValueError(f"Invalid gpu id: {item}")
        parsed.append(int(item))
    if not parsed:
        raise ValueError("No valid GPU ids provided")
    return parsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--gpu_ids", type=str, default="0,1")
    parser.add_argument("--emb_instances_per_gpu", type=int, default=2)
    parser.add_argument("--rerank_instances_per_gpu", type=int, default=2)
    parser.add_argument("--emb_backend", type=str, default="flagembedding")
    parser.add_argument("--emb_model_name", type=str, default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--emb_normalize", type=lambda x: str(x).lower() in {"1", "true", "yes"}, default=True)
    parser.add_argument("--rerank_model_name", type=str, default="BAAI/bge-reranker-large")
    parser.add_argument("--rerank_use_fp16", type=lambda x: str(x).lower() in {"1", "true", "yes"}, default=False)
    args = parser.parse_args()

    gpu_ids = parse_gpu_ids(args.gpu_ids)

    pool_service = GPUModelPoolService(
        gpu_ids=gpu_ids,
        emb_instances_per_gpu=max(1, int(args.emb_instances_per_gpu)),
        rerank_instances_per_gpu=max(1, int(args.rerank_instances_per_gpu)),
        emb_backend=args.emb_backend,
        emb_model_name=args.emb_model_name,
        rerank_model_name=args.rerank_model_name,
        emb_normalize=bool(args.emb_normalize),
        use_fp16=bool(args.rerank_use_fp16),
    )

    app = create_app(pool_service)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
