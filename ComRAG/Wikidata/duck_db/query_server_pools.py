import threading
from contextlib import contextmanager
from dataclasses import dataclass
from queue import Empty, LifoQueue, Queue
from typing import Any, Dict, List

import torch


def env_bool(name: str, default: bool, getenv) -> bool:
    value = str(getenv(name, str(default))).strip().lower()
    return value in {"1", "true", "yes", "y", "on"}


class DuckDBConnectionPool:
    def __init__(self, duckdb_module, database_path: str, pool_size: int = 8):
        self._duckdb = duckdb_module
        self.database_path = database_path
        self.pool_size = max(1, int(pool_size or 1))
        self._queue = LifoQueue(maxsize=self.pool_size)
        self._all_connections = []
        self._init_connections()

    def _init_connections(self):
        for _ in range(self.pool_size):
            conn = self._duckdb.connect(self.database_path)
            self._queue.put(conn)
            self._all_connections.append(conn)

    @contextmanager
    def connection(self, timeout_seconds: float = 30.0):
        try:
            conn = self._queue.get(timeout=max(0.0, float(timeout_seconds)))
        except Empty as exc:
            raise RuntimeError(
                f"DuckDB connection pool exhausted (size={self.pool_size}), "
                f"waited {timeout_seconds}s without an available connection."
            ) from exc

        try:
            yield conn
        finally:
            self._queue.put(conn)

    def close(self):
        for conn in self._all_connections:
            try:
                conn.close()
            except Exception:
                pass


@dataclass
class _PoolTask:
    payload: Dict[str, Any]
    done_event: threading.Event
    result: Dict[str, Any] = None
    error: str = ""


@dataclass
class _ModelSlot:
    slot_id: str
    model_type: str
    model: Any
    gpu_id: int


class _OrderedModelPool:
    def __init__(self, model_type: str, slots: List[_ModelSlot]):
        self.model_type = model_type
        self.slots = slots
        self.request_queue = Queue()
        self.available_slots = Queue()
        self.stop_event = threading.Event()

        for idx in range(len(self.slots)):
            self.available_slots.put(idx)

        self.dispatcher = threading.Thread(target=self._dispatch_loop, daemon=True)
        self.dispatcher.start()

    def submit(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        task = _PoolTask(payload=payload, done_event=threading.Event())
        self.request_queue.put(task)
        task.done_event.wait()
        if task.error:
            raise RuntimeError(task.error)
        return dict(task.result or {})

    def _dispatch_loop(self):
        while not self.stop_event.is_set():
            task = self.request_queue.get()
            if task is None:
                return

            slot_index = self.available_slots.get()
            worker = threading.Thread(
                target=self._run_task,
                args=(slot_index, task),
                daemon=True,
            )
            worker.start()

    def _run_task(self, slot_index: int, task: _PoolTask):
        slot = self.slots[slot_index]
        try:
            task.result = self._infer(slot, task.payload)
        except Exception as exc:
            task.error = str(exc)
        finally:
            task.done_event.set()
            self.available_slots.put(slot_index)

    def _infer(self, slot: _ModelSlot, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.model_type == "embed":
            texts = [str(item or "") for item in payload.get("texts", [])]
            if not texts:
                raise ValueError("texts must not be empty")
            embeddings = slot.model.encode(texts)
            return {
                "slot_id": slot.slot_id,
                "gpu_id": slot.gpu_id,
                "embeddings": embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings,
            }

        if self.model_type == "rerank":
            query = str(payload.get("query", "") or "").strip()
            passages = [str(item or "") for item in payload.get("passages", [])]
            if not query:
                raise ValueError("query must not be empty")
            if not passages:
                raise ValueError("passages must not be empty")

            pairs = [[query, passage] for passage in passages]
            scores = slot.model.compute_score(pairs)
            if not isinstance(scores, list):
                scores = [scores]
            return {
                "slot_id": slot.slot_id,
                "gpu_id": slot.gpu_id,
                "scores": [float(score) for score in scores],
            }

        raise ValueError(f"Unsupported pool model type: {self.model_type}")

    def close(self):
        self.stop_event.set()
        self.request_queue.put(None)
        try:
            self.dispatcher.join(timeout=2)
        except Exception:
            pass


class GPUModelPool:
    def __init__(
        self,
        gpu_ids: List[int],
        emb_instances_per_gpu: int,
        rerank_instances_per_gpu: int,
        emb_backend: str,
        emb_model_name: str,
        rerank_model_name: str,
        rerank_use_fp16: bool,
        emb_normalize: bool = False,
    ):
        self.gpu_ids = gpu_ids
        self.emb_instances_per_gpu = emb_instances_per_gpu
        self.rerank_instances_per_gpu = rerank_instances_per_gpu
        self.emb_backend = str(emb_backend or "flagembedding").strip().lower()
        self.emb_model_name = emb_model_name
        self.rerank_model_name = rerank_model_name
        self.rerank_use_fp16 = rerank_use_fp16
        self.emb_normalize = bool(emb_normalize)

        self.embed_pool = None
        self.rerank_pool = None

    @staticmethod
    def _load_embed_model(model_name: str, gpu_id: int, backend: str, normalize: bool):
        backend = str(backend or "flagembedding").strip().lower()
        if backend in {"flagembedding", "flag"}:
            from FlagEmbedding import FlagModel

            try:
                return FlagModel(model_name, use_fp16=False, devices=[f"cuda:{gpu_id}"])
            except TypeError:
                print("[GPU Model Pool] Warning: FlagModel does not support device argument, falling back to setting CUDA device globally. This may cause issues if multiple models are loaded on different GPUs.")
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

            device = f"cuda:{gpu_id}"
            model = SentenceTransformer(model_name, device=device)
            return _SentenceTransformerEmbedder(model=model, use_normalize=normalize)

        raise ValueError(f"Unsupported embedding backend: {backend}")

    @staticmethod
    def _load_rerank_model(model_name: str, gpu_id: int, use_fp16: bool):
        from FlagEmbedding import FlagReranker

        try:
            return FlagReranker(model_name, use_fp16=use_fp16, devices=[f"cuda:{gpu_id}"])
        except TypeError:
            print(f"[GPU Model Pool] Warning: FlagReranker does not support device argument, falling back to setting CUDA device globally. This may cause issues if multiple models are loaded on different GPUs.")
            torch.cuda.set_device(gpu_id)
            return FlagReranker(model_name, use_fp16=use_fp16)

    def startup(self):
        embed_slots = []
        rerank_slots = []

        for gpu_id in self.gpu_ids:
            for idx in range(self.emb_instances_per_gpu):
                slot_id = f"embed-gpu{gpu_id}-{idx}"
                model = self._load_embed_model(
                    self.emb_model_name,
                    gpu_id,
                    self.emb_backend,
                    self.emb_normalize,
                )
                embed_slots.append(_ModelSlot(slot_id=slot_id, model_type="embed", model=model, gpu_id=gpu_id))
                print(f"[GPU Model Pool] Loaded {slot_id}: backend={self.emb_backend}, model={self.emb_model_name}")

            for idx in range(self.rerank_instances_per_gpu):
                slot_id = f"rerank-gpu{gpu_id}-{idx}"
                model = self._load_rerank_model(self.rerank_model_name, gpu_id, self.rerank_use_fp16)
                rerank_slots.append(_ModelSlot(slot_id=slot_id, model_type="rerank", model=model, gpu_id=gpu_id))
                print(f"[GPU Model Pool] Loaded {slot_id}: {self.rerank_model_name}")

        self.embed_pool = _OrderedModelPool(model_type="embed", slots=embed_slots)
        self.rerank_pool = _OrderedModelPool(model_type="rerank", slots=rerank_slots)

    def embed(self, texts: List[str]) -> Dict[str, Any]:
        if self.embed_pool is None:
            raise RuntimeError("GPU embed pool is not initialized")
        return self.embed_pool.submit({"texts": texts})

    def rerank(self, query: str, passages: List[str]) -> Dict[str, Any]:
        if self.rerank_pool is None:
            raise RuntimeError("GPU rerank pool is not initialized")
        return self.rerank_pool.submit({"query": query, "passages": passages})

    def close(self):
        if self.embed_pool is not None:
            self.embed_pool.close()
        if self.rerank_pool is not None:
            self.rerank_pool.close()


def parse_gpu_ids(raw_value: str) -> List[int]:
    parsed = []
    for item in str(raw_value or "").split(","):
        item = item.strip()
        if not item:
            continue
        if not item.isdigit():
            raise ValueError(f"Invalid GPU id: {item}")
        parsed.append(int(item))
    return parsed
