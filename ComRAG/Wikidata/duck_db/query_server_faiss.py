import json
import os
import threading
from array import array


class JsonlMetadataStore:
    def __init__(self, meta_path: str):
        self.meta_path = meta_path
        self._offsets = array("Q")
        self._offsets.append(0)
        self._lock = threading.Lock()
        self._fp = None

        with open(meta_path, "rb") as f:
            while True:
                line = f.readline()
                if not line:
                    break
                self._offsets.append(f.tell())

        self._size = len(self._offsets) - 1

    def __len__(self):
        return self._size

    def _open_if_needed(self):
        if self._fp is None:
            self._fp = open(self.meta_path, "rb")

    def get(self, idx: int):
        if idx < 0 or idx >= self._size:
            return {}

        with self._lock:
            self._open_if_needed()
            self._fp.seek(self._offsets[idx])
            raw_line = self._fp.readline()

        if not raw_line:
            return {}

        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError:
            return {}

        return payload if isinstance(payload, dict) else {}


def set_faiss_nprobe(index, faiss_module, nprobe: int) -> None:
    if hasattr(index, "nprobe"):
        index.nprobe = nprobe
        return

    try:
        ivf_index = faiss_module.extract_index_ivf(index)
        ivf_index.nprobe = nprobe
    except Exception as exc:
        raise RuntimeError("Loaded FAISS index is not IVF-based and cannot set nprobe.") from exc


def init_faiss_components(
    index_path: str,
    meta_path: str,
    model_name: str,
    nprobe: int,
    model_gpu_id: int,
    emb_backend: str = "flagembedding",
    emb_normalize: bool = False,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(model_gpu_id)

    try:
        import faiss
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency for FAISS retrieval. Please install faiss-cpu and numpy."
        ) from exc

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"FAISS index not found: {index_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"FAISS metadata not found: {meta_path}")

    index = faiss.read_index(index_path)
    set_faiss_nprobe(index, faiss, nprobe)

    metadata = JsonlMetadataStore(meta_path)
    if len(metadata) == 0:
        raise RuntimeError(f"FAISS metadata file is empty: {meta_path}")

    backend = str(emb_backend or "flagembedding").strip().lower()
    if backend in {"flagembedding", "flag"}:
        try:
            from FlagEmbedding import FlagModel
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency for FlagEmbedding backend. Please install FlagEmbedding."
            ) from exc
        model = FlagModel(model_name, use_fp16=False)
    elif backend in {"sentence_transformers", "sentence-transformers", "st"}:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency for sentence-transformers backend. Please install sentence-transformers."
            ) from exc

        class _SentenceTransformerEmbedder:
            def __init__(self, st_model, use_normalize: bool):
                self._model = st_model
                self._normalize = use_normalize

            def encode(self, texts):
                return self._model.encode(
                    texts,
                    batch_size=32,
                    normalize_embeddings=self._normalize,
                    convert_to_numpy=True,
                )

        st_model = SentenceTransformer(model_name, device="cuda")
        model = _SentenceTransformerEmbedder(st_model=st_model, use_normalize=emb_normalize)
    else:
        raise ValueError(f"Unsupported embedding backend: {backend}")

    query_normalize = getattr(index, "metric_type", None) == faiss.METRIC_INNER_PRODUCT
    return index, model, metadata, faiss, np, query_normalize


def encode_query_text(text: str, model, np_module, faiss_module, query_normalize: bool):
    vectors = model.encode([text])
    vectors = np_module.asarray(vectors, dtype=np_module.float32)
    if vectors.ndim != 2 or vectors.shape[0] != 1:
        raise RuntimeError(f"Unexpected query embedding shape: {vectors.shape}")
    if query_normalize:
        faiss_module.normalize_L2(vectors)
    return vectors
