"""Graph facts and vector search over extension manuals."""
import zlib
from pathlib import Path

import networkx as nx
import numpy as np

from plant_expert.advice.model_api import OllamaError, ollama_embed

MANUAL_DIR = Path(__file__).resolve().parents[3] / "kg/manual"


def char_ngram_embed(texts: list[str], dim: int = 256) -> np.ndarray:
    """Deterministic offline 3-gram embedding fallback when Ollama bge-m3 is unavailable."""
    vecs = np.zeros((len(texts), dim), dtype=float)
    for i, t in enumerate(texts):
        s = t.lower()
        for j in range(max(len(s) - 2, 1)):
            h = zlib.crc32(s[j:j + 3].encode("utf-8")) % dim
            vecs[i, h] += 1.0
        n = np.linalg.norm(vecs[i]) or 1.0
        vecs[i] /= n
    return vecs


def subgraph(G: nx.MultiDiGraph, disease_id: str, hops: int = 2) -> nx.MultiDiGraph:
    root = f"disease:{disease_id}"
    if root not in G:
        return nx.MultiDiGraph()
    ego = nx.ego_graph(G, root, radius=hops)
    keep = [n for n in ego.nodes if not n.startswith("context:")]
    return G.subgraph(keep).copy()


def facts(sub: nx.MultiDiGraph, disease_id: str) -> list[str]:
    root = f"disease:{disease_id}"
    if root not in sub:
        return []
    d_label = sub.nodes[root].get("label", disease_id)
    out = []
    for u, v, data in sub.edges(data=True):
        rel = data.get("rel")
        if u == root and rel == "CAUSED_BY":
            out.append(f"{d_label} do tác nhân {sub.nodes[v]['label']} gây ra.")
        elif u == root and rel == "HAS_VISUAL_SIGN":
            out.append(f"Triệu chứng nhận diện của {d_label}: {sub.nodes[v]['label']}.")
        elif u == root and rel == "TREATED_BY":
            ing_name = sub.nodes[v]["label"]
            dose = data.get("dose") or "theo hướng dẫn trên nhãn sản phẩm"
            phi = f"{data['phi_days']} ngày" if data.get("phi_days") is not None else "theo hướng dẫn trên nhãn sản phẩm"
            src = data.get("source", "")
            out.append(
                f"Hoạt chất điều trị {d_label}: {ing_name} | Liều lượng: {dose} | Thời gian cách ly: {phi} (Nguồn: {src})."
            )
        elif rel == "RESTRICTED_WITH":
            subj = sub.nodes[u]["label"]
            out.append(f"CẢNH BÁO: [{subj}] {sub.nodes[v]['label']}")
    return out


class VectorIndex:
    def __init__(self, chunks: list[str], classes: list[str], vecs: np.ndarray):
        self.chunks = chunks
        self.classes = classes
        self.vecs = vecs

    @classmethod
    def build(cls, manual_dir: str | Path = "kg/manual", embed=ollama_embed) -> "VectorIndex":
        chunks, classes = [], []
        for p in sorted(Path(manual_dir).glob("*.md")):
            cid = p.stem
            for para in p.read_text(encoding="utf-8").split("\n\n"):
                s = para.strip()
                if s and not s.startswith("# "):
                    chunks.append(f"[{cid}] {s}")
                    classes.append(cid)
        vecs = embed(chunks) if chunks else np.zeros((0, 1), dtype=float)
        return cls(chunks, classes, vecs)

    def save(self, path: str = "kg/index.npz") -> None:
        np.savez(path, chunks=np.array(self.chunks, dtype=object),
                 classes=np.array(self.classes, dtype=object), vecs=self.vecs)

    @classmethod
    def load(cls, path: str = "kg/index.npz") -> "VectorIndex":
        d = np.load(path, allow_pickle=True)
        return cls(d["chunks"].tolist(), d["classes"].tolist(), d["vecs"])

    def search(self, query: str, k: int = 4, embed=ollama_embed, disease_id: str | None = None) -> list[str]:
        candidates = [i for i, cid in enumerate(self.classes) if disease_id is None or cid == disease_id]
        if not candidates:
            return []
        qv = embed([query])[0]
        if qv.shape[0] != self.vecs.shape[1]:
            raise OllamaError(
                f"Kích thước vector truy vấn ({qv.shape[0]}) khác chỉ mục ({self.vecs.shape[1]}). "
                "Hãy chạy lại `python scripts/build_index.py` sau khi bật Ollama."
            )
        scores = self.vecs[candidates] @ qv
        top = np.argsort(-scores)[:k]
        return [self.chunks[candidates[i]] for i in top]
