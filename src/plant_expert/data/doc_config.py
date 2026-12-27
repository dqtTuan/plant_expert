"""Configuration, paths, and schema constants for Document GraphRAG."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "doc_rag"
DEFAULT_ENV_PATH = REPO_ROOT / ".env"

SUPPORTED_EXTS = {".pdf", ".docx", ".txt", ".md"}
VECTOR_INDEX_NAME = "raglab_chunk_vec_idx"

ALLOWED_TYPES = {
    "Crop",
    "Disease",
    "Symptom",
    "Pathogen",
    "Ingredient",
    "Treatment",
    "Warning",
}

REL_SCHEMA: dict[str, tuple[set[str], set[str]]] = {
    "AFFECTS": ({"Disease"}, {"Crop"}),
    "HAS_SYMPTOM": ({"Disease"}, {"Symptom"}),
    "CAUSED_BY": ({"Disease"}, {"Pathogen"}),
    "TREATED_BY": ({"Disease"}, {"Ingredient"}),
    "HAS_MEASURE": ({"Disease"}, {"Treatment"}),
    "HAS_WARNING": ({"Ingredient", "Disease", "Treatment"}, {"Warning"}),
}
ALLOWED_RELS = set(REL_SCHEMA.keys())

REL_VI = {
    "AFFECTS": "gây hại trên",
    "HAS_SYMPTOM": "có triệu chứng",
    "CAUSED_BY": "do tác nhân",
    "TREATED_BY": "điều trị bằng hoạt chất",
    "HAS_MEASURE": "biện pháp xử lý",
    "HAS_WARNING": "lưu ý / cảnh báo",
}


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class DocRAGSettings:
    docs_dir: Path
    data_dir: Path
    ollama_host: str
    ollama_chat_model: str
    ollama_embed_model: str
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    neo4j_database: str
    chunk_size: int
    chunk_overlap: int
    chunking_method: str
    semantic_threshold: float
    semantic_min_size: int
    top_k_vector: int
    graph_hops: int
    docs_dirs: tuple[Path, ...] = ()

    @property
    def all_docs_dirs(self) -> tuple[Path, ...]:
        """Tất cả thư mục tài liệu (DOCS_DIR có thể chứa nhiều đường dẫn, ngăn cách bằng ';')."""
        return self.docs_dirs or (self.docs_dir,)

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "chunks.jsonl"

    @property
    def vectors_path(self) -> Path:
        return self.data_dir / "vectors.npz"

    @property
    def triples_path(self) -> Path:
        return self.data_dir / "kg_triples.jsonl"

    @property
    def neo4j_configured(self) -> bool:
        return bool(
            self.neo4j_uri
            and "xxxxxxxx" not in self.neo4j_uri
            and self.neo4j_password
            and self.neo4j_password != "your_password_here"
        )


def load_doc_settings(env_path: Path = DEFAULT_ENV_PATH) -> DocRAGSettings:
    _load_dotenv(env_path)
    host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").strip().rstrip("/")
    if "://" not in host:
        host = f"http://{host}"
    raw_dirs = os.getenv("DOCS_DIR", r"D:\plant_detect\tai_lieu_benh_cay")
    docs_dirs = tuple(Path(p.strip().strip('"')) for p in raw_dirs.split(";") if p.strip())
    return DocRAGSettings(
        docs_dir=docs_dirs[0],
        docs_dirs=docs_dirs,
        data_dir=Path(os.getenv("DOC_RAG_DATA_DIR", str(DEFAULT_DATA_DIR))),
        ollama_host=host,
        ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", os.getenv("OLLAMA_MODEL", "plant-qwen:latest")).strip(),
        ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "bge-m3").strip(),
        neo4j_uri=os.getenv("NEO4J_URI", "").strip(),
        neo4j_username=os.getenv("NEO4J_USERNAME", "neo4j").strip(),
        neo4j_password=os.getenv("NEO4J_PASSWORD", "").strip(),
        neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j").strip(),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        chunking_method=os.getenv("CHUNKING_METHOD", "semantic").strip().lower(),
        semantic_threshold=float(os.getenv("SEMANTIC_THRESHOLD", "0.55")),
        semantic_min_size=int(os.getenv("SEMANTIC_MIN_SIZE", "180")),
        top_k_vector=int(os.getenv("TOP_K_VECTOR", "5")),
        graph_hops=int(os.getenv("GRAPH_HOPS", "2")),
    )


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def entity_uid(name: str, etype: str) -> str:
    norm = re.sub(r"\s+", " ", name.strip().casefold())
    if etype == "Disease" and norm.startswith("bệnh "):
        norm = norm[5:].strip()
    return f"{etype.lower()}:{norm}"
