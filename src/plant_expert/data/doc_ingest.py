"""Document ingestion with Semantic Chunking (bge-m3 cosine breakpoints) and Recursive fallback."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
from pypdf import PdfReader

from plant_expert.advice.model_api import ollama_embed
from plant_expert.data.doc_config import SUPPORTED_EXTS, DocRAGSettings, load_doc_settings

logging.getLogger("pypdf").setLevel(logging.ERROR)

CROP_HINTS = [
    ("ca_chua", "Cà chua"),
    ("khoai_tay", "Khoai tây"),
    ("ot_chuong", "Ớt chuông"),
    ("anh_dao", "Anh đào"),
    ("dau_tay", "Dâu tây"),
    ("bi_do", "Bí đỏ"),
    ("dao", "Đào"),
    ("nho", "Nho"),
    ("ngo", "Ngô"),
    ("cam", "Cam"),
    ("tao", "Táo"),
]

# Tên thư mục con (vd: pdf_chinh_thuc/ca_chua/...) -> cây trồng
FOLDER_CROP_HINTS = {
    "ca_chua": "Cà chua",
    "khoai_tay": "Khoai tây",
    "ot_chuong": "Ớt chuông",
    "anh_dao": "Anh đào",
    "dau_tay": "Dâu tây",
    "bi": "Bí đỏ",
    "bi_do": "Bí đỏ",
    "dao": "Đào",
    "nho": "Nho",
    "ngo": "Ngô",
    "ngo_bap": "Ngô",
    "cam": "Cam",
    "tao": "Táo",
}

# Từ khóa tiếng Anh trong tên file (vd: tomato_leaf_mold_uiuc_vi.pdf)
EN_CROP_HINTS = [
    ("tomato", "Cà chua"),
    ("potato", "Khoai tây"),
    ("pepper", "Ớt chuông"),
    ("cherry", "Anh đào"),
    ("strawberry", "Dâu tây"),
    ("squash", "Bí đỏ"),
    ("cucurbit", "Bí đỏ"),
    ("peach", "Đào"),
    ("grape", "Nho"),
    ("corn", "Ngô"),
    ("citrus", "Cam"),
    ("apple", "Táo"),
]

# Dòng banner do bước dịch PDF chèn vào đầu trang 1
BANNER_RE = re.compile(r"^\s*Bản dịch tiếng Việt\s*[—\-–]\s*Tài liệu gốc:.*$", re.M)
SENT_END_RE = re.compile(r"[.!?:;…。)\]\"”]$")

VI_CHARS_RE = re.compile(r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]", re.I)


def _merge_soft_wraps(lines: list[str]) -> list[str]:
    """Nối các dòng bị ngắt giữa câu (do PDF xuống dòng theo bề rộng trang).

    Chỉ nối khi dòng trước chưa kết thúc câu VÀ dòng sau bắt đầu bằng chữ thường,
    nên tiêu đề, gạch đầu dòng và dòng bảng (bắt đầu bằng số/chữ hoa) được giữ nguyên.
    """
    out: list[str] = []
    for ln in lines:
        if (
            out
            and ln
            and out[-1]
            and not SENT_END_RE.search(out[-1])
            and (ln[0].islower() or ln[0] in "(,")
        ):
            out[-1] = f"{out[-1]} {ln}"
        else:
            out.append(ln)
    return out


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = BANNER_RE.sub("", text)
    text = re.sub(r"([A-Za-zÀ-ỹ])-\n([A-Za-zÀ-ỹ])", r"\1\2", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    lines = _merge_soft_wraps(lines)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def infer_crop_hint(filename: str, folder: str | None = None) -> str:
    """Đoán cây trồng: ưu tiên tên thư mục con, rồi token tiếng Việt, rồi từ khóa tiếng Anh."""
    if folder:
        hit = FOLDER_CROP_HINTS.get(folder.strip().lower())
        if hit:
            return hit
    stem = f"_{Path(filename).stem.lower()}_"
    if "_cam_nang_" in stem and "_cam_greening_" not in stem:
        stem = stem.replace("_cam_nang_", "_")
    for token, label in CROP_HINTS:
        if f"_{token}_" in stem:
            return label
    for token, label in EN_CROP_HINTS:
        if token in stem:
            return label
    return "Chung"


def infer_lang(filename: str, sample_text: str) -> str:
    stem = Path(filename).stem
    if stem.lower().endswith("_vi"):
        return "vi"  # bản dịch tiếng Việt (kể cả EN_..._vi.pdf)
    upper = filename.upper()
    if upper.startswith("VN_"):
        return "vi"
    if upper.startswith("EN_"):
        return "en"
    return "vi" if len(VI_CHARS_RE.findall(sample_text[:500])) >= 5 else "en"


def read_document_pages(path: Path) -> list[tuple[int, str]]:
    ext = path.suffix.lower()
    pages: list[tuple[int, str]] = []
    if ext == ".pdf":
        for idx, page in enumerate(PdfReader(str(path)).pages, start=1):
            txt = clean_text(page.extract_text() or "")
            if len(txt) >= 40:
                pages.append((idx, txt))
    elif ext == ".docx":
        import docx

        doc = docx.Document(str(path))
        full = clean_text("\n\n".join(p.text for p in doc.paragraphs if p.text.strip()))
        if len(full) >= 40:
            pages.append((1, full))
    else:
        txt = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
        if len(txt) >= 40:
            pages.append((1, txt))
    return pages


def split_sentences(text: str) -> list[str]:
    """Split text into clean sentences while preserving paragraph boundaries."""
    sents: list[str] = []
    for para in (p.strip() for p in text.split("\n\n") if p.strip()):
        parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9\-•])|\n+", para)
        for p in parts:
            s = p.strip()
            if s:
                sents.append(s)
    return sents


def split_into_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Recursive paragraph/sentence/character chunking with overlap."""
    if len(text) <= chunk_size:
        return [text]

    units: list[str] = []
    for para in (p.strip() for p in text.split("\n\n") if p.strip()):
        if len(para) <= chunk_size:
            units.append(para)
            continue
        for sent in re.split(r"(?<=[.!?])\s+|\n", para):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= chunk_size:
                units.append(sent)
            else:
                step = max(1, chunk_size - chunk_overlap)
                for i in range(0, len(sent), step):
                    units.append(sent[i : i + chunk_size].strip())

    chunks: list[str] = []
    current = ""
    for unit in units:
        sep = "\n\n" if current else ""
        if len(current) + len(sep) + len(unit) <= chunk_size:
            current = f"{current}{sep}{unit}"
        else:
            if current:
                chunks.append(current)
                tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
                if tail and " " in tail:
                    tail = tail.split(" ", 1)[1]
                current = f"{tail}\n{unit}".strip() if tail and len(tail) + len(unit) + 1 <= chunk_size else unit
            else:
                current = unit
    if current:
        chunks.append(current)
    return [c for c in chunks if len(c) >= 40]


def _embed_in_batches(
    texts: list[str],
    embed_fn: Callable[[list[str]], np.ndarray],
    batch_size: int = 64,
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    parts = [embed_fn(texts[i : i + batch_size]).astype(np.float32) for i in range(0, len(texts), batch_size)]
    return np.vstack(parts)


def semantic_chunk_sentences(
    sentences: list[str],
    vecs: np.ndarray,
    *,
    max_chunk_size: int = 800,
    min_chunk_size: int = 180,
    sim_threshold: float = 0.55,
    percentile: float = 25.0,
) -> list[str]:
    """Group consecutive sentences into semantically coherent chunks using cosine similarity drops."""
    if not sentences:
        return []
    if len(sentences) == 1:
        return split_into_chunks(sentences[0], max_chunk_size, 80)

    # Cosine similarities between adjacent sentences (vecs are L2-normalized)
    sims = np.sum(vecs[:-1] * vecs[1:], axis=1)
    # Adaptive cutoff: break when similarity drops below min(sim_threshold, adaptive percentile)
    adaptive = float(np.percentile(sims, percentile)) if len(sims) >= 4 else sim_threshold
    cutoff = min(sim_threshold, max(0.35, adaptive))

    groups: list[list[str]] = [[sentences[0]]]
    cur_len = len(sentences[0])

    for idx in range(1, len(sentences)):
        sent = sentences[idx]
        sim = float(sims[idx - 1])
        would_exceed = cur_len + 1 + len(sent) > max_chunk_size
        semantic_break = (sim < cutoff) and (cur_len >= min_chunk_size)

        if would_exceed or semantic_break:
            groups.append([sent])
            cur_len = len(sent)
        else:
            groups[-1].append(sent)
            cur_len += 1 + len(sent)

    # Merge any trailing micro-group if it fits safely
    merged: list[str] = []
    for g in groups:
        piece = " ".join(g).strip()
        if merged and len(piece) < min_chunk_size and len(merged[-1]) + 1 + len(piece) <= max_chunk_size:
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)

    # Final safety guard for any single oversized sentence
    out: list[str] = []
    for piece in merged:
        if len(piece) > max_chunk_size:
            out.extend(split_into_chunks(piece, max_chunk_size, 80))
        elif len(piece) >= 40:
            out.append(piece)
    return out


def semantic_chunk_text(
    text: str,
    embed_fn: Callable[[list[str]], np.ndarray],
    *,
    max_chunk_size: int = 800,
    min_chunk_size: int = 180,
    sim_threshold: float = 0.55,
) -> list[str]:
    sents = split_sentences(text)
    if len(sents) <= 1 or len(text) <= max_chunk_size:
        return [text] if len(text) >= 40 else []
    vecs = _embed_in_batches(sents, embed_fn)
    return semantic_chunk_sentences(
        sents,
        vecs,
        max_chunk_size=max_chunk_size,
        min_chunk_size=min_chunk_size,
        sim_threshold=sim_threshold,
    )


def discover_documents(roots: tuple[Path, ...] | list[Path]) -> list[dict]:
    """Quét mọi thư mục tài liệu, bỏ bản gốc tiếng Anh nếu đã có bản `_vi`, loại file trùng nội dung
    (cùng cây trồng) và gán doc_id duy nhất."""
    multi = len(roots) > 1
    docs: list[dict] = []
    seen_hash: dict[tuple[str, str], str] = {}
    used_ids: set[str] = set()

    for root in roots:
        if not root.exists():
            print(f"  ⚠️  Bỏ qua thư mục không tồn tại: {root}")
            continue
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
        for path in files:
            if not path.stem.lower().endswith("_vi") and path.with_name(f"{path.stem}_vi{path.suffix}").exists():
                continue  # đã có bản dịch tiếng Việt -> dùng bản dịch
            rel_in_root = path.relative_to(root).as_posix()
            rel = f"{root.name}/{rel_in_root}" if multi else rel_in_root
            folder = path.parent.name if path.parent != root else None
            crop = infer_crop_hint(path.name, folder)

            digest = hashlib.sha1(path.read_bytes()).hexdigest()
            if (digest, crop) in seen_hash:
                print(f"  ↩️  Bỏ file trùng nội dung: {rel} (= {seen_hash[(digest, crop)]})")
                continue
            seen_hash[(digest, crop)] = rel

            base = re.sub(r"_vi$", "", path.stem, flags=re.I)
            doc_id = base
            if doc_id in used_ids:
                doc_id = f"{path.parent.name}__{base}"
            n = 2
            while doc_id in used_ids:
                doc_id = f"{path.parent.name}__{base}_{n}"
                n += 1
            used_ids.add(doc_id)
            docs.append({"path": path, "rel": rel, "doc_id": doc_id, "crop": crop})
    return docs


def run_ingest(settings: DocRAGSettings | None = None, *, method: str | None = None) -> Path:
    cfg = settings or load_doc_settings()
    chunk_method = (method or cfg.chunking_method).strip().lower()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    roots = cfg.all_docs_dirs
    print("Thư mục tài liệu:")
    for r in roots:
        print(f"  - {r}")
    docs = discover_documents(roots)
    if not docs:
        raise SystemExit(f"Không tìm thấy tài liệu hợp lệ trong {', '.join(map(str, roots))}")
    files = docs

    print(f"=== INGEST TÀI LIỆU (method={chunk_method} | max={cfg.chunk_size} | min={cfg.semantic_min_size}) ===")
    embed_fn = lambda texts: ollama_embed(texts, model=cfg.ollama_embed_model, host=cfg.ollama_host)

    all_chunks: list[dict] = []
    read_count = 0
    t0 = time.time()

    for f_idx, doc in enumerate(files, start=1):
        path = doc["path"]
        rel = doc["rel"]
        doc_id = doc["doc_id"]
        crop = doc["crop"]
        pages = read_document_pages(path)
        if not pages:
            print(f"  [{f_idx}/{len(files)}] {path.name:<55} | ⚠️  không trích được chữ (PDF scan?)")
            continue
        read_count += 1
        lang = infer_lang(path.name, pages[0][1])

        if chunk_method == "semantic":
            # Batch-embed all sentences of the whole document in 1 pass for speed!
            page_sents: list[tuple[int, list[str]]] = []
            flat_sents: list[str] = []
            for page_num, page_text in pages:
                sents = split_sentences(page_text)
                if sents:
                    page_sents.append((page_num, sents))
                    flat_sents.extend(sents)

            doc_vecs = _embed_in_batches(flat_sents, embed_fn, batch_size=64)
            offset = 0
            doc_chunks = 0
            for page_num, sents in page_sents:
                n = len(sents)
                p_vecs = doc_vecs[offset : offset + n]
                offset += n
                pieces = semantic_chunk_sentences(
                    sents,
                    p_vecs,
                    max_chunk_size=cfg.chunk_size,
                    min_chunk_size=cfg.semantic_min_size,
                    sim_threshold=cfg.semantic_threshold,
                )
                for idx, piece in enumerate(pieces):
                    all_chunks.append(
                        {
                            "chunk_id": f"{doc_id}::p{page_num:03d}_c{idx:02d}",
                            "doc_id": doc_id,
                            "source_file": rel,
                            "page": page_num,
                            "lang": lang,
                            "crop_hint": crop,
                            "chunk_method": "semantic",
                            "char_len": len(piece),
                            "text": piece,
                        }
                    )
                    doc_chunks += 1
            print(f"  [{f_idx}/{len(files)}] {path.name:<55} | {len(pages):3d} trang | {len(flat_sents):4d} câu -> {doc_chunks:4d} chunks")
        else:
            for page_num, page_text in pages:
                for idx, piece in enumerate(split_into_chunks(page_text, cfg.chunk_size, cfg.chunk_overlap)):
                    all_chunks.append(
                        {
                            "chunk_id": f"{doc_id}::p{page_num:03d}_c{idx:02d}",
                            "doc_id": doc_id,
                            "source_file": rel,
                            "page": page_num,
                            "lang": lang,
                            "crop_hint": crop,
                            "chunk_method": "recursive",
                            "char_len": len(piece),
                            "text": piece,
                        }
                    )

    with cfg.chunks_path.open("w", encoding="utf-8") as f:
        for row in all_chunks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    dt = time.time() - t0
    lens = [c["char_len"] for c in all_chunks]
    print(f"\n✅ Ingest ({chunk_method}) xong {read_count}/{len(files)} file -> {len(all_chunks):,} chunks trong {dt:.1f}s")
    if lens:
        print(f"   Độ dài chunk: min={min(lens)}, avg={sum(lens)//len(lens)}, max={max(lens)}")
    print(f"   Ngôn ngữ: {dict(Counter(c['lang'] for c in all_chunks))} | Cây: {dict(Counter(c['crop_hint'] for c in all_chunks))}")
    return cfg.chunks_path
