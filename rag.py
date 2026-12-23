"""RAG layer: chunk .txt/.md files from docs/, store in ChromaDB, search by meaning."""
from pathlib import Path
import chromadb

DOCS_DIR = Path(__file__).parent / "docs"
DB_DIR = Path(__file__).parent / ".chroma"
DOCS_DIR.mkdir(exist_ok=True)

_client = chromadb.PersistentClient(path=str(DB_DIR))
_col = _client.get_or_create_collection("docs")


def _chunks(text: str, size: int = 800, overlap: int = 100):
    step = size - overlap
    out = []
    for i in range(0, len(text), step):
        piece = text[i : i + size]
        if piece.strip():
            out.append(piece)
    return out


def ingest_file(path: Path) -> int:
    text = path.read_text(encoding="utf-8", errors="ignore")
    parts = _chunks(text)
    _col.delete(where={"source": path.name})
    if not parts:
        return 0
    _col.add(
        ids=[f"{path.name}-{i}" for i in range(len(parts))],
        documents=parts,
        metadatas=[{"source": path.name} for _ in parts],
    )
    return len(parts)


def ingest_all() -> int:
    total = 0
    for p in DOCS_DIR.iterdir():
        if p.suffix.lower() in {".txt", ".md"}:
            try:
                total += ingest_file(p)
            except Exception as e:
                print(f"[rag] failed to index {p.name}: {e}")
    return total


def search_docs(query: str) -> str:
    """Search the user's knowledge base (docs folder) and return the most relevant passages."""
    try:
        count = _col.count()
        if count == 0:
            return "Knowledge base is empty."
        r = _col.query(query_texts=[query], n_results=min(4, count))
        return "\n\n".join(
            f"[{m['source']}] {d}" for d, m in zip(r["documents"][0], r["metadatas"][0])
        )
    except Exception as e:
        return f"Search failed: {e}"
