"""Chunking, embeddings, ChromaDB vector store and cited answers."""
import re
from pathlib import Path

import chromadb

from .llm import ask

ROOT = Path(__file__).resolve().parent.parent
NOT_FOUND = "The company documents do not contain enough information to answer this question."
STOP = set("a an the is are was be can could do does did what which who how when where why of to in on for and or "
           "my i we our company company's customer customers policy policies product products after before with "
           "if it me tell about please there any have has get days day".split())


def chunks():
    """One chunk per paragraph, so each rule can be cited on its own."""
    for path in sorted((ROOT / "docs").glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        if path.stem == "Product_Catalog":
            parts = re.split(r"\n(?=\s*Audio products)", text)
        else:
            parts = re.split(r"\n\s*\n", text)
        for i, part in enumerate(p.strip() for p in parts if p.strip()):
            yield f"{path.stem}-{i + 1}", " ".join(part.split()), path.name


def build_index():
    """Embed with all-MiniLM-L6-v2 (Chroma's default). The first run downloads it."""
    client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))
    collection = client.get_or_create_collection("policies", metadata={"hnsw:space": "cosine"})
    ids, docs, sources = zip(*chunks())
    stale = set(collection.get()["ids"]) - set(ids)
    if stale:
        collection.delete(ids=list(stale))
    collection.upsert(ids=list(ids), documents=list(docs),
                      metadatas=[{"source": s, "title": s[:-4].replace("_", " ")} for s in sources])
    return collection


def retrieve(collection, question, k=4):
    res = collection.query(query_texts=[question], n_results=k)
    return [
        {"id": i, "text": d, "source": m["source"], "score": round(1 - dist, 3)}
        for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def _words(text):
    return {w.rstrip("s")[:6] for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 2}


def answer(collection, question):
    hits = retrieve(collection, question)
    context = "\n".join(f"[{h['id']}] ({h['source']}) {h['text']}" for h in hits)
    reply = ask(
        "Answer only from the context. Cite chunk ids in square brackets after each claim. State any condition "
        f"that applies. If the context does not answer the question, reply exactly: {NOT_FOUND}",
        f"Context:\n{context}\n\nQuestion: {question}",
    )
    if reply is None:
        # No LLM: quote the passages that share words with the question.
        relevant = [h for h in hits if _words(question) & _words(h["text"] + " " + h["source"])]
        if not relevant:
            return NOT_FOUND, []
        hits = relevant[:3]
        reply = "Relevant policy text:\n\n" + "\n".join(f"- {h['text']} [{h['id']}]" for h in hits)
    if NOT_FOUND in reply:
        return NOT_FOUND, []
    cited = [h for h in hits if h["id"] in reply] or hits
    return reply, cited
