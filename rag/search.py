import re
from contextlib import asynccontextmanager

import numpy as np
import Stemmer
from qdrant_client import models
from rank_bm25 import BM25Okapi

from rag.embed import embed
from rag.qdrant_store import COLLECTION, PATH, connect_async, scroll_all
from rag.rerank import rerank
from rag.tracing import observe

ALPHA = 0.6
CANDIDATES = 20
stemmer = Stemmer.Stemmer("russian")


def tokenize(text):
    words = re.findall(r"\d+(?:\.\d+)+|\w+", text.lower())
    return [w if any(ch.isdigit() for ch in w) else stemmer.stemWord(w) for w in words]


def minmax(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-9)


class Searcher:
    """Гибридный поиск: смысловой через Qdrant, BM25 в памяти по тем же фрагментам; оценки нормируются и складываются с весами ALPHA и 1 - ALPHA."""

    def __init__(self, client, points):
        self.client = client
        self.chunks = [p.payload for p in points]
        self.position = {p.id: i for i, p in enumerate(points)}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    @observe(name="search", capture_output=False)
    async def search(self, query, k=10, level=None):
        """level: ограничить уровнем образования («бакалавриат», «магистратура», «аспирантура», «СПО», «общее»)."""
        flt = models.Filter(must=[models.FieldCondition(key="level", match=models.MatchValue(value=level))]) if level else None
        vector = (await embed([query]))[0].tolist()
        result = await self.client.query_points(COLLECTION, query=vector, limit=len(self.chunks), query_filter=flt, with_payload=False)
        found = result.points
        if not found:
            return []
        ids = np.array([self.position[p.id] for p in found])
        dense = np.array([p.score for p in found])
        bm25 = self.bm25.get_scores(tokenize(query))[ids]
        score = ALPHA * minmax(dense) + (1 - ALPHA) * minmax(bm25)
        return [{"score": float(score[i]), "chunk": self.chunks[ids[i]]} for i in np.argsort(-score)[:k]]


def group_sources(results):
    groups = {}
    for r in results:
        c = r["chunk"]
        groups.setdefault(c["id"].split("#")[0], []).append(c)
    sources = []
    for chunks in groups.values():
        chunks.sort(key=lambda c: int(c["id"].split("#")[1]))
        first = chunks[0]
        head = first["text"].split("\n\n", 1)[0]
        bodies = [chunk["text"].split("\n\n", 1)[1] for chunk in chunks]
        sources.append({
            "title": first["title"],
            "place": first["url"] or "сводка по данным priem.mirea.ru",
            "text": "\n\n".join([head, *bodies]),
            "chunk_ids": [chunk["id"] for chunk in chunks],
        })
    return sources


async def retrieve(searcher, query, k):
    results = await searcher.search(query, k=CANDIDATES)
    return group_sources(await rerank(query, results, top=k))


@asynccontextmanager
async def open_searcher(path=PATH):
    client = connect_async(path)
    try:
        yield Searcher(client, await scroll_all(client))
    finally:
        await client.close()
