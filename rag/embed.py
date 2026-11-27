import os
from functools import cache

import numpy as np
from openai import AsyncOpenAI

from rag.llm import API_URL
from rag.tracing import embedding_observation

EMBED_MODEL = "baai/bge-m3"


@cache
def embedding_client():
    return AsyncOpenAI(base_url=API_URL, api_key=os.environ["LLM_API_KEY"], max_retries=4)


async def embed(texts, *, model=EMBED_MODEL, batch_size=16, timeout=300.0):
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        with embedding_observation(model, batch) as observation:
            r = await embedding_client().embeddings.create(model=model, input=batch, timeout=timeout)
            if observation is not None and r.usage:
                observation.update(usage_details={"input": r.usage.prompt_tokens, "total": r.usage.total_tokens})
        vectors += [d.embedding for d in sorted(r.data, key=lambda d: d.index)]
    m = np.array(vectors, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)
