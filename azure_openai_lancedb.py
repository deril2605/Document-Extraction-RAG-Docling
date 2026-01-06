# Deril's gist - https://gist.github.com/deril2605/4c4393bdec96ec37297f2a0b140eecd5
# azure_openai_lancedb.py
from __future__ import annotations

from functools import cached_property
from typing import List, Union

import numpy as np
from lancedb.embeddings import TextEmbeddingFunction
from lancedb.embeddings.registry import register
from lancedb.util import attempt_import_or_raise


@register("azure_openai")
class AzureOpenAIEmbeddings(TextEmbeddingFunction):
    """
    LanceDB embedding function that calls Azure OpenAI embeddings.

    Important Azure detail:
    - Azure expects `model=<DEPLOYMENT_NAME>` for embeddings calls.
    - The `name` field here is just informational / for your intent.
    """

    # Informational model name (used for choosing dims)
    name: str = "text-embedding-ada-002"

    # Azure config (passed from get_registry().create(...))
    azure_api_key: str
    azure_endpoint: str
    azure_deployment: str
    azure_api_version: str = "2024-02-15-preview"

    def ndims(self) -> int:
        return self._ndims

    @cached_property
    def _ndims(self) -> int:
        # Add more mappings if you switch models later
        if self.name == "text-embedding-ada-002":
            return 1536
        if self.name == "text-embedding-3-small":
            return 1536
        if self.name == "text-embedding-3-large":
            return 3072
        raise ValueError(f"Unknown embedding model name for dims: {self.name}")

    def generate_embeddings(self, texts: Union[List[str], np.ndarray]) -> List[np.array]:
        # Azure: pass deployment name in `model=...`
        resp = self._client.embeddings.create(
            model=self.azure_deployment,
            input=texts,
        )

        # Ensure stable order
        data_sorted = sorted(resp.data, key=lambda d: d.index)
        return [d.embedding for d in data_sorted]

    @cached_property
    def _client(self):
        openai = attempt_import_or_raise("openai")
        return openai.AzureOpenAI(
            api_key=self.azure_api_key,
            azure_endpoint=self.azure_endpoint,
            api_version=self.azure_api_version,
        )
