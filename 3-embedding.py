from typing import List

import lancedb
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from dotenv import load_dotenv
from lancedb.embeddings import get_registry
from lancedb.pydantic import LanceModel, Vector
from utils.tokenizer import OpenAITokenizerWrapper
import os

# 👇 This import is REQUIRED: it registers "azure_openai" into LanceDB's registry
import azure_openai_lancedb  # noqa: F401

load_dotenv()

tokenizer = OpenAITokenizerWrapper()
MAX_TOKENS = 8191  # ada-002 max input tokens (you can use 8000 for safety)

# --------------------------------------------------------------
# Extract the data
# --------------------------------------------------------------
converter = DocumentConverter()
result = converter.convert("https://arxiv.org/pdf/2408.09869")

# --------------------------------------------------------------
# Apply hybrid chunking
# --------------------------------------------------------------
chunker = HybridChunker(
    tokenizer=tokenizer,
    max_tokens=MAX_TOKENS,
    merge_peers=True,
)

chunks = list(chunker.chunk(dl_doc=result.document))
print("chunks:", len(chunks))

# --------------------------------------------------------------
# Create a LanceDB database and table
# --------------------------------------------------------------
db = lancedb.connect("data/lancedb")

# ✅ Azure OpenAI embedding function (gist-style)
func = get_registry().get("azure_openai").create(
    name="text-embedding-ada-002",  # used only to choose dims in azure_openai_lancedb.py
    azure_api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    azure_deployment=os.environ["AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT"],  # deployment name
    azure_api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-15-preview"),
)

from typing import Optional, List

class ChunkMetadata(LanceModel):
    """
    You must order the fields in alphabetical order.
    This is 
    """
    filename: Optional[str]
    page_numbers: Optional[List[int]]
    title: Optional[str]


# Define the main Schema (auto-embedding)
class Chunks(LanceModel):
    text: str = func.SourceField()
    vector: Vector(func.ndims()) = func.VectorField()  # type: ignore
    metadata: ChunkMetadata

table = db.create_table("docling", schema=Chunks, mode="overwrite")

# --------------------------------------------------------------
# Prepare the chunks for the table
# --------------------------------------------------------------
processed_chunks = [
    {
        "text": chunk.text,
        "metadata": {
            "filename": chunk.meta.origin.filename,
            "page_numbers": (
                [
                    page_no
                    for page_no in sorted(
                        set(
                            prov.page_no
                            for item in chunk.meta.doc_items
                            for prov in item.prov
                        )
                    )
                ]
                or None
            ),
            "title": chunk.meta.headings[0] if chunk.meta.headings else None,
        },
    }
    for chunk in chunks
]

# --------------------------------------------------------------
# Add the chunks to the table (LanceDB will call Azure OpenAI automatically)
# --------------------------------------------------------------
table.add(processed_chunks)

# --------------------------------------------------------------
# Load the table
# --------------------------------------------------------------
df = table.to_pandas()
print(df.head())
print("rows:", table.count_rows())
