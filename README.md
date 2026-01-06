# Streamlit App
Run the app using streamlit run .\5-chat.py
![alt text](images/image-app-1.png)
![alt text](images/image-app-2.png)

# About Docling

🧠 1. Does Docling use an LLM? If so, which one?

Short answer:
Docling itself is not primarily an LLM like GPT or Claude. It’s a document understanding and conversion toolkit that uses a mix of pre-trained models behind the scenes—mostly vision and layout models—rather than a large language model for text generation. 
GitHub
+1

What models are involved inside Docling

Depending on your configuration and the type of task you’re doing:

✅ Layout + Structure Models

These are machine learning models trained for layout understanding:

DocLayNet — a specialized layout model for identifying text blocks, tables, images, headings, etc. 
Ylang Labs

TableFormer — for detecting and reconstructing tables into structured cell grids. 
Ylang Labs

✅ Vision-Language Models (optional)

Docling can use vision-language models for end-to-end PDF/image interpretation:

SmolDocling (≈256M parameters, local VLM)

Qwen-VL, Pixtral, Gemma3, Phi4 multimodal variants (if you choose them) 
docling-project.github.io

These are not super large generative LLMs by default—they are smaller, vision-aware models optimized for document parsing and layout understanding.

⚠️ LLMs like GPT are not used by default*

Docling’s core conversion (DocumentConverter.convert) does not invoke an external large language model (like OpenAI’s GPT or Cohere) unless you explicitly integrate it via LangChain, LlamaIndex, or another RAG/LLM framework. 
LangChain Docs

So: Docling itself is not an LLM—it’s more like a document parser + layout understanding models.

# 1-Extraction
### When running docling for the first time, below is the console output. It downloads a set of models to run extraction

![alt text](images/image.png)
![alt text](images/image-2.png)

# 2-Chunking
## Document Extraction & Token-Safe Chunking (Azure OpenAI–Ready)

This pipeline extracts content from PDFs and splits it into token-safe chunks that are compatible with OpenAI and Azure OpenAI models.

### How it works

1. **Document extraction (local)**
   - `DocumentConverter` downloads and parses the PDF locally using Docling.
   - Produces a structured document with sections, paragraphs, and layout metadata.
   - No LLMs or external APIs are used.

2. **OpenAI-compatible tokenization**
   - A lightweight tokenizer wrapper is used around `tiktoken` (`cl100k_base`).
   - Matches tokenization used by OpenAI and Azure OpenAI models.
   - Implements `__len__` and `__bool__` to remain compatible with Docling’s `HybridChunker`.
   - Used only for token counting, not semantic processing.

3. **Hybrid chunking**
   - `HybridChunker` walks the structured document and groups content into chunks.
   - Chunk boundaries respect both semantic structure and a maximum token limit.
   - Each chunk is guaranteed to stay within the specified token budget.

4. **Azure OpenAI (optional)**
   - An `AzureOpenAI` client is initialized but not invoked during extraction or chunking.
   - No data is sent to Azure unless an explicit embeddings or chat call is made.

### Key guarantees

- All extraction and chunking run entirely locally
- Token counts align with OpenAI / Azure OpenAI models
- Output chunks are safe for embeddings, RAG, or summarization
- External APIs are only used when explicitly called

# 3-Embedding
## PDF → Docling → Azure OpenAI Embeddings → LanceDB

This pipeline extracts content from a PDF, splits it into token-safe chunks, generates embeddings using Azure OpenAI, and stores the results in LanceDB using its auto-embedding workflow.

### Overview

The process consists of four stages:

1. Local document extraction with Docling  
2. Token-aware chunking using HybridChunker  
3. Embedding generation via Azure OpenAI  
4. Vector storage and indexing in LanceDB  

All document parsing and chunking occur locally. Azure OpenAI is only contacted when embeddings are generated during database insertion.

---

### Document Extraction

Docling downloads and parses the PDF into a structured document containing paragraphs, headings, and layout metadata. This step is CPU-only and does not rely on any LLMs or external AI services.

---

### Token-Safe Chunking

HybridChunker walks the structured document and groups content into chunks based on semantic boundaries and a maximum token limit. A custom tokenizer backed by OpenAI’s tokenization scheme is used to ensure accurate token counts that align with Azure OpenAI models. This prevents oversized inputs before embedding.

---

### Azure OpenAI Embeddings

LanceDB does not natively support Azure OpenAI, so a small custom registry backend is used to register an `azure_openai` embedding provider. This allows LanceDB’s standard auto-embedding workflow to call Azure OpenAI embeddings using a deployment name.

Embeddings are generated automatically when data is added to the table—no manual embedding loop is required.

---

### LanceDB Schema and Storage

The LanceDB schema defines:
- A text field marked as the embedding source
- A vector field to store the resulting embedding
- Structured metadata including filename, page numbers, and section title

When records are inserted, LanceDB automatically:
1. Sends the text to Azure OpenAI
2. Receives the embedding vectors
3. Stores vectors and metadata together

---

### Key Properties

- All PDF parsing and chunking run locally  
- Token limits are enforced before embedding  
- Azure OpenAI is used via deployments, not public OpenAI endpoints  
- Embeddings are generated only at insert time  
- Output is ready for semantic search, RAG, and analytics  

---

### Result

The final LanceDB table contains token-safe text chunks, Azure OpenAI embeddings, and rich document metadata, providing a clean foundation for downstream retrieval and reasoning workflows.

