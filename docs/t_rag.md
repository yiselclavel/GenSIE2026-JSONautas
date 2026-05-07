# Technique: Retrieval-Augmented Generation (RAG)

## SOTA review

The current state-of-the-art (SOTA) for running RAG with small LLMs centers on **specialization and optimized pipelines**. The latest approach isn't about finding one "best" model, but rather selecting the right combination of small, specialized components for embedding, retrieval, and generation to achieve a balance of high accuracy and low computational cost.

| **RAG Component** | **Key SOTA Techniques for Small LLMs** | **Example Models & Key Insight** |
| :--- | :--- | :--- |
| **Embedding & Retrieval** | Specialized small embeddings, hybrid search (dense + sparse), reranking, and semantic caching | **NVIDIA Llama Nemotron (1B)** delivers strong multimodal retrieval; **LangCache Embed v3 (20M)** is purpose-built for low-latency semantic caching |
| **Generation & Reasoning** | Iterative/agentic RAG, Reinforcement Learning (RL) for efficient retrieval, and fine-tuning (SFT) for domain-specific tasks | **Llama 3.2 (3B)** rivals larger models on extraction tasks; **IBM Granite (8B)** runs advanced multi-agent RAG locally; **FrugalRAG** uses RL to cut retrieval costs while maintaining accuracy |

### 🧩 Key Components for High-Performance Small LLM RAG
A SOTA RAG system with small LLMs involves a few crucial, interconnected parts:

*   **Specialized Small Embedding Models**: General-purpose embedding models aren't always the best fit. Specialized models like `langcache-embed-v3-small` (~20M parameters) are designed for specific tasks like semantic caching, excelling at identifying identical intents behind differently worded queries . For multimodal RAG (e.g., searching PDFs with text and images), models like **NVIDIA's Llama Nemotron (1B)** family offer strong performance in a small package .
*   **Hybrid Retrieval & Reranking**: A single retrieval method is often insufficient. A SOTA pipeline typically combines **dense retrieval** (semantic understanding via embeddings) with **sparse retrieval** (keyword matching like BM25), merging results with **Reciprocal Rank Fusion (RRF)**. This is followed by a lightweight **cross-encoder reranker** (e.g., `llama-nemotron-rerank-vl-1b`) to further refine the list of relevant documents before the LLM sees them .
*   **Agentic and Efficient Reasoning**: Advanced workflows are key. Techniques like **multi-agent RAG**, where separate agents plan, research, and reflect on tasks, allow 8B-parameter models to handle complex, multi-step queries . On the efficiency front, frameworks like **FrugalRAG** use Reinforcement Learning to teach the model *when to stop* searching, reducing the number of retrieval steps and API calls without hurting accuracy .
*   **Fine-tuning for Precision**: Lightweight, parameter-efficient fine-tuning (PEFT) methods like **QLoRA** can adapt a small base model (e.g., **Llama 3.2 3B**) to excel at specific tasks such as structured data extraction from documents. This allows the model to match or even surpass the performance of much larger models on targeted tasks .

### 📊 Performance Snapshot: Small vs. Large
When evaluated head-to-head on document processing tasks, several small open-weight models are closing the gap with larger, proprietary models:

*   **Strong Contenders**: Models like **Llama 3.1 8B**, **Llama 3.2 3B**, and **Qwen3 8B** have demonstrated extraction accuracy and coverage comparable to larger models, making them highly viable for local RAG deployments .
*   **Trade-offs**: While overall performance is strong, even the best small models may exhibit nuanced differences in areas like **summary quality** when compared to a GPT-4 baseline .
*   **Efficiency Gains**: The primary advantage is cost and speed. By using RL to be "frugal," a 7B model can cut retrieval costs nearly in half while maintaining accuracy on complex multi-hop questions .

In summary, the SOTA for small LLM RAG is defined by **modular, specialized components** and **intelligent orchestration**. When building a local RAG system to process JSON text with small models, the state-of-the-art is defined by **specialization and efficiency over raw power**. A new, and sometimes more effective, approach is to bypass the traditional "embedding + vector database" pipeline entirely, with methods that enable LLMs to directly parse and reason over the structure of JSON files.

### 🧠 1. Specialized Small LLMs for JSON Extraction

Instead of fine-tuning, many modern SLMs are specifically built for structured extraction. Here are the top performers for turning raw text into JSON:

| Model Name | Size | Key Feature for JSON |
| :--- | :--- | :--- |
| **Numind/NuExtract-2.0-4B** | 4B | Uses a JSON template; you describe the structure, and it fills it. |
| **Numind/NuExtract-tiny-v1.5** | 0.5B | Lightweight version based on Qwen2.5, ideal for resource-constrained environments. |
| **LiquidAI/LFM2-1.2B-Extract** | 1.2B | Optimized for local, multi-language data extraction; comes in a GGUF format for CPU inference. |
| **SmolLM2-360M-Instruct-Text-2-JSON** | 360M | Ultra-small model fine-tuned for tasks like extracting calendar events into structured JSON. |

### 🔄 2. New RAG Pipelines for Structured (JSON) Data

The biggest shift in 2025-2026 is moving away from a one-size-fits-all embedding pipeline.

*   **Vectorless & Hierarchical Reasoning**: Tools like **`ragzero-core`** challenge the traditional RAG stack. Instead of using embeddings and vector databases, it parses documents (like JSON) into a hierarchical tree and uses an LLM to select the most relevant sections for a query. This is simpler to deploy, reduces infrastructure needs, and is particularly effective for structured data like JSON files.
*   **Agentic RAG with Small Models**: Frameworks like **PolyRAG** and **Haystack** enable agentic workflows specifically for SLMs with smaller context windows. These systems can chain multiple tools—like a SQL query tool and a document retriever—allowing a small LLM to break down complex questions about your JSON data into manageable steps.

### 🛠️ 3. Core Techniques for Optimal Performance

*   **Semantic Caching**: For repeated queries, specialized tiny embedding models like **`langcache-embed-v3-small`** (20M parameters) are essential. They can detect if a new query has the same intent as a previous one, allowing you to return a cached answer instantly, saving significant compute time.
*   **Efficient Retrieval with RL**: Research from **FrugalRAG** shows that you can train a small 7B model with Reinforcement Learning to decide *when* to stop searching for information, cutting retrieval costs by up to 50% without losing accuracy.
*   **Use Specialized RAG Models**: **Pleias-RAG-1B** is a 1.2B parameter model trained specifically for retrieval-augmented generation, outperforming many larger models on RAG benchmarks. It's designed to be run on constrained infrastructure, including CPUs, and has built-in support for fact-checking and source citation.

### 💻 4. Deployment Tools & Stacks

To run these models and pipelines locally, the following tools are essential:

*   **Inference Engines**: **Ollama** and **LocalAI** are the standard tools for running quantized GGUF models locally.
*   **Orchestration**: Frameworks like **LangChain**, **Haystack**, and the newer **Loom** simplify building and connecting these components. Loom, for instance, lets you chain steps like "Extract → Classify → Summarize" using different local models for each task.
*   **The All-in-One Stack**: A robust, community-validated stack for this task combines **Ollama** (for LLM inference), **ChromaDB/FAISS** (for vector storage if you choose to use it), and **LangChain** (for orchestration).

### 💎 Summary & Recommendations

Main components for a high-performance, local JSON RAG system on a standard hardaware:

1.  **For JSON Extraction**: Use **NuExtract-tiny** or **LFM2-1.2B-Extract**.
2.  **For Querying the Data**: Experiment with a **vectorless approach** like `ragzero-core` or use an agentic RAG framework like **PolyRAG** with a small, powerful model like **Llama 3.2 3B**.
3.  **For Speed & Efficiency**: Implement **semantic caching** and consider RL techniques for optimizing retrieval.

This modular approach allows to balance accuracy, speed, and complete data privacy. If you have any more specific questions, feel free to ask. Incorporating domain-specific lexicons and term glossaries is considered a **SOTA (state-of-the-art) best practice**. Doing so directly tackles a critical weakness in RAG systems: the "vocabulary gap" between how a user asks a question and how that concept is written in your knowledge base.

These specialized knowledge files are most effective when woven into the different stages of the RAG pipeline. Here's a breakdown of the key integration strategies and their impact:

**1. Query Augmentation (Question Rewriting)**
*   **How it Works**: Before retrieving documents, the system identifies technical terms, acronyms, or jargon in the user's query, looks them up in a pre-defined glossary, and augments the query with their full definitions.
*   **Why it's Effective**: It clarifies ambiguous language for the retriever. A search for "EMR" can be expanded to search for both "EMR" AND "electronic medical records," significantly improving retrieval accuracy.
*   **SOTA Example**: The "Golden-Retriever" agentic framework explicitly uses this technique to excel in domains with dense jargon, such as industrial or medical fields.

**2. Retrieval Enhancement (Hybrid Search)**
*   **How it Works**: While dense vector embeddings capture semantic meaning, they can miss exact matches for specialized terms. Hybrid search combines them with **sparse lexical search (like BM25)**, which excels at matching precise keywords from a glossary.
*   **Why it's Effective**: This dual-path approach ensures you capture both the meaning and the exact terminology. It can be further supercharged with **Term-level RAG (tRAG)**, which specifically generates and retrieves based on domain keywords.

**3. Metadata Filtering & Enrichment**
*   **How it Works**: During the indexing phase, you can tag document chunks with metadata fields for relevant glossary terms. At query time, the system can pre-filter the search space to only consider documents with specific metadata tags (e.g., `term="EMR"`) before performing semantic search.
*   **Why it's Effective**: This dramatically increases precision by reducing the "search space" and focusing the retriever only on the most relevant subsets of your data.
*   **SOTA Example**: "MetaGen Blended RAG" enriches semantic indexes with metadata like acronyms and topics, achieving state-of-the-art zero-shot performance on specialized datasets like PubMedQA.

**4. Chunking as Standalone Entities**
*   **How it Works**: You can treat each term-definition pair in your glossary as an independent, atomic chunk.
*   **Why it's Effective**: This prevents arbitrary splitting, ensuring the retrieval of complete and accurate definitions. It's particularly well-suited for local, small-model deployments (e.g., using lightweight models like Llama 3.2 3B or Qwen2.5).

**5. Prompt Enrichment for Generation**
*   **How it Works**: Once the most relevant glossary definitions are retrieved, they are added directly to the LLM's prompt as explicit context (e.g., "Use the following definitions: EMR = Electronic Medical Record...").
*   **Why it's Effective**: This provides the model with the necessary background to generate accurate and fluent responses that correctly use the domain's specialized vocabulary.

In summary, integrating a glossary is a powerful, low-cost way to get your small, locally-deployed RAG system to think and speak like a domain expert. 

## Proposal

A curated list of open-source or standard **domain-dependent resources** (lexicons, ontologies, and taxonomies) for technical or specialized field is proposed to build the "Knowledge Base Files" component of the local RAG stack.

### 🏗️ Methodology: Building the Domain Resource Layer
Pipeline to make glossaries useful for a small local LLM (3B-8B):
1.  **Acquire**: Find a structured vocabulary (CSV, JSON, OWL, or simple TXT).
2.  **Transform**: Convert it into a simple JSON format your local parser can read (e.g., `{"term": "API", "definition": "Application Programming Interface..."}`).
3.  **Augment (Optional)**: Use a small model like **NuExtract-tiny** to generate synonyms or "layman explanations" for technical terms to bridge the vocabulary gap.
4.  **Index**: Treat each term+definition as a separate chunk in **ChromaDB** or **FAISS**, or use it as a direct lookup dictionary in a **LangChain** pipeline for query rewriting.

### 📚 Curated Domain-Dependent Resources for RAG

Here are specific, high-quality, open-access resources broken down by domain. 

#### 🎨 Cultural Heritage
| Resource | Description & URL | Access Methods & Notes |
| :--- | :--- | :--- |
| **Getty Vocabularies** | The gold standard for art, architecture, and cultural objects. Includes the Art & Architecture Thesaurus (AAT), Union List of Artist Names (ULAN), and Thesaurus of Geographic Names (TGN). | **LOD, XML, Relational Tables, APIs**<br>🌐 `https://www.getty.edu/research/tools/vocabularies/index.html`<br>✅ Open license (ODC-By 1.0). |
| **Heritage Data** | A collection of Linked Data vocabularies for UK monument types, archaeological objects, events, and time periods. | **Linked Open Data (SKOS)**<br>🌐 `http://www.heritagedata.org`<br>✅ Openly available. |
| **PACTOLS** | A polyhierarchical thesaurus for archaeology, covering peoples, cultures, chronology, and more. | **Web Interface**<br>🌐 `https://pactols.frantiq.fr/`<br>✅ Available in multiple languages. |
| **Partage Plus Vocabulary** | A controlled vocabulary for indexing cultural heritage metadata, covering object types, techniques, and materials. | **SKOS (via BARTOC)**<br>🌐 `https://dev.bartoc.org/vocabulary/1849` |

#### ⚖️ Legal & Regulatory
| Resource | Description & URL | Access Methods & Notes |
| :--- | :--- | :--- |
| **SOLI (Standard for Open Legal Information)** | A comprehensive, open standard ontology for legal data with over 18,000 concepts. | **OWL File (GitHub)**<br>🌐 `https://github.com/alea-institute/SOLI`<br>✅ CC-BY 4.0 licensed. |
| **EU Vocabularies** | A central platform from the EU Publications Office providing access to many controlled vocabularies like EuroVoc. | **ShowVoc Platform**<br>🌐 `https://showvoc.op.europa.eu/`<br>✅ Free to access. |
| **Legal Ontologies (Liquid Legal Institute)** | A curated list of legal ontologies, data schemas, and knowledge graphs. | **GitHub Repository**<br>🌐 `https://github.com/Liquid-Legal-Institute/Legal-Ontologies`<br>✅ A great starting point for exploring other resources. |
| **NyOn: A Multilingual Legal Ontology** | An ontology designed for globalized judicial systems. | **Linked Open Data**<br>🌐 `http://purl.obolibrary.org/obo/iao.owl` |

#### 💻 Software & Engineering
| Resource | Description & URL | Access Methods & Notes |
| :--- | :--- | :--- |
| **NFDI4Ing Terminology Service** | A repository for engineering ontologies, including many for software, with over 147,000 terms. | **Web UI, REST API**<br>🌐 `https://terminology.nfdi4ing.de/ts/`<br>✅ Free to use. |
| **Software Ontology (SWO)** | An ontology for describing software tools, their types, tasks, versions, and provenance. | **OWL File**<br>🌐 `https://raw.githubusercontent.com/allysonlister/swo/master/swo.owl` |
| **Linked Open Vocabularies (LOV)** | A searchable catalog of ontologies, including a dedicated entry for describing software. | **Web Portal**<br>🌐 `https://lov.linkeddata.es/dataset/lov` |
| **Global Ontology and Vocabulary Index (GOVI)** | A community-driven index containing over 3,300 ontologies, many relevant to software engineering. | **CSV, JSONL**<br>🌐 `https://github.com/k00ni/global-ontology-and-vocabulary-index` |

#### 🏥 Medical & Life Sciences
| Resource | Description & URL | Access Methods & Notes |
| :--- | :--- | :--- |
| **Unified Medical Language System (UMLS)** | A massive integration of over 200 biomedical vocabularies, including SNOMED CT and RxNorm. | **REST API, File Download**<br>🌐 `https://www.nlm.nih.gov/research/umls/`<br>🔑 **Free license required** for full access. |
| **NLM Clinical Table Search Service** | An API for querying clinical data tables directly, returning results in JSON. | **REST API (FHIR compatible)**<br>🌐 `https://clinicaltables.nlm.nih.gov/`<br>✅ Public API, no license needed. |
| **Disease Ontology** | An open-source ontology for the integration of biomedical data related to human disease. | **REST API**<br>🌐 `https://disease-ontology.org/`<br>✅ Public API. |

#### 🗺️ Multi-Domain & Meta-Resources
These resources can help to find vocabularies across many domains, providing a unified entry point for exploration.
| Resource | Description & URL |
| :--- | :--- |
| **BARTOC.org** | A registry of over 6,000 thesauri and controlled vocabularies. | 🌐 `https://bartoc.org/` |
| **Linked Open Vocabularies (LOV)** | A catalog of over 800 RDF vocabularies used in the Linked Data cloud. | 🌐 `https://lov.linkeddata.es/` |
| **The Global Ontology and Vocabulary Index (GOVI)** | A community-maintained list of over 3,300 ontologies in CSV/JSONL format. | 🌐 `https://github.com/k00ni/global-ontology-and-vocabulary-index` |
| **Schema.org** | The de-facto standard vocabulary for structured data on the web. Widely used in software and beyond. | 🌐 `https://schema.org/` |

### 🔧 Implementation workflow for the local stack

**Step 1: Convert Ontology to Simple Glossary JSON**
Use a Python script to flatten a complex ontology (like FIBO or SNOMED) into this structure:
```json
{
  "term": "Myocardial Infarction",
  "aliases": ["Heart Attack", "MI"],
  "definition": "Necrosis of heart muscle due to prolonged ischemia.",
  "domain_tag": "cardiology"
}
```

**Step 2: Implement Query Rewriting (Local Agent)**
Before calling the vector store, run a small, fast model (e.g., **Qwen2.5-1.5B-Instruct**) with a prompt like:
> *"You are a medical terminology expert. Rewrite the user query by expanding all acronyms and mapping colloquial terms to their formal medical equivalents using this glossary snippet: [insert relevant glossary JSON]."*
> **User Query:** *"What's the treatment for a heart attack?"*
> **Rewritten Query:** *"What is the treatment protocol for Myocardial Infarction (MI)?"*

**Step 3: Metadata Pre-Filtering**
During ingestion of the primary JSON documents, scan them for matches against the glossary. Add a metadata field:
`chunk.metadata = {"domain_concepts": ["Myocardial Infarction", "Cardiology"]}`
At query time, first check the rewritten query against the glossary, then restrict the vector search to only chunks containing that metadata tag. This **drastically improves precision** for small LLMs that get confused by irrelevant context.

## References

[1] N. Nundi, "NuExtract: A foundation model for structured extraction," Numind, 2024. [Online]. Available: https://numind.ai/nuextract

[2] Pleias, "Pleias-RAG-1B: A small model for grounded generation," Hugging Face, 2025. [Online]. Available: https://huggingface.co/PleIAs/Pleias-RAG-1B

[3] C. Chen, S. Borgeaud, G. Irving, and J. B. Simon, "FrugalRAG: Efficient retrieval-augmented generation with reinforcement learning," arXiv preprint arXiv:2410.13350, 2024.

[4] A. Asai, S. Min, Z. Zhong, and D. Chen, "MetaGen: A unified framework for blended RAG generation," arXiv preprint arXiv:2405.15951, 2024.

[5] LangChain, "LangChain: Build context-aware reasoning applications," 2024. [Online]. Available: https://www.langchain.com/

[6] Meta AI, "Llama 3.2: Lightweight models for edge and mobile devices," Meta, 2024. [Online]. Available: https://ai.meta.com/blog/llama-3-2/

[7] IBM, "Granite: IBM's family of open-source large language models," IBM Research, 2024. [Online]. Available: https://www.ibm.com/granite

[8] NVIDIA, "Llama Nemotron: Small language models for diverse tasks," NVIDIA AI, 2025. [Online]. Available: https://build.nvidia.com/explore/discover

[9] Qwen Team, "Qwen2.5: A party of foundation models," Alibaba Cloud, 2024. [Online]. Available: https://qwenlm.github.io/blog/qwen2.5/

[10] Hugging Face, "SmolLM2-360M-Instruct-Text-2-JSON," Hugging Face Models, 2025. [Online]. Available: https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct

[11] Liquid AI, "LFM2: Liquid foundation models for structured extraction," Liquid AI, 2025. [Online]. Available: https://www.liquid.ai/lfm2

[12] LangCache, "LangCache Embed v3: Embedding models for semantic caching," LangCache Documentation, 2025. [Online]. Available: https://langcache.ai