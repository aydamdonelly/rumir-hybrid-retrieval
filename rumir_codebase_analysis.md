# RUMIR Retrieval System Analysis

## Overview
This is a comprehensive information retrieval research system that implements hybrid search combining lexical (BM25) and semantic (vector) retrieval methods on BEIR datasets. The system includes advanced features like cross-encoder reranking, token enrichment, and multiple fusion strategies.

## Core Architecture

### 1. Base Retriever Interface (`src/retrieval/base.py`)
All retrievers inherit from `BaseRetriever` which provides:
- **Abstract `search()` method**: Core search interface returning `List[Dict[str, Any]]`
- **Batch processing**: `batch_search()` and `search_from_dict()` methods
- **Result formatting**: Score normalization, ranking, and metadata handling
- **Standard result format**: 
  ```python
  {
    "chunk_id": str,
    "doc_id": str, 
    "text": str,
    "score": float,
    "rank": int,
    "normalized_score": float,  # optional
    # ... metadata fields
  }
  ```

### 2. Retriever Registry System (`src/retrieval/registry.py`)
- **Centralized registration**: All retrievers registered with metadata (category, dependencies, descriptions)
- **Dynamic instantiation**: `retriever_registry.get_retriever(name, dataset_name, **kwargs)`
- **Dependency checking**: Validates required indices exist (BM25, vector, etc.)
- **Categories**: "lexical", "semantic", "hybrid", "neural"

## Core Retriever Implementations

### 1. Lexical Retrieval
**BM25Retriever** (`src/retrieval/basic_bm25_retriever.py`):
- Uses LanceDB with Tantivy for full-text search
- Enhanced text analyzer: stemming + stopword removal
- Query preprocessing for special characters
- Supports phrase search and filters

### 2. Semantic Retrieval  
**SemanticRetriever** (`src/retrieval/semantic_retriever.py`):
- Uses IBM Granite embeddings (1024-dim, L2-normalized)
- LanceDB vector index with IVF_PQ compression
- Converts cosine distance to similarity scores
- Caches vector tables for performance

### 3. Hybrid Fusion
**RRFRetriever** (`src/retrieval/fusion_retriever.py`):
- Reciprocal Rank Fusion: `score = 1/(k + rank)`
- Combines BM25 + semantic results
- Configurable k parameter (10, 30, 60, 120, 150, 180)
- Tracks fusion sources and overlap analysis

## Advanced Retrieval Methods

### 1. Cross-Encoder Reranking
**RerankedRetriever** (`src/retrieval/reranked_retriever.py`):
- Uses MiniLM and/or BGE cross-encoders
- Retrieves 2×k results, reranks top-k
- Applied to BM25, semantic, or RRF base retrievers

### 2. Token-Enhanced Retrievers (`src/retrieval/dual_retrievers.py`)
Advanced retrievers that extract important tokens from initial results:

**DualRetriever Base Class**:
- Extracts top `i` tokens from `j` documents
- Uses cross-encoder to score token importance
- Re-searches with enhanced query: `original_query + extracted_tokens`

**Specific Dual Implementations**:
- `DualBM25Retriever`: Token-enhanced BM25
- `DualSemanticIVFPQRetriever`: Token-enhanced semantic search
- `DualBM25RerankedRetriever`: Token-enhanced reranked BM25
- `DualSemanticIVFPQRerankedRetriever`: Token-enhanced reranked semantic

**Semantic Enrichment Methods**:
- `SemanticEnrichedBM25Retriever`: Semantic → extract tokens → BM25
- `SemanticEnrichedRRFRetriever`: Semantic → extract tokens → RRF fusion
- `SemanticEnrichedScoreFusionRetriever`: Cross-encoder fusion of enriched results

### 3. Consensus Retrieval
**ConsensusRetriever** (`src/retrieval/consensus_retriever.py`):
- Prioritizes chunks appearing in both BM25 and semantic results
- Cross-encoder ranking for final ordering

## Data Flow Architecture

### 1. Dataset Processing
```
BEIR Datasets → DatasetLoader → Chunking → Embedding → Indexing
```
- **Input**: BEIR datasets (queries, corpus, qrels)
- **Processing**: Text chunking, embedding generation
- **Output**: BM25 tables (LanceDB) + Vector indices (LanceDB)

### 2. Retrieval Pipeline  
```
Query → Retriever → Results → Evaluation → Metrics
```
- **Query processing**: Tokenization, embedding generation
- **Index search**: BM25 search + vector search
- **Result fusion**: RRF, cross-encoder scoring
- **Evaluation**: IR metrics (nDCG@10, Recall@100, etc.)

### 3. Index Management
**BM25 Indexing** (`src/indexing/bm25_indexer.py`):
- LanceDB tables with Tantivy FTS
- Schema: `doc_id, text, chunk_id, metadata...`

**Vector Indexing** (`src/indexing/lancedb_vector_indexer.py`):
- LanceDB with IVF_PQ compression
- Schema: `doc_id, text, vector, chunk_id, metadata...`

## Evaluation System

### 1. RUMIREvaluator (`src/evaluation/evaluator.py`)
- Batch evaluation across multiple datasets/retrievers
- IR metrics: nDCG@10, Recall@100, MRR@10, MAP@100
- Cross-encoder evaluation (MiniLM, BGE)
- Performance monitoring (memory, timing)

### 2. Cross-Encoder Integration (`src/evaluation/cross_encoders.py`)
- MiniLM: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- BGE: `BAAI/bge-reranker-base` 
- Token importance scoring for query expansion

## Key Configuration

### Registry-Registered Retrievers
```python
# Lexical
"bm25" → BM25Retriever

# Semantic  
"semantic_ivfpq" → SemanticRetriever(LanceDB)

# Hybrid
"rrf", "rrf_k10", "rrf_k30", etc. → RRFRetriever(various k values)

# Neural
"bm25_reranked" → BM25 + CrossEncoder
"semantic_reranked" → Semantic + CrossEncoder  
"rrf_reranked" → RRF + CrossEncoder
"ce_score_fusion" → CrossEncoder score fusion
"consensus" → ConsensusRetriever
```

### Datasets Supported
BEIR datasets: `nq`, `hotpotqa`, `fiqa`, `scifact`, `scidocs`, `nfcorpus`, `trec-covid`, `fever`, etc.

## Usage Patterns

### 1. Basic Retrieval
```python
from src.retrieval import retriever_registry

retriever = retriever_registry.get_retriever("rrf", "nq")
results = retriever.search("What is machine learning?", top_k=10)
```

### 2. Evaluation
```python
from src.evaluation import RUMIREvaluator

evaluator = RUMIREvaluator(
    dataset_names=["nq", "hotpotqa"],
    retriever_names=["bm25", "semantic_ivfpq", "rrf"]
)
results = evaluator.evaluate_all()
```

### 3. Index Building
```bash
python scripts/build_indices.py --datasets nq hotpotqa --bm25 --lancedb-semantic
```

## Key Research Features

1. **Hybrid Search**: Multiple fusion strategies (RRF, cross-encoder, consensus)
2. **Token Enrichment**: Query expansion using cross-encoder importance scoring
3. **Advanced Reranking**: Neural reranking with multiple cross-encoders
4. **Comprehensive Evaluation**: Full BEIR evaluation with detailed metrics
5. **Flexible Architecture**: Registry-based system for easy experimentation
6. **Performance Optimization**: Index caching, batch processing, efficient vector search

This system provides a complete platform for information retrieval research with state-of-the-art hybrid search capabilities.

---

## Detailed Analysis - Original Content

## 1. HOW IS CHUNKING HANDLED?

### Text Chunker Implementation (`src/data/text_chunker.py`)

The chunking system follows **BEIR best practices** with a simple but effective approach:

#### Core Chunking Strategy:
```python
class TextChunker:
    def __init__(self, max_tokens: int = 512):
        self.max_tokens = max_tokens  # BEIR standard: 512 tokens
        self.token_estimator = SimpleTokenEstimator()  # Uses 1.3 tokens per word ratio
```

#### How Chunking Works:
1. **Token Estimation**: Uses `SimpleTokenEstimator` with 1.3 tokens/word ratio
2. **Conditional Chunking**: Only chunks documents that exceed 512 tokens
3. **Truncation Strategy**: If document > 512 tokens, truncates to ~384 words (95% safety margin)
4. **Single Chunk Per Document**: BEIR standard - one chunk per document maximum

#### Chunking Process:
```python
def chunk_text(self, text: str, doc_id: str = None) -> List[Dict[str, Any]]:
    # 1. Estimate tokens
    estimated_tokens = self.token_estimator.estimate_tokens(text)
    
    # 2. Truncate if necessary (BEIR best practice)
    if estimated_tokens > self.max_tokens:
        words = text.split()
        target_words = int(self.max_tokens / 1.3 * 0.95)  # 95% safety margin
        text = ' '.join(words[:target_words])
    
    # 3. Create single chunk
    chunk = {
        'chunk_id': f"{doc_id}_0",
        'doc_id': doc_id,
        'text': processed_text,
        'chunk_index': 0,
        'is_chunked': False,  # BEIR: single chunk per document
        'estimated_tokens': estimated_tokens,
        'was_truncated': estimated_tokens > self.max_tokens,
        'num_words': len(processed_text.split())
    }
```

#### Key Features:
- **Title + Text Combination**: Combines document title and text with space separator
- **Statistics Tracking**: Tracks truncation rates and empty documents
- **Metadata Preservation**: Maintains original document metadata
- **BEIR Compliance**: Follows BEIR evaluation standards exactly

---

## 2. HOW IS NORMALIZATION HANDLED?

### Score Normalization Strategy

The system uses **selective normalization** - different approaches for different contexts:

#### Individual Retrievers (NO Normalization):
```python
# In basic_bm25_retriever.py line 139
formatted_results = self._format_results(
    results,
    normalize_scores=False,  # No normalization for individual retrievers
    add_metadata=RETRIEVAL_CONFIG.get("return_metadata", True)
)
```

#### Base Retriever Normalization (`src/retrieval/base.py`):
```python
def _normalize_scores(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not results:
        return results
        
    scores = [r["score"] for r in results]
    min_score, max_score = min(scores), max(scores)
    
    if max_score == min_score:
        # All scores are the same
        for result in results:
            result["normalized_score"] = 1.0
    else:
        # Min-max normalization to [0,1]
        for result in results:
            normalized = (result["score"] - min_score) / (max_score - min_score)
            result["normalized_score"] = normalized
```

#### Semantic Retriever Distance-to-Similarity Conversion:
```python
# In semantic_retriever.py - converts L2 distance to cosine similarity
def search(self, query: str, top_k: int = None, **kwargs):
    # LanceDB returns L2 distances, convert to similarities
    for result in raw_results:
        # Convert distance to similarity: sim = 1 - (dist / 2)
        # This works because embeddings are L2-normalized
        distance = result.get("_distance", 0.0)
        similarity = 1.0 - (distance / 2.0)  # Convert to [0,1] similarity
        similarity = max(0.0, min(1.0, similarity))  # Clamp to [0,1]
        result["score"] = similarity
```

#### When Normalization Is Applied:
- **Fusion Methods**: RRF, Consensus, CE Score Fusion normalize before combining
- **Cross-Encoder Reranking**: Uses raw CE scores (no normalization)
- **Individual Retrievers**: Keep raw scores for interpretability
- **Final Results**: Can be normalized via `_format_results()` if requested

---

## 3. DATASET COMPLETENESS VALIDATION

### How Validation Works (`src/data/dataset_validator.py`)

The validation system performs **comprehensive integrity checks** across multiple dimensions:

#### Core Validation Components:

```python
def validate_dataset(self, corpus, queries, qrels, dataset_name):
    # 1. Individual component validation
    corpus_validation = self._validate_corpus(corpus)
    queries_validation = self._validate_queries(queries) 
    qrels_validation = self._validate_qrels(qrels, corpus, queries)
    
    # 2. Cross-component consistency
    consistency_validation = self._validate_consistency(corpus, queries, qrels)
    
    # 3. Completeness analysis
    completeness_validation = self._validate_completeness(corpus, queries, qrels)
```

#### Specific Validation Checks:

**1. Corpus Validation:**
- Documents have required fields (`title`, `text`)
- No empty documents (both title and text missing)
- Valid document structure (documents are dictionaries)

**2. Query Validation:**
- No empty queries
- Calculate average query length
- Ensure all queries are non-empty strings

**3. QRels Validation:**
- **Orphaned Query Check**: QRels reference queries that exist
- **Orphaned Document Check**: QRels reference documents that exist in corpus
- **Relevance Score Validation**: Scores are non-negative integers
- **Reference Integrity**: All doc_ids in qrels exist in corpus

**4. Consistency Validation:**
```python
def _validate_consistency(self, corpus, queries, qrels):
    corpus_ids = set(corpus.keys())
    query_ids = set(queries.keys())
    qrel_query_ids = set(qrels.keys())
    
    # Find referenced document IDs in qrels
    qrel_doc_ids = set()
    for query_rels in qrels.values():
        qrel_doc_ids.update(query_rels.keys())
    
    # Check for consistency issues
    unreferenced_docs = corpus_ids - qrel_doc_ids  # Docs without relevance judgments
    missing_doc_refs = qrel_doc_ids - corpus_ids   # QRels pointing to missing docs
    queries_without_qrels = query_ids - qrel_query_ids  # Queries without judgments
    qrels_without_queries = qrel_query_ids - query_ids  # Orphaned qrels
```

**5. Completeness Validation:**
- **QRels Completeness Ratio**: Percentage of queries that have relevance judgments
- **Warning Thresholds**:
  - < 50% completeness: Critical warning
  - < 80% completeness: Moderate warning
- **Dataset Size Validation**:
  - < 100 documents: "Very small corpus" warning
  - < 10 queries: "Very small query set" warning

#### How It's Used in `prepare_datasets.py`:

```python
def process_single_dataset(dataset_name, loader, chunker, embedder, embed_flag):
    # ... data loading and processing ...
    
    # Automatic validation (line 89)
    if auto_validate:
        validation_result = self.validator.validate_dataset(corpus, queries, qrels, dataset_name)
        if validation_result["overall_status"] != "valid":
            logger.warning(f"Dataset {dataset_name} validation failed: {validation_result['overall_status']}")
            self._log_validation_issues(validation_result)
        else:
            logger.info(f"Dataset {dataset_name} validation passed")
```

#### Validation Output Format:
```python
validation_report = {
    "dataset_name": dataset_name,
    "validation_timestamp": timestamp,
    "overall_status": "valid" | "invalid",
    "corpus_validation": {...},
    "queries_validation": {...}, 
    "qrels_validation": {...},
    "consistency_validation": {...},
    "completeness_validation": {...},
    "summary": {
        "num_documents": len(corpus),
        "num_queries": len(queries),
        "qrels_completeness_ratio": ratio,
        "avg_document_length_words": avg_length,
        # ... more stats
    }
}
```

---

## 4. RETRIEVAL METHOD REGISTRATION SYSTEM

### How Registry and evaluate_retrieval.py Collaborate

The registration system uses a **two-stage process**: automatic registration + manual registration for specialized methods.

#### Stage 1: Automatic Registration (`src/retrieval/registry.py`)

The registry automatically registers default methods when imported:

```python
# Line 433: Automatic initialization
register_default_retrievers()

def register_default_retrievers():
    # Core methods
    retriever_registry.register(
        name="bm25",
        retriever_class=BM25Retriever,
        description="BM25 with enhanced analyzer (stemming + stopword removal)",
        category="lexical",
        dependencies=["bm25_index"]
    )
    
    retriever_registry.register(
        name="semantic_ivfpq", 
        retriever_class=lambda dataset_name, **kwargs: SemanticRetriever(
            dataset_name, index_type="LanceDB", **kwargs
        ),
        description="Dense retrieval using IBM Granite embeddings + LanceDB vector index (IVF_PQ)",
        category="semantic", 
        dependencies=["lancedb_vector", "embeddings"]
    )
    
    # RRF variants with different k values
    retriever_registry.register(
        name="rrf",
        retriever_class=RRFRetriever,
        description="Reciprocal Rank Fusion combining BM25 and semantic search (k=60, default)",
        category="hybrid",
        dependencies=["bm25_index", "vector_index"]
    )
    
    # Multiple RRF variants: rrf_k10, rrf_k30, rrf_k60, rrf_k120, rrf_k150, rrf_k180
    # Cross-encoder methods: bm25_reranked, semantic_reranked, rrf_reranked
    # Advanced fusion: ce_score_fusion, consensus
```

#### Stage 2: Manual Registration in evaluate_retrieval.py

The evaluation script **manually registers specialized methods** that aren't in the default registry:

```python
# Lines 148-249: Manual registration of reranked retrievers
if "bm25_reranked" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="bm25_reranked",
        retriever_class=lambda dataset_name, **kwargs: BM25RerankedRetriever(
            base_retriever=BM25Retriever(dataset_name), **kwargs
        ),
        description="BM25 results reranked by cross-encoder (retrieves 2*k for reranking)",
        category="neural",
        dependencies=["bm25_index"],
    )

# Register dual retrievers (new experimental methods)
if "dual_bm25" not in retriever_registry._retrievers:
    retriever_registry.register(
        name="dual_bm25",
        retriever_class=DualBM25Retriever,
        description="Dual BM25: extract tokens from initial results and re-search",
        category="hybrid",
        dependencies=["bm25_index"],
    )

# ... more dual retrievers and semantic_enriched methods
```

#### Collaboration Pattern:

1. **Import Time**: Registry auto-registers basic methods
2. **Script Startup**: evaluate_retrieval.py checks for missing specialized methods
3. **Conditional Registration**: Only registers if not already present (avoids conflicts)
4. **Dynamic Method Creation**: Creates wrapper/lambda functions for parameterized methods

#### Registry Dependency Checking System:

```python
def check_dependencies(self, name: str, dataset_name: str) -> Dict[str, bool]:
    dependencies = self._retrievers[name]["dependencies"]
    status = {}
    
    for dep in dependencies:
        if "bm25" in dep.lower():
            # Check BM25 indices (LanceDB tables)
            indexer = BM25Indexer()
            tables = indexer.list_tables()
            expected_table = f"{dataset_name}_bm25"
            status[dep] = expected_table in tables
            
        elif "vector_index" in dep.lower():
            # Check both FAISS and LanceDB
            has_vector_index = False
            
            # Try LanceDB first
            try:
                vector_indexer = LanceDBVectorIndexer()
                vector_tables = vector_indexer.list_tables()
                expected_vector_table = f"{dataset_name}_vector"
                has_vector_index = expected_vector_table in vector_tables
            except:
                pass
                
            # Fallback to FAISS if needed
            if not has_vector_index:
                try:
                    indexer = FAISSIndexer()
                    indices = indexer.list_indices()
                    has_vector_index = any(dataset_name in index for index in indices)
                except:
                    pass
                    
            status[dep] = has_vector_index
```

---

## 5. BM25 RETRIEVER IMPLEMENTATION DETAILS

### Query Preprocessing (`src/retrieval/basic_bm25_retriever.py`)

The BM25 retriever implements **robust query preprocessing** to handle problematic characters:

```python
def _preprocess_query(self, query: str) -> str:
    if not query:
        return query
    
    # 1. Replace smart quotes with regular quotes
    query = query.replace('"', '"').replace('"', '"').replace(''', "'").replace(''', "'")
    
    # 2. Handle unbalanced quotes
    quote_count = query.count('"')
    if quote_count % 2 != 0:
        query = query.replace('"', '')  # Remove all quotes if unbalanced
    
    # 3. Remove ALL apostrophes - the search engine can't handle them
    # This converts "it's" -> "its", "don't" -> "dont", etc.
    query = query.replace("'", "")
    
    # 4. Remove ALL problematic punctuation
    # Keep only: letters, numbers, spaces, and hyphens
    query = re.sub(r'[^\w\s\-]', ' ', query)
    
    # 5. Clean up multiple spaces and extra whitespace
    query = ' '.join(query.split())
    
    return query.strip()
```

#### Why This Preprocessing Is Necessary:
- **Tantivy Search Engine**: The underlying search engine breaks on certain punctuation
- **Apostrophe Handling**: Contractions like "it's" cause search failures
- **Quote Balancing**: Unbalanced quotes break phrase search
- **Unicode Issues**: Smart quotes from copy-paste operations cause problems

### Phrase Search Implementation:

```python
def search(self, query: str, top_k: int = None, phrase_search: bool = False, filters: Dict[str, Any] = None, **kwargs):
    # Preprocess query
    processed_query = self._preprocess_query(query)
    
    # Perform search
    if phrase_search:
        raw_results = self.indexer.phrase_search(
            query=processed_query,
            table_name=self.table_name,
            limit=top_k
        )
    else:
        raw_results = self.indexer.search(
            query=processed_query,
            table_name=self.table_name,
            limit=top_k,
            filters=filters  # LanceDB-style filters supported
        )
```

### Filter Support:

The BM25 retriever supports **LanceDB-style filters** passed directly to the underlying indexer:

```python
# Example filter usage (hypothetical)
filters = {
    "metadata.category": "science",
    "doc_length": {"$gt": 100}  # Documents with > 100 words
}
results = bm25_retriever.search("quantum physics", filters=filters)
```

### Enhanced Analyzer Features:

The BM25 indexer uses an **enhanced Tantivy analyzer** with:

```python
# From get_retriever_info() - line 202-209
"features": {
    "stemming": True,           # Porter stemming
    "stopwords": True,          # English stopword removal  
    "lowercasing": True,        # Case normalization
    "phrase_search": True,      # Exact phrase matching
    "filters": True,            # LanceDB filter support
    "query_preprocessing": True # Robust query cleaning
}
```

### Result Standardization:

```python
def _convert_bm25_results(self, raw_results):
    for result in raw_results:
        standardized = {
            "chunk_id": result["chunk_id"],
            "doc_id": result["doc_id"], 
            "text": result["text"],
            "score": result.get("_score", 0.0),  # LanceDB FTS score
            
            # Metadata preservation
            "num_words": result.get("num_words", 0),
            "start_word": result.get("start_word", 0),
            "end_word": result.get("end_word", 0),
            "original_title": result.get("original_title", ""),
            "original_text": result.get("original_text", ""),
            
            # Retriever tracking
            "retriever_type": "bm25",
            "table_name": self.table_name
        }
```

---

## 6. ENTRY POINT ANALYSIS

### `scripts/evaluate_retrieval.py` - Main Evaluation Entry Point

**Purpose**: Comprehensive retrieval evaluation with cross-encoder scoring and token analysis.

**Key Capabilities**:
- Multi-dataset evaluation with 47+ retrieval methods
- Cross-encoder reranking (MiniLM, BGE)
- Token importance analysis for query enhancement
- Dual evaluation mode (original vs enhanced queries)
- Comprehensive metrics (MRR, NDCG, Precision, Recall)

### `scripts/build_indices.py` - Index Building Entry Point  

**Purpose**: Build BM25 and LanceDB vector indices from processed datasets.

**Process**:
1. Load processed chunks and embeddings
2. Build BM25 index with enhanced analyzer (stemming + stopwords)
3. Build LanceDB vector index with IVFPQ compression
4. Test indices with sample queries

### `scripts/prepare_datasets.py` - Dataset Preparation Entry Point

**Purpose**: Complete BEIR dataset preparation pipeline.

**Pipeline**:
1. **Load BEIR datasets** (with fallback split handling)
2. **Chunk documents** (512 token limit, conditional chunking)  
3. **Generate embeddings** (IBM Granite, with caching)
4. **Validate datasets** (completeness, consistency, integrity)
5. **Save processed data** (pickle, parquet, JSON formats)

---

## 7. SYSTEM ARCHITECTURE SUMMARY

### Data Flow:
```
BEIR Datasets → prepare_datasets.py → Processed Data → build_indices.py → Indices → evaluate_retrieval.py → Results
```

### Key Design Patterns:
- **Registry Pattern**: Centralized retrieval method management
- **Wrapper Pattern**: Reranking, dual retrieval enhancements  
- **Strategy Pattern**: Multiple fusion strategies (RRF, Consensus, CE Score)
- **Template Method**: Base retriever interface with standard workflow
- **Dependency Injection**: Cross-encoder evaluators passed to methods
- **Caching Strategy**: Embedding and index caching for performance

### Technology Stack:
- **Storage**: LanceDB (replacing FAISS) for both text and vector indices
- **Embeddings**: IBM Granite 30M English model
- **Search Engines**: Tantivy (full-text), LanceDB ANN (vector)
- **Evaluation**: BEIR-compatible metrics with chunking extensions
- **Neural Models**: Cross-encoder reranking (MiniLM, BGE)

This architecture provides a comprehensive, research-grade retrieval evaluation framework with strong emphasis on robustness, reproducibility, and extensibility.