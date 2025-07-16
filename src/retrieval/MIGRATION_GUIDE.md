# Migration Guide: New Composition-Based Retrieval Architecture

## Overview

The retrieval module has been refactored to use a composition-based architecture that eliminates complex inheritance hierarchies and code duplication. This guide shows how to migrate from the old architecture to the new one.

## Key Changes

### Before (Old Architecture)
- Complex inheritance chains with duplicate code
- Multiple retriever classes with similar functionality
- 8+ files with ~2100 lines of code
- Manual registry with complex dependency checking

### After (New Architecture)  
- Composition-based design with pluggable components
- Single `UnifiedRetriever` class using components and strategies
- 4 core files with ~800 lines of code
- Simple factory pattern for easy creation

## Migration Examples

### 1. Basic BM25 Retriever

**OLD:**
```python
from src.retrieval import BM25Retriever

retriever = BM25Retriever(dataset_name="scidocs")
results = retriever.search("covid vaccine", top_k=10)
```

**NEW:**
```python
from src.retrieval import RetrieverFactory

retriever = RetrieverFactory.create_retriever("bm25", "scidocs")
results = retriever.search("covid vaccine", top_k=10)
```

### 2. RRF Retriever

**OLD:**
```python
from src.retrieval import RRFRetriever

retriever = RRFRetriever(dataset_name="scidocs", rrf_alpha=60)
results = retriever.search("covid vaccine", top_k=10)
```

**NEW:**
```python
from src.retrieval import RetrieverFactory

retriever = RetrieverFactory.create_retriever("rrf", "scidocs", rrf_alpha=60)
results = retriever.search("covid vaccine", top_k=10)
```

### 3. Configurable RRF + Cross-Encoder

**OLD:**
```python
from src.retrieval import ConfigurableRRFCERetriever

retriever = ConfigurableRRFCERetriever(
    dataset_name="scidocs",
    bm25_candidates=500,
    semantic_candidates=500,
    final_k=100,
    ce_model="minilm"
)
results = retriever.search("covid vaccine", top_k=10)
```

**NEW:**
```python
from src.retrieval import RetrieverFactory

retriever = RetrieverFactory.create_retriever("rrf_ce", "scidocs", 
                                             ce_model="minilm")
results = retriever.search("covid vaccine", top_k=10)
```

### 4. Registry Usage

**OLD:**
```python
from src.retrieval import retriever_registry

retriever = retriever_registry.get_retriever("rrf", "scidocs")
available = retriever_registry.list_retrievers()
```

**NEW:**
```python
from src.retrieval import get_retriever, list_available_retrievers

retriever = get_retriever("rrf", "scidocs")
available = list_available_retrievers("scidocs")
```

### 5. Custom Retriever Creation

**OLD:**
```python
from src.retrieval import BM25Retriever, SemanticRetriever, RRFRetriever

# Had to create custom class inheriting from BaseRetriever
class CustomRetriever(BaseRetriever):
    def __init__(self, dataset_name):
        super().__init__(dataset_name)
        self.bm25 = BM25Retriever(dataset_name)
        self.semantic = SemanticRetriever(dataset_name)
        # ... complex fusion logic
```

**NEW:**
```python
from src.retrieval import RetrieverFactory

# Simple factory method
retriever = RetrieverFactory.create_custom_retriever(
    dataset_name="scidocs",
    component_types=["bm25", "semantic"],
    fusion_config={"type": "weighted", "weights": {"bm25": 0.7, "semantic": 0.3}},
    reranking_config={"type": "cross_encoder", "model": "minilm"}
)
```

## Available Configurations

The new architecture provides these predefined configurations:

- `bm25`: BM25 only
- `semantic`: Semantic similarity only  
- `rrf`: RRF fusion of BM25 + semantic
- `rrf_ce`: RRF + cross-encoder reranking
- `weighted_balanced`: 50/50 weighted fusion
- `weighted_lexical`: 70/30 lexical-biased fusion
- `weighted_semantic`: 30/70 semantic-biased fusion
- `max_fusion`: Simple max score fusion
- `combsum`: CombSum fusion
- `hbm25`: Hierarchical BM25
- `configurable_rrf_ce`: Configurable RRF + CE

## Advanced Usage

### Custom Components and Strategies

```python
from src.retrieval import (
    UnifiedRetriever,
    BM25Component, 
    SemanticComponent,
    RRFFusionStrategy,
    CrossEncoderRerankingStrategy
)

# Create components
components = [
    BM25Component("scidocs"),
    SemanticComponent("scidocs", index_type="LanceDB")
]

# Create strategies
fusion_strategy = RRFFusionStrategy(alpha=60)
reranking_strategy = CrossEncoderRerankingStrategy(model="minilm")

# Create unified retriever
retriever = UnifiedRetriever(
    dataset_name="scidocs",
    components=components,
    fusion_strategy=fusion_strategy,
    reranking_strategy=reranking_strategy
)
```

### Runtime Strategy Updates

```python
from src.retrieval import WeightedFusionStrategy

# Update fusion strategy at runtime
new_fusion = WeightedFusionStrategy(weights={"bm25": 0.8, "semantic": 0.2})
retriever.update_fusion_strategy(new_fusion)
```

## Testing and Debugging

The new architecture provides better debugging capabilities:

```python
# Get detailed search results
detailed_results = retriever.search_with_component_details("query", top_k=10)

print("Component results:", detailed_results["component_results"])
print("Fusion info:", detailed_results["fusion_info"])
print("Reranking info:", detailed_results["reranking_info"])

# Get retriever information
info = retriever.get_retriever_info()
print("Components:", info["components"])
print("Fusion strategy:", info["fusion_strategy"])
print("Reranking strategy:", info["reranking_strategy"])
```

## Backward Compatibility

The old classes are still available but deprecated:

```python
# This still works but shows deprecation warnings
from src.retrieval import BM25Retriever, RRFRetriever

# Old registry still works via compatibility layer
from src.retrieval import retriever_registry
```

## Benefits of Migration

1. **Reduced Code Duplication**: RRF algorithm implemented once instead of 3+ times
2. **Easier Configuration**: Factory pattern vs complex inheritance
3. **Better Debugging**: Detailed component information and search results
4. **More Flexible**: Easy to mix and match components/strategies
5. **Smaller Context**: ~800 lines vs ~2100 lines for LLM processing
6. **Easier Testing**: Components can be tested independently

## Recommended Migration Steps

1. **Start with Factory**: Replace direct class instantiation with `RetrieverFactory.create_retriever()`
2. **Update Registry Usage**: Use `get_retriever()` instead of `retriever_registry.get_retriever()`
3. **Test Configurations**: Verify your retrievers work with predefined configurations
4. **Customize if Needed**: Use custom components/strategies for advanced use cases
5. **Remove Old Imports**: Clean up imports to use new architecture only

The new architecture maintains the same search interface (`search()` method) so your existing evaluation and application code should work without changes.