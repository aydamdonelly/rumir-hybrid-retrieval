# Score Normalization Guide for RUMIR

## The Problem with Min-Max Normalization

As you correctly identified, standard min-max normalization can unfairly penalize retrievers that consistently perform well. For example:

- **BM25 scores**: 0.8 to 0.9 (all good results)
- **Semantic scores**: 0.1 to 0.8 (wide range)

After min-max normalization:
- BM25: 0.8 → 0.0, 0.9 → 1.0 (worst result becomes 0!)
- Semantic: 0.1 → 0.0, 0.8 → 1.0 (preserves full range)

This penalizes BM25 despite having better overall scores!

## Available Normalization Methods

### 1. **Robust Min-Max** (Recommended Default)
```python
WeightedFusionRetriever(
    dataset_name="trec-covid",
    normalization_method="robust",
    lower_percentile=10,
    upper_percentile=90
)
```

**How it works**: Uses percentiles instead of absolute min/max
- Maps 10th percentile → 0.0
- Maps 90th percentile → 1.0
- Values outside are clipped

**Benefits**:
- Less sensitive to outliers
- Fairer to consistently good scorers
- Configurable robustness

**When to use**: Default choice for most cases

### 2. **Z-Score Normalization**
```python
WeightedFusionRetriever(
    dataset_name="trec-covid",
    normalization_method="z_score",
    clip_range=(-2.5, 2.5)
)
```

**How it works**: Standardizes to mean=0, std=1, then maps to [0,1]
- Centers scores around mean
- Preserves relative distances
- Clips extreme values

**Benefits**:
- Handles different distributions well
- Preserves score relationships
- Less affected by scale differences

**When to use**: When retrievers have very different score distributions

### 3. **Rank-Based Normalization**
```python
WeightedFusionRetriever(
    dataset_name="trec-covid", 
    normalization_method="rank"
)
```

**How it works**: Only considers ranking position
- Rank 1 → 1.0
- Rank n → 0.0
- Linear interpolation between

**Benefits**:
- Completely fair - only order matters
- Immune to score scale differences
- Simple and robust

**When to use**: When score magnitudes are unreliable or incomparable

### 4. **Softmax Normalization**
```python
WeightedFusionRetriever(
    dataset_name="trec-covid",
    normalization_method="softmax",
    temperature=2.0
)
```

**How it works**: Converts to probability distribution
- Higher scores get exponentially more weight
- Temperature controls sharpness

**Benefits**:
- Natural probability interpretation
- Emphasizes top results
- Smooth differentiable function

**When to use**: When you want to strongly favor top-scoring results

### 5. **Reciprocal Rank**
```python
WeightedFusionRetriever(
    dataset_name="trec-covid",
    normalization_method="reciprocal",
    k=60
)
```

**How it works**: Uses RRF-style formula
- Score = 1/(k + rank)
- Then normalized to [0,1]

**Benefits**:
- Proven effective in RRF
- Natural decay with rank
- Handles different scales well

**When to use**: When you want RRF-like behavior in weighted fusion

### 6. **Quantile Normalization**
```python
WeightedFusionRetriever(
    dataset_name="trec-covid",
    normalization_method="quantile",
    n_quantiles=100
)
```

**How it works**: Maps to uniform distribution
- Preserves rank order exactly
- Equal spacing between normalized scores

**Benefits**:
- Very robust to outliers
- Uniform output distribution
- Preserves relative ordering

**When to use**: When you want uniform score distribution

### 7. **Sigmoid Normalization**
```python
WeightedFusionRetriever(
    dataset_name="trec-covid",
    normalization_method="sigmoid",
    midpoint=None,  # Auto-determined
    steepness=1.0
)
```

**How it works**: S-shaped transformation
- Smooth mapping to [0,1]
- Configurable midpoint and steepness

**Benefits**:
- Smooth, continuous transformation
- Natural for probability interpretation
- Configurable shape

**When to use**: When you want smooth score transformation

## Choosing the Right Method

1. **Start with Robust Min-Max** - Good default that addresses the min-max problem
2. **Use Z-Score** if retrievers have very different score distributions
3. **Use Rank-Based** if score magnitudes are unreliable
4. **Use Softmax** to emphasize top results
5. **Use Reciprocal** for RRF-like behavior

## Testing Different Methods

```bash
# Test all normalization methods on your query
python scripts/test_normalization.py --dataset trec-covid --query "covid vaccine effectiveness"

# This will:
# 1. Show score distributions from each retriever
# 2. Test each normalization method
# 3. Compare results and show which documents come from which retriever
# 4. Generate visualization showing normalization effects
```

## Pre-configured Retrievers

The system includes several pre-configured weighted fusion variants:

- `weighted_fusion_balanced` - 0.5/0.5 weights with robust normalization
- `weighted_fusion_bm25_heavy` - 0.7/0.3 weights with robust normalization  
- `weighted_fusion_semantic_heavy` - 0.3/0.7 weights with robust normalization
- `weighted_fusion_zscore` - 0.5/0.5 weights with z-score normalization
- `weighted_fusion_rank` - 0.5/0.5 weights with rank-based normalization

## Example: Custom Configuration

```python
from src.retrieval import WeightedFusionRetriever

# Custom weighted fusion with specific normalization
retriever = WeightedFusionRetriever(
    dataset_name="trec-covid",
    bm25_weight=0.6,
    semantic_weight=0.4,
    normalization_method="robust",
    lower_percentile=5,    # More aggressive clipping
    upper_percentile=95
)

results = retriever.search("covid vaccine", top_k=10)
```

## Implementation Details

All normalization methods:
1. Operate on score lists independently
2. Return values in [0, 1] range
3. Preserve result ordering (monotonic)
4. Handle edge cases (empty lists, single values, all same scores)

The normalization is applied separately to BM25 and semantic results before fusion, ensuring fair comparison regardless of their original score scales. 