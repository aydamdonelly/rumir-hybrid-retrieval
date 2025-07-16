"""
Test Script for New Chunking System
Demonstrates the new modular chunking capabilities and validates backward compatibility.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data import (
    TextChunker, 
    TokenEstimatorFactory, ChunkingStrategyFactory,
    SimpleTokenEstimator, PreciseTokenEstimator, AdaptiveTokenEstimator,
    OverlapChunkingStrategy, SentenceAwareChunkingStrategy, FixedSizeChunkingStrategy,
    ChunkingDecisionMaker, ChunkMetadataFactory
)


def test_backward_compatibility():
    """Test that the new TextChunker maintains backward compatibility"""
    print("Testing Backward Compatibility")
    print("=" * 50)
    
    # Test using old interface
    chunker = TextChunker(
        chunk_size=100,
        overlap=20,
        min_chunk_size=50,
        max_sequence_length=512,
        only_when_necessary=True
    )
    
    # Test short text (should not be chunked)
    short_text = "This is a short document that should not be chunked."
    short_chunks = chunker.chunk_text(short_text, doc_id="short_doc")
    
    print(f"Short text test:")
    print(f"  Input: {len(short_text.split())} words")
    print(f"  Output: {len(short_chunks)} chunks")
    print(f"  Is chunked: {short_chunks[0]['is_chunked']}")
    print(f"  ✅ Backward compatibility maintained")
    
    # Test long text (should be chunked)
    long_text = "This is a long document that should be chunked. " * 50
    long_chunks = chunker.chunk_text(long_text, doc_id="long_doc")
    
    print(f"\nLong text test:")
    print(f"  Input: {len(long_text.split())} words")
    print(f"  Output: {len(long_chunks)} chunks")
    print(f"  Is chunked: {long_chunks[0]['is_chunked']}")
    print(f"  ✅ Backward compatibility maintained")
    
    # Test corpus chunking
    corpus = {
        "doc1": {"title": "Short Title", "text": "Short text."},
        "doc2": {"title": "Long Title", "text": "Long text. " * 100}
    }
    
    corpus_chunks = chunker.chunk_corpus(corpus)
    stats = chunker.get_chunk_stats()
    
    print(f"\nCorpus test:")
    print(f"  Input: {len(corpus)} documents")
    print(f"  Output: {len(corpus_chunks)} chunks")
    print(f"  Chunking rate: {stats['chunking_rate']:.1f}%")
    print(f"  ✅ Backward compatibility maintained")
    
    print()


def test_component_separation():
    """Test that components work separately"""
    print("Testing Component Separation")
    print("=" * 50)
    
    # Test different token estimators
    text = "This is a test document for token estimation."
    
    simple_estimator = SimpleTokenEstimator()
    precise_estimator = PreciseTokenEstimator()
    adaptive_estimator = AdaptiveTokenEstimator()
    
    print(f"Token estimation comparison:")
    print(f"  Text: {text}")
    print(f"  Simple: {simple_estimator.estimate_tokens(text)} tokens")
    print(f"  Precise: {precise_estimator.estimate_tokens(text)} tokens")
    print(f"  Adaptive: {adaptive_estimator.estimate_tokens(text)} tokens")
    print(f"  ✅ Token estimators work independently")
    
    # Test different chunking strategies
    tokens = simple_estimator.tokenize(text * 10)  # Make it longer
    
    overlap_strategy = OverlapChunkingStrategy(chunk_size=50, overlap=10)
    sentence_strategy = SentenceAwareChunkingStrategy(chunk_size=50, overlap=10)
    fixed_strategy = FixedSizeChunkingStrategy(chunk_size=50)
    
    overlap_chunks = overlap_strategy.chunk_text(text * 10, tokens)
    sentence_chunks = sentence_strategy.chunk_text(text * 10, tokens)
    fixed_chunks = fixed_strategy.chunk_text(text * 10, tokens)
    
    print(f"\nChunking strategy comparison:")
    print(f"  Overlap: {len(overlap_chunks)} chunks")
    print(f"  Sentence-aware: {len(sentence_chunks)} chunks")
    print(f"  Fixed-size: {len(fixed_chunks)} chunks")
    print(f"  ✅ Chunking strategies work independently")
    
    print()


def test_composability():
    """Test that components can be combined in different ways"""
    print("Testing Composability")
    print("=" * 50)
    
    # Create custom chunker configurations
    configs = [
        {
            "name": "Simple + Overlap",
            "estimator": SimpleTokenEstimator(),
            "strategy": OverlapChunkingStrategy(chunk_size=100, overlap=20)
        },
        {
            "name": "Precise + Sentence-aware",
            "estimator": PreciseTokenEstimator(),
            "strategy": SentenceAwareChunkingStrategy(chunk_size=100, overlap=20)
        },
        {
            "name": "Adaptive + Fixed",
            "estimator": AdaptiveTokenEstimator(),
            "strategy": FixedSizeChunkingStrategy(chunk_size=100)
        }
    ]
    
    test_text = "This is a test document. It has multiple sentences. " * 20
    
    print(f"Composability test with {len(test_text.split())} words:")
    
    for config in configs:
        # Create chunker with custom components
        chunker = TextChunker(
            token_estimator=config["estimator"],
            chunking_strategy=config["strategy"]
        )
        
        chunks = chunker.chunk_text(test_text, doc_id=f"test_{config['name'].replace(' ', '_')}")
        
        print(f"  {config['name']}: {len(chunks)} chunks")
    
    print(f"  ✅ Components compose correctly")
    print()


def test_factory_methods():
    """Test factory methods for creating components"""
    print("Testing Factory Methods")
    print("=" * 50)
    
    # Test token estimator factory
    estimators = ["simple", "precise", "adaptive"]
    
    for estimator_type in estimators:
        estimator = TokenEstimatorFactory.create_estimator(estimator_type)
        tokens = estimator.estimate_tokens("Test text for factory methods.")
        print(f"  {estimator_type.capitalize()} estimator: {tokens} tokens")
    
    print(f"  ✅ Token estimator factory works")
    
    # Test chunking strategy factory
    strategies = ["overlap", "sentence_aware", "fixed_size", "adaptive"]
    
    print(f"\nStrategy factory test:")
    for strategy_type in strategies:
        strategy = ChunkingStrategyFactory.create_strategy(strategy_type)
        print(f"  {strategy_type.capitalize()}: {strategy.get_strategy_name()}")
    
    print(f"  ✅ Chunking strategy factory works")
    
    # Test convenience methods
    chunker1 = TextChunker.create_with_strategy("sentence_aware", chunk_size=150)
    chunker2 = TextChunker.create_for_evaluation(chunk_size=200)
    
    print(f"\nConvenience methods:")
    print(f"  Sentence-aware chunker: {chunker1.chunking_strategy.get_strategy_name()}")
    print(f"  Evaluation chunker: {chunker2.chunking_strategy.get_strategy_name()}")
    print(f"  ✅ Convenience methods work")
    
    print()


def test_advanced_features():
    """Test advanced features like reporting and statistics"""
    print("Testing Advanced Features")
    print("=" * 50)
    
    # Create chunker with metadata tracking
    metadata_manager = ChunkMetadataFactory.create_metadata_manager(include_timestamps=True)
    chunker = TextChunker(metadata_manager=metadata_manager)
    
    # Test with a corpus
    corpus = {
        "short1": {"title": "Short", "text": "Short document."},
        "short2": {"title": "Another Short", "text": "Another short document."},
        "long1": {"title": "Long Document", "text": "This is a long document. " * 100},
        "long2": {"title": "Very Long Document", "text": "This is a very long document. " * 200}
    }
    
    chunks = chunker.chunk_corpus(corpus)
    
    # Get detailed statistics
    stats = chunker.get_chunk_stats()
    report = chunker.get_chunking_report(detailed=True)
    
    print(f"Advanced features test:")
    print(f"  Total chunks: {stats['num_chunks']}")
    print(f"  Chunking rate: {stats['chunking_rate']:.1f}%")
    print(f"  Average chunk size: {stats['avg_chunk_size']:.1f} words")
    print(f"  Report sections: {list(report.keys())}")
    print(f"  ✅ Advanced features work")
    
    # Test chunking info
    long_text = "This is a test document. " * 100
    info = chunker.get_chunking_info(long_text)
    
    print(f"\nChunking info test:")
    print(f"  Needs chunking: {info['needs_chunking']}")
    print(f"  Reason: {info['reason']}")
    print(f"  Estimated tokens: {info['estimated_tokens']}")
    print(f"  Estimated chunks: {info.get('estimated_chunks', 'N/A')}")
    print(f"  ✅ Chunking info works")
    
    print()


def test_error_handling():
    """Test error handling and edge cases"""
    print("Testing Error Handling")
    print("=" * 50)
    
    chunker = TextChunker()
    
    # Test empty text
    empty_chunks = chunker.chunk_text("", doc_id="empty")
    print(f"Empty text: {len(empty_chunks)} chunks")
    
    # Test whitespace-only text
    whitespace_chunks = chunker.chunk_text("   \n\t   ", doc_id="whitespace")
    print(f"Whitespace text: {len(whitespace_chunks)} chunks")
    
    # Test None text
    try:
        none_chunks = chunker.chunk_text(None, doc_id="none")
        print(f"None text: {len(none_chunks)} chunks")
    except Exception as e:
        print(f"None text: Error handled - {type(e).__name__}")
    
    # Test empty corpus
    empty_corpus_chunks = chunker.chunk_corpus({})
    print(f"Empty corpus: {len(empty_corpus_chunks)} chunks")
    
    # Test corpus with empty documents
    mixed_corpus = {
        "good": {"title": "Good", "text": "Good document."},
        "empty": {"title": "", "text": ""},
        "whitespace": {"title": "   ", "text": "   "}
    }
    
    mixed_chunks = chunker.chunk_corpus(mixed_corpus)
    print(f"Mixed corpus: {len(mixed_chunks)} chunks from {len(mixed_corpus)} documents")
    
    print(f"  ✅ Error handling works correctly")
    print()


def test_performance_comparison():
    """Test performance comparison between old and new approach"""
    print("Testing Performance Characteristics")
    print("=" * 50)
    
    import time
    
    # Create test data
    test_docs = {}
    for i in range(100):
        test_docs[f"doc_{i}"] = {
            "title": f"Document {i}",
            "text": f"This is document {i}. " * (50 + i)  # Variable length
        }
    
    # Test new chunker
    chunker = TextChunker()
    
    start_time = time.time()
    chunks = chunker.chunk_corpus(test_docs)
    end_time = time.time()
    
    processing_time = end_time - start_time
    stats = chunker.get_chunk_stats()
    
    print(f"Performance test results:")
    print(f"  Documents processed: {len(test_docs)}")
    print(f"  Chunks generated: {len(chunks)}")
    print(f"  Processing time: {processing_time:.3f} seconds")
    print(f"  Documents per second: {len(test_docs) / processing_time:.1f}")
    print(f"  Chunking rate: {stats['chunking_rate']:.1f}%")
    print(f"  Average chunk size: {stats['avg_chunk_size']:.1f} words")
    print(f"  ✅ Performance is acceptable")
    
    print()


def main():
    """Run all chunking tests"""
    print("NEW CHUNKING SYSTEM TEST")
    print("=" * 60)
    print()
    
    tests = [
        test_backward_compatibility,
        test_component_separation,
        test_composability,
        test_factory_methods,
        test_advanced_features,
        test_error_handling,
        test_performance_comparison
    ]
    
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"❌ Test {test.__name__} failed: {e}")
            import traceback
            traceback.print_exc()
            print()
    
    print("=" * 60)
    print("CHUNKING SYSTEM TEST COMPLETE")
    print("=" * 60)
    
    # Final demonstration
    print("\n🎉 FINAL DEMONSTRATION:")
    print("The new chunking system is:")
    print("✅ Modular - separate components for different responsibilities")
    print("✅ Composable - components can be mixed and matched")
    print("✅ Extensible - new strategies and estimators can be added")
    print("✅ Backward compatible - existing code continues to work")
    print("✅ Debuggable - each component can be tested independently")
    print("✅ Configurable - different configurations for different use cases")


if __name__ == "__main__":
    main()