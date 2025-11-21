#!/usr/bin/env python3
"""Test script for multi-encoder embedding similarity evaluation with mock models."""

import json
import numpy as np
from unittest.mock import patch, MagicMock
from compact_memory.validation import MultiModelEmbeddingSimilarityMetric

# Sample texts
original_text = """
Artificial intelligence (AI) is intelligence demonstrated by machines, 
in contrast to the natural intelligence displayed by humans and animals. 
Leading AI textbooks define the field as the study of "intelligent agents": 
any device that perceives its environment and takes actions that maximize 
its chance of successfully achieving its goals.
"""

compressed_text = """
AI is machine intelligence, unlike natural intelligence in humans/animals. 
It studies intelligent agents that perceive environments and act to achieve goals.
"""

print("Testing Multi-Model Embedding Similarity Metric (with mock models)")
print("="*70)

# Mock the embedding pipeline to simulate different models
def mock_embed_text(texts, model_name=None, **kwargs):
    """Mock embedding function that returns different embeddings per model."""
    # Generate consistent but different embeddings for each model
    np.random.seed(hash(model_name) % 100)
    
    embeddings = []
    for text in texts:
        # Create embedding based on text length and model
        text_hash = hash(text) % 1000
        base_embedding = np.random.randn(384)  # 384-dim embeddings
        
        # Make embeddings somewhat related to preserve some similarity
        if "original" in text.lower() or len(text) > 200:
            base_embedding[0:10] = 1.0  # Mark as "original"
        else:
            base_embedding[0:10] = 0.8  # Mark as "compressed"
            
        # Normalize
        base_embedding = base_embedding / np.linalg.norm(base_embedding)
        embeddings.append(base_embedding)
    
    return np.array(embeddings)

# Mock tokenizer
class MockTokenizer:
    def __init__(self, model_name):
        self.model_name = model_name
        self.model_max_length = 512 if "MiniLM" in model_name else 768
        
def mock_get_tokenizer(self, model_name):
    """Mock tokenizer getter."""
    return MockTokenizer(model_name)

def mock_token_count(tokenizer, text):
    """Mock token counter - estimate based on word count."""
    # Rough estimate: 1.3 tokens per word
    word_count = len(text.split())
    return int(word_count * 1.3)

# Apply mocks
with patch('compact_memory.validation.embedding_metrics.ep.embed_text', mock_embed_text), \
     patch.object(MultiModelEmbeddingSimilarityMetric, '_get_tokenizer', mock_get_tokenizer), \
     patch('compact_memory.validation.embedding_metrics.token_utils.token_count', mock_token_count):
    
    # Test with multiple models
    model_names = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
        "sentence-transformers/all-distilroberta-v1",
    ]
    
    metric = MultiModelEmbeddingSimilarityMetric(
        model_names=model_names,
        skip_on_error=True
    )
    
    print(f"\nOriginal text length: {len(original_text)} chars")
    print(f"Compressed text length: {len(compressed_text)} chars")
    print(f"Compression ratio: {len(compressed_text)/len(original_text):.2%}")
    
    print(f"\nEvaluating with {len(model_names)} embedding models...")
    results = metric.evaluate(
        original_text=original_text,
        compressed_text=compressed_text
    )
    
    print("\nRaw Results:")
    print(json.dumps(results, indent=2))
    
    # Display formatted results
    print("\n" + "="*70)
    print("Multi-Encoder Embedding Similarity Results")
    print("="*70)
    
    embedding_data = results.get("embedding_similarity", {})
    
    if embedding_data:
        # Sort by similarity score
        sorted_models = sorted(
            embedding_data.items(),
            key=lambda x: x[1].get("similarity", 0),
            reverse=True
        )
        
        print(f"{'Model Name':<45} {'Similarity':>12} {'Tokens':>10}")
        print("-"*70)
        
        for model_name, data in sorted_models:
            similarity = data.get("similarity", 0)
            tokens = data.get("token_count", 0)
            
            # Truncate long model names
            display_name = model_name
            if len(display_name) > 43:
                display_name = display_name[:40] + "..."
            
            print(f"{display_name:<45} {similarity:>12.4f} {tokens:>10}")
        
        print("="*70)
        
        # Calculate statistics
        similarities = [d.get("similarity", 0) for _, d in sorted_models]
        if similarities:
            avg_sim = sum(similarities) / len(similarities)
            min_sim = min(similarities)
            max_sim = max(similarities)
            
            print("\nStatistics:")
            print(f"  Models evaluated:   {len(similarities)}")
            print(f"  Average Similarity: {avg_sim:.4f}")
            print(f"  Min Similarity:     {min_sim:.4f}")
            print(f"  Max Similarity:     {max_sim:.4f}")
            print(f"  Range:              {max_sim - min_sim:.4f}")
            
            # Interpretation
            print("\nInterpretation:")
            if avg_sim > 0.8:
                print("  ✓ High similarity - compression preserves semantic meaning well")
            elif avg_sim > 0.6:
                print("  ⚠ Moderate similarity - some semantic information may be lost")
            else:
                print("  ✗ Low similarity - significant semantic information lost")
                
            print(f"\n  Token reduction: ~{100 - (sum(d['token_count'] for _, d in sorted_models) / len(sorted_models)) / (len(original_text.split()) * 1.3) * 100:.1f}%")
    else:
        print("\nNo embedding results available")

print("\n" + "="*70)
print("Test completed successfully!")
print("This demonstrates the multi-encoder evaluation functionality.")
print("In production, real embedding models would provide actual similarity scores.")