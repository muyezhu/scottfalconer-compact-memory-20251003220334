#!/usr/bin/env python3
"""Test script for multi-encoder embedding similarity evaluation."""

import json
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

# Create metric with default models (will use mock models if real ones not available)
print("Testing Multi-Model Embedding Similarity Metric")
print("="*50)

# Test with default models
metric = MultiModelEmbeddingSimilarityMetric(
    skip_on_error=True  # Skip models that fail to load
)

print(f"\nOriginal text length: {len(original_text)} chars")
print(f"Compressed text length: {len(compressed_text)} chars")
print(f"Compression ratio: {len(compressed_text)/len(original_text):.2%}")

print("\nEvaluating with multiple embedding models...")
results = metric.evaluate(
    original_text=original_text,
    compressed_text=compressed_text
)

print("\nResults:")
print(json.dumps(results, indent=2))

# Extract and display summary
embedding_data = results.get("embedding_similarity", {})
if embedding_data:
    print("\nSummary:")
    for model_name, data in embedding_data.items():
        similarity = data.get("similarity", 0)
        tokens = data.get("token_count", 0)
        print(f"  {model_name}:")
        print(f"    - Similarity: {similarity:.4f}")
        print(f"    - Token count: {tokens}")
else:
    print("\nNo embedding results available (models may need to be installed)")