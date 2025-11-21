#!/bin/bash
# Test script for multi-encoder embedding similarity CLI integration

echo "Testing Multi-Encoder Embedding Similarity CLI Integration"
echo "==========================================================="

# Create test files
echo "Artificial intelligence is transforming the world through machine learning, deep neural networks, and advanced algorithms that can process vast amounts of data." > /tmp/original.txt
echo "AI transforms the world with ML, neural nets, and algorithms for big data." > /tmp/compressed.txt

echo -e "\n1. Testing basic multi-model evaluation:"
python3 -m compact_memory dev evaluate-compression /tmp/original.txt /tmp/compressed.txt \
  --metric multi_model_embedding_similarity \
  --json 2>/dev/null | python3 -m json.tool

echo -e "\n2. Testing list-metrics to verify registration:"
python3 -m compact_memory dev list-metrics 2>/dev/null | grep -i "multi_model"

echo -e "\n3. Testing with stdin input:"
echo "This is a test" | python3 -m compact_memory dev evaluate-compression - <(echo "Test") \
  --metric multi_model_embedding_similarity 2>/dev/null

echo -e "\n4. Testing engine evaluation with multiple models (if models available):"
echo "The quick brown fox jumps over the lazy dog" | \
  python3 -m compact_memory dev evaluate-engines \
  --text - \
  --engine first_last \
  --engine no_compression \
  --budget 10 2>/dev/null | python3 -m json.tool | head -20

echo -e "\n==========================================================="
echo "CLI Integration tests completed!"
echo "Note: Some tests may show warnings if embedding models are not installed."
echo "This is expected behavior - the metric handles missing models gracefully."