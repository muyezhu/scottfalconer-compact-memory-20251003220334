# Multi-Encoder Embedding Similarity Evaluation

## Overview

The Multi-Model Embedding Similarity Metric provides a robust, unbiased measure of semantic similarity between original and compressed texts by evaluating them using multiple embedding models. This approach ensures that compression quality isn't over-optimized for a single metric and provides a comprehensive view of semantic preservation across different models.

## Features

- **Multiple Model Support**: Evaluate with any number of embedding models simultaneously
- **Model-Specific Token Counting**: Each model uses its native tokenizer for accurate token counts
- **Automatic Model Compatibility Checking**: Skips models that exceed token limits or fail to load
- **Detailed Results**: Provides per-model similarity scores and token counts
- **Flexible Configuration**: Customize model selection and evaluation parameters

## User Stories Addressed

1. **Researchers**: Compare compression quality across multiple semantic lenses for unbiased evaluation
2. **Product Developers**: Display comprehensive similarity scores in UIs with model-specific metrics
3. **CLI Users**: See detailed breakdowns of which models were used and their respective scores

## Usage

### CLI Usage

#### Basic Evaluation
```bash
# Evaluate compression with default models
echo "Original text" | compact-memory dev evaluate-compression - compressed.txt \
  --metric multi_model_embedding_similarity

# Specify custom models
compact-memory dev evaluate-compression original.txt compressed.txt \
  --metric multi_model_embedding_similarity \
  --embedding-model "sentence-transformers/all-MiniLM-L6-v2" \
  --embedding-model "sentence-transformers/all-mpnet-base-v2" \
  --embedding-model "sentence-transformers/all-distilroberta-v1"

# JSON output for programmatic use
compact-memory dev evaluate-compression original.txt compressed.txt \
  --metric multi_model_embedding_similarity \
  --embedding-model '["model1", "model2", "model3"]' \
  --json
```

#### Engine Evaluation with Multiple Models
```bash
# Evaluate multiple engines with multiple embedding models
compact-memory dev evaluate-engines \
  --text "Your text to compress" \
  --engine first_last \
  --engine stopword_pruner \
  --embedding-model "sentence-transformers/all-MiniLM-L6-v2" \
  --embedding-model "sentence-transformers/all-mpnet-base-v2" \
  --budget 100 \
  --output results.json
```

### Python API Usage

#### Basic Usage
```python
from compact_memory.validation import MultiModelEmbeddingSimilarityMetric

# Initialize with default models
metric = MultiModelEmbeddingSimilarityMetric()

# Or specify custom models
metric = MultiModelEmbeddingSimilarityMetric(
    model_names=[
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
        "sentence-transformers/all-distilroberta-v1"
    ],
    skip_on_error=True  # Continue if some models fail
)

# Evaluate
results = metric.evaluate(
    original_text="Original text content...",
    compressed_text="Compressed version..."
)

# Access results
for model_name, scores in results["embedding_similarity"].items():
    print(f"{model_name}:")
    print(f"  Similarity: {scores['similarity']:.4f}")
    print(f"  Token Count: {scores['token_count']}")
```

#### Advanced Configuration
```python
from compact_memory.validation import MultiModelEmbeddingSimilarityMetric

# Configure with additional parameters
metric = MultiModelEmbeddingSimilarityMetric(
    model_names=[
        "sentence-transformers/all-MiniLM-L6-v2",
        "openai/text-embedding-ada-002",  # Requires API key
    ],
    skip_on_error=True,
    device="cuda",  # Use GPU if available
    batch_size=32
)

# Evaluate with engine
from compact_memory.engines import get_compression_engine

engine = get_compression_engine("first_last")()
compressed = engine.compress(original_text, llm_token_budget=100)

results = metric.evaluate(
    original_text=original_text,
    compressed_text=compressed.text
)
```

## Configuration File

Create a YAML configuration file for reusable settings:

```yaml
# multi_encoder_config.yaml
embedding_models:
  # Fast, general-purpose models
  - "sentence-transformers/all-MiniLM-L6-v2"
  - "sentence-transformers/all-MiniLM-L12-v2"
  
  # High-quality models
  - "sentence-transformers/all-mpnet-base-v2"
  - "sentence-transformers/all-distilroberta-v1"
  
  # Specialized models
  - "sentence-transformers/multi-qa-mpnet-base-dot-v1"  # Q&A optimized
  
  # OpenAI models (requires API key)
  # - "openai/text-embedding-ada-002"
  # - "openai/text-embedding-3-small"

evaluation:
  skip_on_error: true
  device: "cpu"  # or "cuda" for GPU
  batch_size: 32
  max_tokens: 8192
```

## Supported Models

### Sentence Transformers (HuggingFace)
- `sentence-transformers/all-MiniLM-L6-v2` - Fast, 384-dim
- `sentence-transformers/all-MiniLM-L12-v2` - Balanced, 384-dim
- `sentence-transformers/all-mpnet-base-v2` - High quality, 768-dim
- `sentence-transformers/all-distilroberta-v1` - Robust, 768-dim
- `sentence-transformers/multi-qa-mpnet-base-dot-v1` - Q&A optimized

### OpenAI Models
- `openai/text-embedding-ada-002` - 1536-dim, high quality
- `openai/text-embedding-3-small` - Newer, efficient
- `openai/text-embedding-3-large` - Newer, high quality

**Note**: OpenAI models require `OPENAI_API_KEY` environment variable.

## Output Format

### JSON Structure
```json
{
  "embedding_similarity": {
    "sentence-transformers/all-MiniLM-L6-v2": {
      "token_count": 45,
      "similarity": 0.8234
    },
    "sentence-transformers/all-mpnet-base-v2": {
      "token_count": 48,
      "similarity": 0.8567
    },
    "openai/text-embedding-ada-002": {
      "token_count": 42,
      "similarity": 0.8901
    }
  }
}
```

### CLI Table Output
```
======================================================================
Multi-Encoder Embedding Similarity Results
======================================================================
Model Name                                      Similarity     Tokens
----------------------------------------------------------------------
openai/text-embedding-ada-002                       0.8901         42
sentence-transformers/all-mpnet-base-v2             0.8567         48
sentence-transformers/all-MiniLM-L6-v2              0.8234         45
======================================================================

Statistics:
  Models evaluated:   3
  Average Similarity: 0.8567
  Min Similarity:     0.8234
  Max Similarity:     0.8901
  Range:              0.0667
```

## Model Selection Guidelines

### For General Use
- Start with 2-3 diverse models (e.g., MiniLM + MPNet)
- Mix model sizes (small/medium/large)
- Include at least one robust model (distilroberta)

### For Research
- Use 4-6 models for comprehensive evaluation
- Include models from different families
- Consider domain-specific models if available

### For Production
- Balance accuracy vs. speed
- Consider API costs for cloud models
- Cache results when possible

## Handling Model Limitations

### Token Limits
Models have different maximum token limits:
- Most sentence-transformers: 512 tokens
- OpenAI models: 8192 tokens
- Custom models: Varies

The metric automatically:
1. Checks token counts before processing
2. Skips models that exceed limits
3. Logs warnings for skipped models
4. Continues with compatible models

### Error Handling
When `skip_on_error=True` (default):
- Failed model loads are logged but don't stop evaluation
- Network errors for API models are handled gracefully
- Results only include successful evaluations

When `skip_on_error=False`:
- First error stops evaluation
- Useful for debugging or strict requirements

## Performance Considerations

### Execution Time
- Each model adds ~100-500ms (CPU) or ~10-50ms (GPU)
- API models add network latency
- Run models in parallel when possible (future enhancement)

### Resource Usage
- Memory: ~200-500MB per model
- GPU: Optional but recommended for multiple models
- Network: Required only for API-based models

### Optimization Tips
1. Use fewer models for real-time applications
2. Cache embeddings for repeated texts
3. Batch multiple evaluations together
4. Use GPU for 3+ models

## Integration Examples

### With Compression Pipeline
```python
from compact_memory import CompactMemory
from compact_memory.validation import MultiModelEmbeddingSimilarityMetric

# Initialize
cm = CompactMemory()
metric = MultiModelEmbeddingSimilarityMetric(
    model_names=["model1", "model2", "model3"]
)

# Compress and evaluate
original = "Long text..."
compressed = cm.compress(original, token_budget=100)

results = metric.evaluate(
    original_text=original,
    compressed_text=compressed
)

# Use results for decision making
avg_similarity = sum(
    s["similarity"] for s in results["embedding_similarity"].values()
) / len(results["embedding_similarity"])

if avg_similarity < 0.7:
    print("Warning: Low semantic preservation")
```

### In Testing/CI
```python
import pytest
from compact_memory.validation import MultiModelEmbeddingSimilarityMetric

def test_compression_quality():
    metric = MultiModelEmbeddingSimilarityMetric()
    
    # Your compression logic
    original = load_test_data()
    compressed = compress_text(original)
    
    results = metric.evaluate(
        original_text=original,
        compressed_text=compressed
    )
    
    # Assert minimum similarity across all models
    for model, scores in results["embedding_similarity"].items():
        assert scores["similarity"] > 0.75, f"Low similarity for {model}"
```

## Troubleshooting

### Common Issues

1. **"Model X not found"**
   - Run: `compact-memory dev download-embedding-model --model-name X`
   - Or install: `pip install sentence-transformers`

2. **"Input exceeds max length"**
   - Text too long for model
   - Use models with higher limits (e.g., OpenAI)
   - Or truncate text before evaluation

3. **"CUDA not available"**
   - Install PyTorch with CUDA support
   - Or use `device="cpu"` (slower but works)

4. **Empty results**
   - Check if models are installed
   - Verify skip_on_error setting
   - Check logs for skipped models

## Future Enhancements

- Parallel model execution for faster evaluation
- Weighted averaging based on model quality
- Custom similarity thresholds per model
- Model recommendation based on text type
- Caching layer for repeated evaluations
- Support for custom embedding models
- Visualization tools for multi-model results

## Contributing

To add support for new embedding models:

1. Ensure the model is compatible with `embed_text` interface
2. Add model to known limits in `_get_model_max_length`
3. Test with various text lengths
4. Update documentation with model details

## References

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [Compact Memory Documentation](https://github.com/YourOrg/compact-memory)