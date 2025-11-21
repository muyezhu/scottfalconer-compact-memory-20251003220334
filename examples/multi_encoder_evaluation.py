#!/usr/bin/env python3
"""
Example script demonstrating multi-encoder embedding similarity evaluation.

This script shows how to use multiple embedding models to evaluate
the semantic similarity between original and compressed texts.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from compact_memory.validation import MultiModelEmbeddingSimilarityMetric
from compact_memory.engines import get_compression_engine
from compact_memory.engines.registry import cm_available_engines

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: Optional[Path] = None) -> Dict:
    """Load configuration from YAML file or use defaults."""
    if config_path and config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    # Default configuration
    return {
        "embedding_models": [
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/all-mpnet-base-v2",
        ],
        "evaluation": {
            "skip_on_error": True,
            "device": "cpu",
            "batch_size": 32,
        }
    }


def evaluate_compression_with_multiple_models(
    original_text: str,
    compressed_text: str,
    model_names: Optional[List[str]] = None,
    skip_on_error: bool = True,
    device: str = "cpu",
    batch_size: int = 32,
) -> Dict:
    """
    Evaluate compression quality using multiple embedding models.
    
    Args:
        original_text: The original text before compression.
        compressed_text: The compressed/summarized text.
        model_names: List of embedding model names to use.
        skip_on_error: Whether to skip models that fail.
        device: Device to use for computation (cpu, cuda, mps).
        batch_size: Batch size for embedding computation.
        
    Returns:
        Dictionary containing similarity scores and token counts per model.
    """
    # Initialize the metric
    metric = MultiModelEmbeddingSimilarityMetric(
        model_names=model_names,
        skip_on_error=skip_on_error,
        device=device,
        batch_size=batch_size,
    )
    
    # Evaluate
    results = metric.evaluate(
        original_text=original_text,
        compressed_text=compressed_text
    )
    
    return results


def format_results(results: Dict, format_type: str = "table") -> str:
    """Format evaluation results for display."""
    embedding_data = results.get("embedding_similarity", {})
    
    if not embedding_data:
        return "No results available."
    
    if format_type == "json":
        return json.dumps(results, indent=2)
    
    elif format_type == "table":
        lines = []
        lines.append("\n" + "="*70)
        lines.append("Multi-Encoder Embedding Similarity Evaluation Results")
        lines.append("="*70)
        
        # Sort by similarity score
        sorted_models = sorted(
            embedding_data.items(),
            key=lambda x: x[1].get("similarity", 0),
            reverse=True
        )
        
        lines.append(f"{'Model Name':<40} {'Similarity':>12} {'Tokens':>10}")
        lines.append("-"*70)
        
        for model_name, data in sorted_models:
            similarity = data.get("similarity", 0)
            tokens = data.get("token_count", 0)
            
            # Truncate long model names
            display_name = model_name
            if len(display_name) > 38:
                display_name = display_name[:35] + "..."
            
            lines.append(f"{display_name:<40} {similarity:>12.4f} {tokens:>10}")
        
        lines.append("="*70)
        
        # Calculate statistics
        similarities = [d.get("similarity", 0) for _, d in sorted_models]
        if similarities:
            avg_sim = sum(similarities) / len(similarities)
            min_sim = min(similarities)
            max_sim = max(similarities)
            
            lines.append("\nStatistics:")
            lines.append(f"  Average Similarity: {avg_sim:.4f}")
            lines.append(f"  Min Similarity:     {min_sim:.4f}")
            lines.append(f"  Max Similarity:     {max_sim:.4f}")
            lines.append(f"  Range:              {max_sim - min_sim:.4f}")
        
        return "\n".join(lines)
    
    else:  # summary format
        lines = []
        similarities = [d.get("similarity", 0) for _, d in embedding_data.items()]
        
        if similarities:
            avg_sim = sum(similarities) / len(similarities)
            lines.append(f"Evaluated with {len(similarities)} models")
            lines.append(f"Average similarity: {avg_sim:.4f}")
            
            # Best and worst performing models
            sorted_models = sorted(
                embedding_data.items(),
                key=lambda x: x[1].get("similarity", 0),
                reverse=True
            )
            
            if sorted_models:
                best_model, best_data = sorted_models[0]
                worst_model, worst_data = sorted_models[-1]
                
                lines.append(f"Best:  {best_model} ({best_data['similarity']:.4f})")
                lines.append(f"Worst: {worst_model} ({worst_data['similarity']:.4f})")
        
        return "\n".join(lines)


def evaluate_engine_with_multiple_models(
    text: str,
    engine_id: str,
    token_budget: int = 100,
    model_names: Optional[List[str]] = None,
    **eval_kwargs
) -> Dict:
    """
    Compress text with an engine and evaluate using multiple models.
    
    Args:
        text: Text to compress.
        engine_id: ID of the compression engine.
        token_budget: Token budget for compression.
        model_names: List of embedding models to use.
        **eval_kwargs: Additional arguments for evaluation.
        
    Returns:
        Dictionary with compression and evaluation results.
    """
    # Get and initialize the engine
    if engine_id not in cm_available_engines():
        raise ValueError(f"Unknown engine: {engine_id}")
    
    EngineCls = get_compression_engine(engine_id)
    engine = EngineCls()
    
    # Compress the text
    logger.info(f"Compressing with engine: {engine_id}")
    result = engine.compress(text, llm_token_budget=token_budget)
    
    # Extract compressed text
    if hasattr(result, 'text'):
        compressed_text = result.text
    elif isinstance(result, tuple):
        compressed_text = result[0]
    elif isinstance(result, dict):
        compressed_text = result.get('content', str(result))
    else:
        compressed_text = str(result)
    
    # Calculate compression ratio
    original_len = len(text)
    compressed_len = len(compressed_text)
    compression_ratio = compressed_len / original_len if original_len > 0 else 0
    
    # Evaluate with multiple models
    logger.info("Evaluating with multiple embedding models...")
    eval_results = evaluate_compression_with_multiple_models(
        original_text=text,
        compressed_text=compressed_text,
        model_names=model_names,
        **eval_kwargs
    )
    
    return {
        "engine_id": engine_id,
        "original_length": original_len,
        "compressed_length": compressed_len,
        "compression_ratio": compression_ratio,
        "evaluation": eval_results,
        "compressed_text": compressed_text[:200] + "..." if len(compressed_text) > 200 else compressed_text
    }


def main():
    """Main function demonstrating multi-encoder evaluation."""
    
    # Sample text for demonstration
    sample_text = """
    Artificial intelligence (AI) is intelligence demonstrated by machines, 
    in contrast to the natural intelligence displayed by humans and animals. 
    Leading AI textbooks define the field as the study of "intelligent agents": 
    any device that perceives its environment and takes actions that maximize 
    its chance of successfully achieving its goals. Colloquially, the term 
    "artificial intelligence" is often used to describe machines that mimic 
    cognitive functions that humans associate with the human mind, such as 
    learning and problem solving.
    
    As machines become increasingly capable, tasks considered to require 
    intelligence are often removed from the definition of AI, a phenomenon 
    known as the AI effect. A quip in Tesler's Theorem says "AI is whatever 
    hasn't been done yet." For instance, optical character recognition is 
    frequently excluded from things considered to be AI, having become a 
    routine technology.
    """
    
    # Load configuration
    config_path = Path("examples/multi_encoder_config.yaml")
    config = load_config(config_path)
    
    # Define models to use
    model_names = config.get("embedding_models", [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
        "sentence-transformers/all-distilroberta-v1",
    ])
    
    eval_settings = config.get("evaluation", {})
    
    print("\n" + "="*70)
    print("Multi-Encoder Embedding Similarity Evaluation Demo")
    print("="*70)
    
    # Test with different compression engines
    engines_to_test = ["first_last", "stopword_pruner", "no_compression"]
    
    all_results = {}
    
    for engine_id in engines_to_test:
        print(f"\nEvaluating engine: {engine_id}")
        print("-" * 40)
        
        try:
            results = evaluate_engine_with_multiple_models(
                text=sample_text,
                engine_id=engine_id,
                token_budget=50,
                model_names=model_names,
                **eval_settings
            )
            
            all_results[engine_id] = results
            
            # Display results
            print(f"Compression ratio: {results['compression_ratio']:.2%}")
            formatted = format_results(results["evaluation"], format_type="table")
            print(formatted)
            
        except Exception as e:
            logger.error(f"Failed to evaluate {engine_id}: {e}")
            continue
    
    # Compare engines
    print("\n" + "="*70)
    print("Engine Comparison Summary")
    print("="*70)
    
    for engine_id, results in all_results.items():
        eval_data = results["evaluation"].get("embedding_similarity", {})
        if eval_data:
            similarities = [d.get("similarity", 0) for d in eval_data.values()]
            avg_sim = sum(similarities) / len(similarities) if similarities else 0
            print(f"{engine_id:20} - Avg Similarity: {avg_sim:.4f}, "
                  f"Compression: {results['compression_ratio']:.2%}")
    
    # Save detailed results to file
    output_path = Path("multi_encoder_evaluation_results.json")
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()