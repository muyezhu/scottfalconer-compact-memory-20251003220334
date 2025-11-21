from __future__ import annotations

"""Embedding-based validation metrics."""

from typing import Any, Dict, Optional, Sequence, List, Tuple

import numpy as np
import logging
import warnings

from .. import token_utils

from .. import embedding_pipeline as ep
from .metrics_abc import ValidationMetric
from .registry import register_validation_metric

logger = logging.getLogger(__name__)


class EmbeddingSimilarityMetric(ValidationMetric):
    """DEPRECATED: Cosine similarity between embeddings of two texts."""

    metric_id = "embedding_similarity"
    
    
    def __init__(self, **kwargs: Any) -> None:


        super().__init__(**kwargs)


        warnings.warn(


            "EmbeddingSimilarityMetric is deprecated, use MultiModelEmbeddingSimilarityMetric",


            DeprecationWarning,


            stacklevel=2,


        )

    def evaluate(
        self,
        *,
        original_text: Optional[str] = None,
        compressed_text: Optional[str] = None,
        llm_response: Optional[str] = None,
        reference_answer: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, float]:
        if original_text is not None and compressed_text is not None:
            text_a, text_b = original_text, compressed_text
        elif llm_response is not None and reference_answer is not None:
            text_a, text_b = reference_answer, llm_response
        else:
            raise ValueError(
                "EmbeddingSimilarityMetric requires original/compressed texts or response/reference texts."
            )

        if not text_a or not text_b:
            return {"semantic_similarity": 0.0}

        embed_kwargs = {}
        for key in ["model_name", "device", "batch_size"]:
            if key in self.config_params:
                embed_kwargs[key] = self.config_params[key]

        vecs = ep.embed_text([text_a, text_b], **embed_kwargs)
        score = float(np.dot(vecs[0], vecs[1]))
        return {"semantic_similarity": score}


class MultiEmbeddingSimilarityMetric(ValidationMetric):
    """DEPRECATED: Cosine similarity using multiple embedding models."""

    metric_id = "embedding_similarity_multi"

    def __init__(
        self,
        model_names: Sequence[str] | None = None,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.model_names = list(model_names) if model_names else [ep._MODEL_NAME]
        self.max_tokens = int(max_tokens)

    def _token_count(self, a: str, b: str) -> int:
        return len((a + " " + b).split())

    def _max_allowed_tokens(self) -> int:
        limit = self.max_tokens
        for name in self.model_names:
            try:
                model = ep._load_model(name, self.config_params.get("device", "cpu"))
                ml = getattr(model, "model_max_length", None)
                if isinstance(ml, int):
                    limit = min(limit, ml)
            except Exception:
                continue
        return limit

    def evaluate(
        self,
        *,
        original_text: Optional[str] = None,
        compressed_text: Optional[str] = None,
        llm_response: Optional[str] = None,
        reference_answer: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, float]:
        if original_text is not None and compressed_text is not None:
            text_a, text_b = original_text, compressed_text
        elif llm_response is not None and reference_answer is not None:
            text_a, text_b = reference_answer, llm_response
        else:
            raise ValueError(
                "MultiEmbeddingSimilarityMetric requires original/compressed texts or response/reference texts."
            )

        tokens = self._token_count(text_a, text_b)
        if tokens > self._max_allowed_tokens():
            return {"token_count": float(tokens)}

        results: Dict[str, float] = {"token_count": float(tokens)}
        scores = []
        embed_kwargs = {}
        for key in ["device", "batch_size"]:
            if key in self.config_params:
                embed_kwargs[key] = self.config_params[key]
        for name in self.model_names:
            vecs = ep.embed_text([text_a, text_b], model_name=name, **embed_kwargs)
            s = float(np.dot(vecs[0], vecs[1]))
            scores.append(s)
            results[name] = s
        results["semantic_similarity"] = float(np.mean(scores)) if scores else 0.0
        return results


class MultiModelEmbeddingSimilarityMetric(ValidationMetric):
    """Compare text similarity across multiple embedding models.
    
    This metric evaluates semantic similarity using multiple embedding models
    to provide a more robust and unbiased measure of compression quality.
    Each model provides its own similarity score and token count.
    """

    metric_id = "multi_model_embedding_similarity"

    def __init__(
        self, 
        model_names: Optional[List[str]] = None,
        skip_on_error: bool = True,
        **kwargs: Any
    ) -> None:
        """Initialize the multi-model embedding similarity metric.
        
        Args:
            model_names: List of model names to use for similarity measurement.
                        Defaults to a diverse set of models.
            skip_on_error: If True, skip models that fail instead of raising errors.
            **kwargs: Additional parameters passed to parent class.
        """
        super().__init__(**kwargs)
        self.model_names = model_names or [
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/all-mpnet-base-v2",
        ]
        self.skip_on_error = skip_on_error

    def _get_tokenizer(self, model_name: str):
        """Get the tokenizer for a specific model.
        
        Args:
            model_name: Name of the model.
            
        Returns:
            The tokenizer object for the model.
            
        Raises:
            Exception: If tokenizer cannot be loaded.
        """
        if model_name.startswith("openai/"):
            base_name = model_name.split("/", 1)[1]
            try:
                import tiktoken
                try:
                    tok = tiktoken.encoding_for_model(base_name)
                except Exception:
                    # Fallback to gpt2 encoding if specific model not found
                    tok = tiktoken.get_encoding("gpt2")
            except ImportError as exc:
                raise ImportError(
                    f"tiktoken is required for OpenAI models. "
                    f"Install with 'pip install tiktoken'."
                ) from exc
            # Set max_length attribute for consistency with HF tokenizers
            max_len = getattr(tok, "n_ctx", 8192)  # Default to 8192 for OpenAI models
            setattr(tok, "model_max_length", max_len)
            return tok
        
        # HuggingFace models
        try:
            from transformers import AutoTokenizer
        except ImportError:
            try:
                from ..local_llm import AutoTokenizer  # pragma: no cover - fallback
            except ImportError as exc:
                raise ImportError(
                    f"transformers is required for HuggingFace models. "
                    f"Install with 'pip install transformers'."
                ) from exc

        return AutoTokenizer.from_pretrained(model_name)
    
    def _get_model_max_length(self, model_name: str, tokenizer: Any) -> int:
        """Get the maximum token length for a model.
        
        Args:
            model_name: Name of the model.
            tokenizer: The tokenizer object.
            
        Returns:
            Maximum token length for the model.
        """
        # Check tokenizer's model_max_length attribute
        max_len = getattr(tokenizer, "model_max_length", None)
        if isinstance(max_len, int) and max_len > 0 and max_len < 1000000:
            return max_len
        
        # Known limits for specific models
        known_limits = {
            "sentence-transformers/all-MiniLM-L6-v2": 512,
            "sentence-transformers/all-mpnet-base-v2": 512,
            "sentence-transformers/all-distilroberta-v1": 512,
            "sentence-transformers/multi-qa-mpnet-base-dot-v1": 512,
            "sentence-transformers/all-MiniLM-L12-v2": 512,
            "openai/text-embedding-ada-002": 8192,
            "openai/text-embedding-3-small": 8192,
            "openai/text-embedding-3-large": 8192,
        }
        
        if model_name in known_limits:
            return known_limits[model_name]
        
        # Default fallback
        return 512 if "sentence-transformers" in model_name else 8192

    def evaluate(
        self,
        *,
        original_text: Optional[str] = None,
        compressed_text: Optional[str] = None,
        llm_response: Optional[str] = None,
        reference_answer: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Evaluate similarity using multiple embedding models.
        
        Args:
            original_text: Original text (used with compressed_text).
            compressed_text: Compressed text (used with original_text).
            llm_response: LLM response text (used with reference_answer).
            reference_answer: Reference answer (used with llm_response).
            **kwargs: Additional parameters.
            
        Returns:
            Dictionary with structure:
            {
                "embedding_similarity": {
                    "<model_name>": {
                        "token_count": <int>,
                        "similarity": <float>
                    },
                    ...
                }
            }
        """
        if original_text is not None and compressed_text is not None:
            text_a, text_b = original_text, compressed_text
        elif llm_response is not None and reference_answer is not None:
            text_a, text_b = reference_answer, llm_response
        else:
            raise ValueError(
                "MultiModelEmbeddingSimilarityMetric requires original/compressed texts or response/reference texts."
            )

        if not text_a or not text_b:
            return {"embedding_similarity": {}}

        results: Dict[str, Dict[str, float]] = {}
        skipped_models: List[Tuple[str, str]] = []  # Track skipped models with reasons
        
        for name in self.model_names:
            # Try to load tokenizer
            try:
                tokenizer = self._get_tokenizer(name)
            except Exception as exc:
                reason = f"Failed loading tokenizer: {exc}"
                logger.warning("Model %s: %s", name, reason)
                skipped_models.append((name, reason))
                if not self.skip_on_error:
                    raise
                continue

            # Check token limits
            try:
                max_len = self._get_model_max_length(name, tokenizer)
                len_a = token_utils.token_count(tokenizer, text_a)
                len_b = token_utils.token_count(tokenizer, text_b)
                
                if len_a > max_len:
                    reason = f"Original text exceeds max length ({len_a} > {max_len})"
                    logger.warning("Model %s: %s", name, reason)
                    skipped_models.append((name, reason))
                    continue
                    
                if len_b > max_len:
                    reason = f"Compressed text exceeds max length ({len_b} > {max_len})"
                    logger.warning("Model %s: %s", name, reason)
                    skipped_models.append((name, reason))
                    continue
                    
            except Exception as exc:
                reason = f"Error checking token limits: {exc}"
                logger.warning("Model %s: %s", name, reason)
                if not self.skip_on_error:
                    raise
                skipped_models.append((name, reason))
                continue

            # Compute embeddings and similarity
            try:
                # Get embeddings for both texts
                embed_kwargs = {}
                for key in ["device", "batch_size"]:
                    if key in self.config_params:
                        embed_kwargs[key] = self.config_params[key]
                        
                vecs = ep.embed_text([text_a, text_b], model_name=name, **embed_kwargs)
                
                # Compute cosine similarity (embeddings are already normalized in embed_text)
                similarity = float(np.dot(vecs[0], vecs[1]))
                
                # Get token count for compressed text
                token_count_b = token_utils.token_count(tokenizer, text_b)
                
                results[name] = {
                    "token_count": token_count_b,
                    "similarity": similarity,
                }
                
                logger.debug(
                    "Model %s: similarity=%.4f, tokens=%d", 
                    name, similarity, token_count_b
                )
                
            except Exception as exc:
                reason = f"Embedding computation failed: {exc}"
                logger.warning("Model %s: %s", name, reason)
                if not self.skip_on_error:
                    raise
                skipped_models.append((name, reason))
                continue
        
        # Log summary of skipped models if any
        if skipped_models:
            logger.info(
                "Skipped %d/%d models during evaluation",
                len(skipped_models), len(self.model_names)
            )
            for model, reason in skipped_models:
                logger.debug("  - %s: %s", model, reason)

        return {"embedding_similarity": results}


# Register all metrics
register_validation_metric(
    EmbeddingSimilarityMetric.metric_id, EmbeddingSimilarityMetric
)

register_validation_metric(
    MultiEmbeddingSimilarityMetric.metric_id, MultiEmbeddingSimilarityMetric
)

register_validation_metric(
    MultiModelEmbeddingSimilarityMetric.metric_id, MultiModelEmbeddingSimilarityMetric
)

__all__ = [
    "EmbeddingSimilarityMetric", 
    "MultiEmbeddingSimilarityMetric",
    "MultiModelEmbeddingSimilarityMetric"
]