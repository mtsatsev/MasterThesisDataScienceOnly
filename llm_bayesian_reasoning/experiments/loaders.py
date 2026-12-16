import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from llm_bayesian_reasoning.estimators.huggingface_language_model import (
    HuggingFaceLanguageModel,
)


def load_language_model(
    model_name: str, quantization: str | None = None
) -> HuggingFaceLanguageModel:
    """
    Load a causal language model and its tokenizer once, for all estimators.

    The model goes to the GPU when there is one (device_map="auto") and is put in
    evaluation mode. Without quantization it keeps the data type it was saved in;
    with "4bit" it is loaded as the old runs did: bitsandbytes NF4 with float16
    compute.

    Args:
        model_name (str):
            The Hugging Face model name or local path.
        quantization (str | None):
            None for full precision, or "4bit".

    Returns:
        HuggingFaceLanguageModel: The loaded model behind the LanguageModel
            protocol.
    """
    if quantization not in (None, "4bit"):
        raise ValueError(f"Unknown quantization {quantization!r}; use None or '4bit'")

    settings = {"device_map": "auto", "dtype": "auto"}
    if quantization == "4bit":
        settings["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, **settings)
    model.eval()
    return HuggingFaceLanguageModel(model, tokenizer)


class E5QueryEncoder:
    """The QueryEncoder protocol on a sentence-transformers E5 model."""

    def __init__(self, model: SentenceTransformer):
        """
        Args:
            model (SentenceTransformer):
                The loaded E5 model.
        """
        self.model = model

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        Return one embedding row per text; the texts already carry their prefix.

        Args:
            texts (list[str]):
                The texts to embed, e.g. "query: <query>".

        Returns:
            np.ndarray: One row per text.
        """
        return self.model.encode(texts, convert_to_numpy=True)


def load_query_encoder(model_name: str) -> E5QueryEncoder:
    """
    Load the E5 model that embeds queries; it must be the model the E5 index was
    built with.

    Args:
        model_name (str):
            The sentence-transformers model name or local path.

    Returns:
        E5QueryEncoder: The loaded encoder behind the QueryEncoder protocol.
    """
    return E5QueryEncoder(SentenceTransformer(model_name))
