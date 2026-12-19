from abc import ABC, abstractmethod

import torch
from sentence_transformers import SentenceTransformer


class LogEncoder(ABC):
    @abstractmethod
    def encode(self, texts: list[str]) -> torch.Tensor:
        pass


class SBERTLogEncoder(LogEncoder):
    def __init__(self, model_name="all-MiniLM-L6-v2", device="cuda"):
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: list[str]) -> torch.Tensor:
        # Returns tensor of shape (Batch, 384)
        return self.model.encode(texts, convert_to_tensor=True)


