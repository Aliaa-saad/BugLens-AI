from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

@dataclass(frozen=True)
class Config:
    seed: int = 42
    validation_fraction: float = 0.15
    max_features: int = 30000
    embedding_size: int = 64
    embedding_epochs: int = 5
    max_vocab: int = 16000
    # Two reports of at most 59 tokens + separator, then right-padding to 120.
    max_length: int = 120
    report_limit: int = 59
    title_limit: int = 24
    hidden_size: int = 32
    batch_size: int = 128
    epochs: int = 3
    learning_rate: float = 0.001
    train_queries: int = 4000
    val_queries: int = 800
    test_queries: int = 1200
    ranking_queries: int = 300
    shortlist: int = 30
    threads: int = 4

    @classmethod
    def quick(cls):
        return cls(embedding_epochs=1, epochs=1, train_queries=160,
                   val_queries=60, test_queries=80, ranking_queries=30)

def paths(root=ROOT):
    root = Path(root)
    # Keep the old PyTorch data, weights and metrics intact.
    return {
        "raw": root / "data/raw/bughub_thunderbird",
        "processed": root / "data/processed/keras",
        "models": root / "models/keras",
        "results": root / "results/keras",
    }
