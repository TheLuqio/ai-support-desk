"""Estimate API cost from token counts, using the prices in config.yaml."""
from pipeline.config import load_config


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    prices = load_config().get("pricing", {}).get(model)
    if prices is None:
        return None
    return (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1_000_000
