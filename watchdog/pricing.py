"""Best-effort token pricing for cost estimation.

Prices are USD per 1M tokens (input, output). Models not in the table
fall back to a generic small-model rate. Estimates only — never used
for billing.
"""

from __future__ import annotations

# (input_per_million, output_per_million) USD
PRICING_USD_PER_MILLION: dict[str, tuple[float, float]] = {
    # Anthropic
    "claude-3-5-sonnet": (3.0, 15.0),
    "claude-3-5-sonnet-20241022": (3.0, 15.0),
    "claude-3-5-sonnet-latest": (3.0, 15.0),
    "claude-3-5-haiku": (0.80, 4.0),
    "claude-3-5-haiku-20241022": (0.80, 4.0),
    "claude-3-opus": (15.0, 75.0),
    "claude-3-opus-20240229": (15.0, 75.0),
    "claude-3-sonnet": (3.0, 15.0),
    "claude-3-haiku": (0.25, 1.25),
    "claude-3-haiku-20240307": (0.25, 1.25),
    "claude-sonnet-4": (3.0, 15.0),
    "claude-opus-4": (15.0, 75.0),
    # OpenAI
    "gpt-4o": (2.50, 10.0),
    "gpt-4o-2024-08-06": (2.50, 10.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o-mini-2024-07-18": (0.15, 0.60),
    "gpt-4-turbo": (10.0, 30.0),
    "gpt-4": (30.0, 60.0),
    "gpt-3.5-turbo": (0.50, 1.50),
    "o1": (15.0, 60.0),
    "o1-mini": (3.0, 12.0),
    "o3-mini": (1.10, 4.40),
}

DEFAULT_PRICE = (1.0, 3.0)  # generic small-model fallback


def normalise(model: str) -> str:
    if not model:
        return ""
    return model.lower().strip()


def lookup_price(model: str) -> tuple[float, float]:
    m = normalise(model)
    if m in PRICING_USD_PER_MILLION:
        return PRICING_USD_PER_MILLION[m]
    # try prefix matches: "gpt-4o-2024-08-06" -> "gpt-4o"
    for key, price in PRICING_USD_PER_MILLION.items():
        if m.startswith(key):
            return price
    return DEFAULT_PRICE


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Return USD cost estimate for the given token counts."""
    inp_rate, out_rate = lookup_price(model)
    return (input_tokens * inp_rate + output_tokens * out_rate) / 1_000_000.0
