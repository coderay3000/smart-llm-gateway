# Illustrative shadow rates (USD per 1M tokens) for benchmarking free-tier traffic.
# Replace with exact vendor pricing whenever comparing against specific paid SKUs.
BASELINE_INPUT_PER_1M = 2.50
BASELINE_OUTPUT_PER_1M = 10.00

SHADOW_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "groq": (0.15, 0.60),
    "gemini": (0.30, 2.50),
    "cache": (0.0, 0.0),
}


def calculate_shadow_cost(
    provider: str,
    prompt_tokens: int,
    completion_tokens: int,
    cache_hit: bool = False,
) -> tuple[float, float]:
    """Returns (estimated_cost_usd, estimated_saved_usd)."""
    p_tok = max(0, int(prompt_tokens))
    c_tok = max(0, int(completion_tokens))

    baseline_cost = (
        p_tok * BASELINE_INPUT_PER_1M + c_tok * BASELINE_OUTPUT_PER_1M
    ) / 1_000_000

    if cache_hit:
        actual_cost = 0.0
    else:
        in_rate, out_rate = SHADOW_RATES_PER_1M.get(
            provider,
            (BASELINE_INPUT_PER_1M, BASELINE_OUTPUT_PER_1M),
        )
        actual_cost = (p_tok * in_rate + c_tok * out_rate) / 1_000_000

    saved_cost = max(0.0, baseline_cost - actual_cost)
    return round(actual_cost, 6), round(saved_cost, 6)