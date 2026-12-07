"""Success rates with confidence intervals, for honest reporting of evaluation runs."""

import math

Z_95 = 1.959964


def wilson_interval(successes, episodes, z=Z_95):
    """95% Wilson score interval for a success rate; well behaved at 0% and 100%."""
    if episodes <= 0:
        raise ValueError("Need at least one episode.")
    p = successes / episodes
    denominator = 1 + z * z / episodes
    centre = (p + z * z / (2 * episodes)) / denominator
    half = z * math.sqrt(p * (1 - p) / episodes + z * z / (4 * episodes * episodes)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def success_summary(successes, episodes, label="Success"):
    low, high = wilson_interval(successes, episodes)
    return f"{label}: {successes}/{episodes} ({successes / episodes:.1%}; 95% CI {low:.1%} to {high:.1%})"
