import random


def deterministic_subsample(samples, ratio, seed, site_offset):
    """Select a stable client-local subset without changing the test set."""
    samples = sorted(samples)
    if not 0 < ratio <= 1:
        raise ValueError(f"sample_ratio must be in (0, 1], got {ratio}")
    if ratio == 1 or not samples:
        return samples

    sample_count = max(1, int(round(len(samples) * ratio)))
    rng = random.Random(seed + site_offset)
    return sorted(rng.sample(samples, sample_count))
