"""
DriftScope — Synthetic Drift Stream Generator
==============================================
Generates four benchmark concept-drift streams, each with 100 000 instances
and drift at known positions, then saves them as CSV files to data/.

Streams
-------
sine1   — Abrupt drift at position 50 000 (Sine concept change)
stagger — Abrupt drifts at positions 33 333 and 66 666 (three Stagger concepts)
led     — Gradual drift: noise rate increases linearly from 0 → 50 %
mixed   — Combination: Sine → Stagger → Sine(alt) → gradual noise

Usage
-----
    python data/synthetic.py
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).parent
_N = 100_000
_SEED = 42


# ======================================================================
# Sine1  —  abrupt drift at 50 000
# ======================================================================


def generate_sine1(
    n: int = _N,
    drift_at: int = 50_000,
    random_state: int = _SEED,
) -> tuple[pd.DataFrame, list[int]]:
    """
    Generate the Sine1 dataset with a single abrupt concept change.

    Features
    --------
    x1, x2 : Uniform(-1, 1)  — relevant features that define the concept
    x3, x4 : Uniform(-1, 1)  — irrelevant noise features

    Concepts
    --------
    Before drift  (t < drift_at)  : y = 1  iff  x2 > sin(x1)
    After  drift  (t ≥ drift_at)  : y = 1  iff  x1 > sin(x2)   (roles swapped)

    Parameters
    ----------
    n : int
        Total number of instances.
    drift_at : int
        Sample index at which the concept changes abruptly.
    random_state : int
        RNG seed for reproducibility.

    Returns
    -------
    tuple[pd.DataFrame, list[int]]
        (dataframe, [drift_position])
    """
    rng = np.random.default_rng(random_state)
    x1 = rng.uniform(-1, 1, n)
    x2 = rng.uniform(-1, 1, n)
    x3 = rng.uniform(-1, 1, n)
    x4 = rng.uniform(-1, 1, n)

    y = np.empty(n, dtype=int)
    y[:drift_at] = (x2[:drift_at] > np.sin(x1[:drift_at])).astype(int)
    y[drift_at:] = (x1[drift_at:] > np.sin(x2[drift_at:])).astype(int)

    df = pd.DataFrame(
        {"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y, "t": np.arange(n)}
    )
    return df, [drift_at]


# ======================================================================
# Stagger  —  abrupt drifts at 33 333 and 66 666
# ======================================================================


def generate_stagger(
    n: int = _N,
    random_state: int = _SEED,
) -> tuple[pd.DataFrame, list[int]]:
    """
    Generate the Stagger dataset with two abrupt concept changes.

    Features (binary)
    -----------------
    outlook     : {0=sunny, 1=cloudy}
    temperature : {0=warm,  1=cool}
    humidity    : {0=normal, 1=high}

    Concepts
    --------
    C1 (t <  33 333) : y = 1 iff  outlook=sunny  AND temperature=warm
    C2 (33 333–66 666) : y = 1 iff  outlook=sunny  OR  humidity=normal
    C3 (t ≥ 66 666) : y = 1 iff  temperature=warm

    Parameters
    ----------
    n : int
        Total number of instances.
    random_state : int
        RNG seed for reproducibility.

    Returns
    -------
    tuple[pd.DataFrame, list[int]]
        (dataframe, [drift_position_1, drift_position_2])
    """
    rng = np.random.default_rng(random_state)
    d1, d2 = n // 3, 2 * n // 3

    outlook = rng.integers(0, 2, n)
    temperature = rng.integers(0, 2, n)
    humidity = rng.integers(0, 2, n)

    y = np.empty(n, dtype=int)
    # Concept 1
    y[:d1] = ((outlook[:d1] == 0) & (temperature[:d1] == 0)).astype(int)
    # Concept 2
    y[d1:d2] = ((outlook[d1:d2] == 0) | (humidity[d1:d2] == 0)).astype(int)
    # Concept 3
    y[d2:] = (temperature[d2:] == 0).astype(int)

    df = pd.DataFrame(
        {
            "outlook": outlook,
            "temperature": temperature,
            "humidity": humidity,
            "y": y,
            "t": np.arange(n),
        }
    )
    return df, [d1, d2]


# ======================================================================
# LED  —  gradual drift (noise rate 0 → 50 %)
# ======================================================================

# LED segment encoding for digits 0–9
# Segments: s0 s1 s2 s3 s4 s5 s6
_LED_ENCODING = {
    0: [1, 1, 1, 1, 1, 1, 0],
    1: [0, 0, 1, 1, 0, 0, 0],
    2: [1, 0, 1, 0, 1, 1, 1],
    3: [1, 0, 1, 1, 0, 1, 1],
    4: [0, 1, 1, 1, 0, 0, 1],
    5: [1, 1, 0, 1, 0, 1, 1],
    6: [1, 1, 0, 1, 1, 1, 1],
    7: [1, 0, 1, 1, 0, 0, 0],
    8: [1, 1, 1, 1, 1, 1, 1],
    9: [1, 1, 1, 1, 0, 1, 1],
}
_LED_MATRIX = np.array([_LED_ENCODING[d] for d in range(10)])  # [10, 7]


def generate_led(
    n: int = _N,
    random_state: int = _SEED,
    max_noise: float = 0.50,
    n_noise_features: int = 10,
) -> tuple[pd.DataFrame, list[int]]:
    """
    Generate the LED dataset with gradual concept drift via increasing noise.

    The concept (digit parity) is constant; drift manifests as a linearly
    increasing bit-flip noise rate on all seven LED segment features.

    Features
    --------
    s0–s6      : LED segment bits (noisy)
    n0–n{k-1}  : random binary noise features (irrelevant)

    Target
    ------
    y = digit % 2   (0 = even digit, 1 = odd digit)

    Drift
    -----
    Noise rate increases linearly from 0 at t=0 to ``max_noise`` at t=n-1.
    There is no single abrupt change point; the list of returned positions
    marks the quarter- and three-quarter points as reference anchors.

    Parameters
    ----------
    n : int
        Total number of instances.
    random_state : int
        RNG seed.
    max_noise : float
        Maximum bit-flip probability at the end of the stream (default 0.5).
    n_noise_features : int
        Number of irrelevant binary features appended.

    Returns
    -------
    tuple[pd.DataFrame, list[int]]
        (dataframe, [n//4, 3*n//4])  — reference anchor points for evaluation
    """
    rng = np.random.default_rng(random_state)
    digits = rng.integers(0, 10, n)

    # True segment patterns
    segments_clean = _LED_MATRIX[digits]  # [n, 7]

    # Linearly increasing noise rate
    noise_rates = np.linspace(0.0, max_noise, n)
    flip_mask = rng.random((n, 7)) < noise_rates[:, None]
    segments_noisy = np.where(flip_mask, 1 - segments_clean, segments_clean)

    # Irrelevant binary noise features
    noise_cols = rng.integers(0, 2, (n, n_noise_features))

    y = (digits % 2).astype(int)

    seg_df = pd.DataFrame(segments_noisy, columns=[f"s{i}" for i in range(7)])
    noise_df = pd.DataFrame(noise_cols, columns=[f"n{i}" for i in range(n_noise_features)])

    df = pd.concat(
        [seg_df, noise_df, pd.Series(y, name="y"), pd.Series(np.arange(n), name="t")],
        axis=1,
    )
    return df, [n // 4, 3 * n // 4]


# ======================================================================
# Mixed  —  compound stream with abrupt and gradual drift
# ======================================================================


def generate_mixed(
    n: int = _N,
    random_state: int = _SEED,
) -> tuple[pd.DataFrame, list[int]]:
    """
    Generate a Mixed stream combining Sine, Stagger, and gradual noise.

    Segment layout (each 25 000 instances)
    ---------------------------------------
    [0, 25 000)     : Sine1 concept A  (x2 > sin(x1))
    [25 000, 50 000) : Sine1 concept B  (x1 > sin(x2))  — abrupt at 25 000
    [50 000, 75 000) : Stagger concept 1               — abrupt at 50 000
    [75 000, 100 000) : Stagger concept 2 with gradual noise — abrupt at 75 000

    The feature space is the union of Sine1 (x1–x4) and Stagger
    (outlook, temperature, humidity) features.  Missing features for
    each segment are filled with zeros.

    Parameters
    ----------
    n : int
        Total number of instances.
    random_state : int
        RNG seed.

    Returns
    -------
    tuple[pd.DataFrame, list[int]]
        (dataframe, [25000, 50000, 75000])
    """
    rng = np.random.default_rng(random_state)
    seg = n // 4
    d1, d2, d3 = seg, 2 * seg, 3 * seg
    drift_positions = [d1, d2, d3]

    t = np.arange(n)
    x1 = rng.uniform(-1, 1, n)
    x2 = rng.uniform(-1, 1, n)
    x3 = rng.uniform(-1, 1, n)
    x4 = rng.uniform(-1, 1, n)
    outlook = rng.integers(0, 2, n)
    temperature = rng.integers(0, 2, n)
    humidity = rng.integers(0, 2, n)

    y = np.empty(n, dtype=int)
    # Segment 0: Sine1 concept A
    y[:d1] = (x2[:d1] > np.sin(x1[:d1])).astype(int)
    # Segment 1: Sine1 concept B
    y[d1:d2] = (x1[d1:d2] > np.sin(x2[d1:d2])).astype(int)
    # Segment 2: Stagger concept 1
    y[d2:d3] = ((outlook[d2:d3] == 0) & (temperature[d2:d3] == 0)).astype(int)
    # Segment 3: Stagger concept 2 + gradual noise
    clean = ((outlook[d3:] == 0) | (humidity[d3:] == 0)).astype(int)
    noise_rate = np.linspace(0.0, 0.30, n - d3)
    flip = rng.random(n - d3) < noise_rate
    y[d3:] = np.where(flip, 1 - clean, clean)

    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x4": x4,
            "outlook": outlook,
            "temperature": temperature,
            "humidity": humidity,
            "y": y,
            "t": t,
        }
    )
    return df, drift_positions


# ======================================================================
# Generate and save all streams
# ======================================================================


def generate_all(output_dir: Path = _DATA_DIR) -> dict[str, list[int]]:
    """
    Generate all four synthetic streams and save them as CSV files.

    Files written
    -------------
    data/sine1.csv
    data/stagger.csv
    data/led.csv
    data/mixed.csv

    Also writes ``data/drift_positions.csv`` recording the ground-truth
    drift positions for each stream (used by the experiment runner).

    Parameters
    ----------
    output_dir : Path
        Directory to write CSV files (default: data/).

    Returns
    -------
    dict[str, list[int]]
        Mapping stream_name → [drift_position, ...]
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    all_positions: dict[str, list[int]] = {}

    generators = {
        "sine1": generate_sine1,
        "stagger": generate_stagger,
        "led": generate_led,
        "mixed": generate_mixed,
    }

    for name, gen_fn in generators.items():
        logger.info("Generating '%s' stream (%d instances)…", name, _N)
        df, positions = gen_fn()
        csv_path = output_dir / f"{name}.csv"
        df.to_csv(csv_path, index=False)
        all_positions[name] = positions
        logger.info(
            "  Saved %s  (drift at %s)",
            csv_path,
            positions,
        )

    # Save ground-truth positions table
    rows = [
        {"stream": name, "drift_positions": str(pos)}
        for name, pos in all_positions.items()
    ]
    pos_path = output_dir / "drift_positions.csv"
    pd.DataFrame(rows).to_csv(pos_path, index=False)
    logger.info("Drift positions saved to %s", pos_path)

    return all_positions


# ======================================================================
# CLI entry point
# ======================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    )
    positions = generate_all()
    print("\nGeneration complete.")
    for stream, pos in positions.items():
        print(f"  {stream:10s}: drift at positions {pos}")
