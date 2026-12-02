from pathlib import Path

import numpy as np
import pandas as pd

from telemetry import CHANNELS, ROOT, WINDOW_SIZE, measure

SEED = 20261201
# Эти уровни округлены по первой записи q6 стенда v44.
NOMINAL_TEMPERATURE = 255.0
NOMINAL_PRESSURE = 11.1
NOMINAL_SPEED = 4.9


def generate_window(rng, *, temperature_change=0.0, faults=True):
    size = WINDOW_SIZE
    load = rng.normal()
    phase = rng.uniform(0, 2 * np.pi)
    wave = np.sin(np.arange(size) * .22 + phase)
    temperature = (NOMINAL_TEMPERATURE + temperature_change + 1.6 * load
                   + .45 * wave + rng.normal(0, .27, size))
    pressure = NOMINAL_PRESSURE + .48 * load + .13 * wave + rng.normal(0, .09, size)
    speed = NOMINAL_SPEED + .09 * load + rng.normal(0, .025, size)
    scenario = (rng.choice(["обычное", "удержание", "шум", "смещение"],
                           p=[.80, .07, .07, .06]) if faults else "обычное")
    start = int(rng.integers(2, 12))

    if scenario == "удержание":
        pressure[start:] = pressure[start]
    elif scenario == "шум":
        pressure[start:] += rng.normal(0, rng.uniform(.18, .65), size - start)
    elif scenario == "смещение":
        temperature[start:] += rng.uniform(.7, 3.8)

    return np.round(np.column_stack((temperature, pressure, speed)), 5), scenario


def prepare():
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    raw = []
    for split, count in (("train", 800), ("test", 400)):
        windows = []
        for i in range(count):
            name = f"{split}-{i:04d}"
            samples, scenario = generate_window(rng)
            features, alarm = measure(samples)
            windows.append({"window": name, "scenario": scenario, "rule": int(alarm),
                            **features, "target": int(scenario != "обычное")})
            raw.extend((name, j, *row) for j, row in enumerate(samples))
        pd.DataFrame(windows).to_csv(data / f"{split}.csv", index=False)
    pd.DataFrame(raw, columns=("window", "second", *CHANNELS)).to_csv(data / "raw.csv", index=False)

    # Эталон, штатный повтор и новый режим получают независимые окна.
    rng = np.random.default_rng(SEED + 1)
    groups = []
    for name, change in (("reference", 0), ("control", 0), ("changed", 4)):
        for i in range(160):
            samples, _ = generate_window(rng, temperature_change=change, faults=False)
            groups.append((name, i, float(samples[:, 0].mean())))
    pd.DataFrame(groups, columns=["group", "window_index", "value"]).to_csv(data / "drift.csv", index=False)


if __name__ == "__main__":
    prepare()
