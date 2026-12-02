from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WINDOW_SIZE = 30
CHANNELS = ("temperature_c", "pressure_mpa", "haul_speed_m_min")
FEATURES = (
    "temperature_mean", "temperature_std", "pressure_mean", "pressure_std",
    "speed_mean", "speed_std", "pressure_range", "pressure_step", "temperature_jump",
)
TEMPERATURE_LIMITS = (250.0, 260.0)
PRESSURE_LIMITS = (9.6, 12.6)


def measure(samples):
    values = np.asarray(samples, dtype=float)
    if values.shape != (WINDOW_SIZE, len(CHANNELS)) or not np.isfinite(values).all():
        raise ValueError(f"Ожидалось {WINDOW_SIZE} отсчётов по трём каналам")
    temperature, pressure, speed = values.T
    features = dict(zip(FEATURES, (
        temperature.mean(), temperature.std(), pressure.mean(), pressure.std(),
        speed.mean(), speed.std(), np.ptp(pressure),
        np.abs(np.diff(pressure)).mean(), np.abs(np.diff(temperature)).max(),
    )))
    t_low, t_high = TEMPERATURE_LIMITS
    p_low, p_high = PRESSURE_LIMITS
    alarm = ((temperature < t_low) | (temperature > t_high)
             | (pressure < p_low) | (pressure > p_high)).any()
    return features, bool(alarm)


def read_windows(path):
    windows = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            seconds = windows[row["window"]]
            second = int(row["second"])
            if second in seconds:
                raise ValueError(f"Повтор отсчёта {row['window']}/{second}")
            seconds[second] = [float(row[name]) for name in CHANNELS]
    for name, seconds in windows.items():
        if set(seconds) != set(range(WINDOW_SIZE)):
            raise ValueError(f"Неполное окно {name}")
        yield name, [seconds[i] for i in range(WINDOW_SIZE)]
