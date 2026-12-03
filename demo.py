import argparse
import json
from pathlib import Path
import time

import httpx
import numpy as np

from simulate import SEED, generate_window
from telemetry import ROOT, read_windows


def windows(csv_path, prefix):
    for name, samples in read_windows(csv_path):
        if name.startswith(prefix):
            yield {"window": name, "samples": samples}


def demo_windows(run):
    first = next(windows(ROOT / "data/raw.csv", "test-0007"))
    yield {**first, "window": run + "-" + first["window"]}
    rng = np.random.default_rng(SEED + 1)
    # Генератор сначала создаёт эталон, чтобы повторить порядок пакетного расчёта.
    for _ in range(160):
        generate_window(rng, faults=False)
    for mode, shift in (("control", 0), ("changed", 4)):
        series = run + "-" + mode
        for i in range(160):
            samples, _ = generate_window(rng, temperature_change=shift, faults=False)
            yield {"window": f"{series}-{i:03d}", "series": series, "samples": samples.tolist()}


def main():
    parser = argparse.ArgumentParser(description="Отправка окон телеметрии")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--run", default="demo")
    parser.add_argument("--prefix", help="Отобрать окна из CSV по началу идентификатора")
    parser.add_argument("--csv", type=Path, help="Воспроизвести окна из указанного файла")
    parser.add_argument("--interval", type=float, default=0.0)
    parser.add_argument("--jsonl", action="store_true", help="Вывести сообщения для Kafka")
    args = parser.parse_args()
    if args.interval < 0:
        parser.error("--interval должен быть неотрицательным")

    if args.csv is not None or args.prefix is not None:
        queue = windows(args.csv or ROOT / "data/raw.csv", args.prefix or "")
    else:
        queue = demo_windows(args.run)
    count = 0
    with httpx.Client(base_url=args.url, timeout=30) as http:
        for message in queue:
            if args.jsonl:
                print(json.dumps(message, separators=(",", ":")), flush=True)
            else:
                result = http.post("/predict", json=message)
                result.raise_for_status()
                if "series" not in message:
                    print(result.text)
                elif message["window"].endswith("-159"):
                    state = http.get("/status")
                    state.raise_for_status()
                    report = next(item for item in state.json()["reports"]
                                  if item["series"] == message["series"])
                    print(json.dumps(report, ensure_ascii=False))
            count += 1
            if args.interval:
                time.sleep(args.interval)
    if not count:
        parser.error("В CSV нет окон с таким префиксом")


if __name__ == "__main__":
    main()
