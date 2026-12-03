import argparse
import asyncio
import csv
from datetime import datetime, timezone
import math
from pathlib import Path
from uuid import uuid4

from asyncua import Client, ua
import httpx

from telemetry import CHANNELS, WINDOW_SIZE

SIGNALS = ("Zone6Temp", "MeltPressure", "HaulSpeed")


async def connect_nodes(client, namespace):
    index = await client.get_namespace_index(namespace)
    return [client.get_node(ua.NodeId("Line.Measurements." + name, index)) for name in SIGNALS]


async def read_sample(client, nodes):
    raw = await client.read_attributes(nodes, ua.AttributeIds.Value)
    values = []
    for name, entry in zip(SIGNALS, raw, strict=True):
        if entry.StatusCode is None or not entry.StatusCode.is_good() or entry.Value is None:
            raise ValueError(f"{name}: недостоверный отсчёт OPC UA")
        value = float(entry.Value.Value)
        if not math.isfinite(value):
            raise ValueError(f"{name}: ожидается конечное число")
        values.append(value)
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds"), values


async def run(args):
    async with Client(args.endpoint, timeout=4) as ua_client:
        nodes = await connect_nodes(ua_client, args.namespace)
        async with httpx.AsyncClient(base_url=args.url, timeout=30) as http:
            with args.csv.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(("window", "second", "captured_at_utc", *CHANNELS))
                loop = asyncio.get_running_loop()
                next_tick = loop.time()
                for index in range(args.windows):
                    name = f"{args.series}-{index:04d}-{uuid4().hex[:8]}"
                    rows = []
                    try:
                        for second in range(WINDOW_SIZE):
                            await asyncio.sleep(max(0, next_tick - loop.time()))
                            observed, sample = await read_sample(ua_client, nodes)
                            if loop.time() - next_tick > .5:
                                raise ValueError("пропущен секундный интервал")
                            rows.append((name, second, observed, *sample))
                            next_tick += 1
                    except (ValueError, ua.UaError) as error:
                        print(f"{name}: окно сброшено ({error})")
                        next_tick = loop.time()
                        continue
                    response = await http.post("/predict", json={
                        "window": name, "series": args.series, "samples": [row[3:] for row in rows],
                    })
                    response.raise_for_status()
                    writer.writerows(rows)
                    file.flush()
                    print(response.text)
                    next_tick = loop.time()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Чтение измерений локального стенда v44")
    parser.add_argument("--endpoint", required=True, help="Адрес OPC UA модели SimInTech")
    parser.add_argument("--namespace", default="ua")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--series", default="v44")
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--csv", type=Path, default=Path("v44_received.csv"))
    args = parser.parse_args()
    if args.windows < 1:
        parser.error("--windows должно быть положительным")
    asyncio.run(run(args))
