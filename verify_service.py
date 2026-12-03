from collections import Counter
import csv
import json
from pathlib import Path
import tempfile

from fastapi.testclient import TestClient

import service
from telemetry import ROOT, read_windows


def verify(client):
    with (ROOT / "results/predictions.csv").open(encoding="utf-8", newline="") as file:
        expected = {r["window"]: r for r in csv.DictReader(file)}
    outcomes = Counter()
    saved = None
    for name, samples in read_windows(ROOT / "data/raw.csv"):
        if name not in expected:
            continue
        response = client.post("/predict", json={"window": name, "samples": samples})
        response.raise_for_status()
        result = response.json()
        row = expected[name]
        assert result["alert"] == bool(int(row["alert"]))
        assert result["rule"] == bool(int(row["rule"]))
        assert abs(result["score"] - float(row["score"])) < 1e-8
        outcomes[str((int(row["target"]), int(result["alert"])))] += 1
        if name == "test-0007":
            saved = name, samples, result
    assert sum(outcomes.values()) == len(expected)
    name, samples, result = saved
    assert client.post("/predict", json={"window": name, "samples": samples}).json() == result
    rejected = client.post("/predict", json={"window": name, "samples": samples[:-1]})
    assert rejected.status_code == 422
    changed = [row.copy() for row in samples]
    changed[0][0] += 1
    conflict = client.post("/predict", json={"window": name, "samples": changed})
    assert conflict.status_code == 409
    metrics = client.get("/metrics").text
    assert f"extrusion_windows_total {len(expected)}\n" in metrics
    return {"windows": len(expected), "matched": len(expected), "example": result,
            "repeated_window": "same result", "incomplete_window_http": 422,
            "same_id_different_window_http": 409, "metrics": metrics}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        service.JOURNAL = Path(folder) / "check.db"
        with TestClient(service.app) as client:
            print(json.dumps(verify(client), ensure_ascii=False, indent=2))
