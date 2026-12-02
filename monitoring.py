from pathlib import Path

import pandas as pd

from telemetry import ROOT

BATCH_SIZE = 160
THRESHOLD = .05


def reference_temperatures():
    frame = pd.read_csv(ROOT / "data" / "drift.csv")
    values = frame.loc[frame["group"] == "reference", "value"].to_list()
    if len(values) != BATCH_SIZE:
        raise ValueError(f"В эталоне должно быть {BATCH_SIZE} окон")
    return values


def compare_temperatures(reference, current, report_path: Path):
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    column = "temperature_c"
    definition = DataDefinition(numerical_columns=[column])
    current_data = Dataset.from_pandas(pd.DataFrame({column: current}), definition)
    reference_data = Dataset.from_pandas(pd.DataFrame({column: reference}), definition)
    report = Report([ValueDrift(column=column, method="ks", threshold=THRESHOLD)])
    snapshot = report.run(current_data, reference_data)
    snapshot.save_html(str(report_path))
    return float(snapshot.dict()["metrics"][0]["value"])
