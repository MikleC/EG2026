from contextlib import asynccontextmanager, closing
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
from threading import Lock

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, PlainTextResponse
from joblib import load
from matplotlib.figure import Figure
import pandas as pd
from pydantic import BaseModel, Field, FiniteFloat

from monitoring import BATCH_SIZE, THRESHOLD, compare_temperatures, reference_temperatures
from telemetry import FEATURES, ROOT, WINDOW_SIZE, measure

MODEL = ROOT / "results/model.joblib"
JOURNAL = Path(os.environ.get("TELEMETRY_DB", ROOT / "runtime/telemetry.db"))
NAME = r"^[a-zA-Z0-9._-]{1,80}$"
MONITOR_LOCK = Lock()
PLOT_LOCK = Lock()


class Window(BaseModel):
    window: str = Field(pattern=NAME)
    series: str | None = Field(default=None, pattern=NAME)
    samples: list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]] = Field(
        min_length=WINDOW_SIZE, max_length=WINDOW_SIZE,
    )


@asynccontextmanager
async def startup(app):
    app.state.model = load(MODEL)
    app.state.model_id = hashlib.sha256(MODEL.read_bytes()).hexdigest()[:12]
    app.state.reference = reference_temperatures()
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(JOURNAL)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS predictions (
            sequence INTEGER PRIMARY KEY,
            window TEXT NOT NULL UNIQUE,
            request_hash TEXT NOT NULL,
            model_id TEXT NOT NULL,
            score REAL NOT NULL,
            alert INTEGER NOT NULL,
            rule INTEGER NOT NULL,
            series TEXT,
            temperature_mean REAL
        )""")
        columns = {row[1] for row in db.execute("PRAGMA table_info(predictions)")}
        if "series" not in columns:
            db.execute("ALTER TABLE predictions ADD COLUMN series TEXT")
        if "temperature_mean" not in columns:
            db.execute("ALTER TABLE predictions ADD COLUMN temperature_mean REAL")
        db.execute("CREATE INDEX IF NOT EXISTS predictions_series ON predictions(series,sequence)")
        db.execute("""CREATE TABLE IF NOT EXISTS drift_reports (
            sequence INTEGER PRIMARY KEY,
            series TEXT NOT NULL,
            batch INTEGER NOT NULL,
            p_value REAL NOT NULL,
            UNIQUE(series,batch)
        )""")
    yield


app = FastAPI(title="Телеметрия экструзионной линии", lifespan=startup)


def report_path(series, batch):
    return JOURNAL.parent / f"drift_{series}_{batch}.html"


def check_drift(series):
    # Проверяем завершённую группу один раз, даже если окна приходят одновременно.
    with MONITOR_LOCK, closing(sqlite3.connect(JOURNAL)) as db:
        count = db.execute("SELECT COUNT(*) FROM predictions WHERE series=?", (series,)).fetchone()[0]
        if count < BATCH_SIZE:
            return
        done = {r[0] for r in db.execute("SELECT batch FROM drift_reports WHERE series=?", (series,))}
        for batch in range(1, count // BATCH_SIZE + 1):
            if batch in done:
                continue
            current = [r[0] for r in db.execute("""
                SELECT temperature_mean FROM predictions WHERE series=?
                ORDER BY sequence LIMIT ? OFFSET ?
            """, (series, BATCH_SIZE, (batch - 1) * BATCH_SIZE))]
            p = compare_temperatures(app.state.reference, current, report_path(series, batch))
            with db:
                db.execute("INSERT OR IGNORE INTO drift_reports(series,batch,p_value) VALUES (?,?,?)",
                           (series, batch, p))


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(ROOT / "dashboard.html", media_type="text/html; charset=utf-8")


@app.get("/health")
def health():
    return {"model_id": app.state.model_id}


@app.post("/predict")
def predict(window: Window):
    payload = json.dumps(window.samples, separators=(",", ":"), allow_nan=False)
    if window.series is not None:
        payload = window.series + "\n" + payload
    request_hash = hashlib.sha256(payload.encode()).hexdigest()
    features, rule = measure(window.samples)
    frame = pd.DataFrame([features], columns=FEATURES)
    score = float(app.state.model.predict_proba(frame)[0, 1])
    alert = int(app.state.model.predict(frame)[0])
    with closing(sqlite3.connect(JOURNAL)) as db, db:
        db.execute("""
            INSERT INTO predictions(window,request_hash,model_id,score,alert,rule,series,temperature_mean)
            VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(window) DO NOTHING
        """, (window.window, request_hash, app.state.model_id, score, alert, int(rule),
              window.series, features["temperature_mean"]))
        row = db.execute("""
            SELECT request_hash, model_id, score, alert, rule FROM predictions WHERE window = ?
        """, (window.window,)).fetchone()
        if row[0] != request_hash:
            raise HTTPException(409, "У сохранённого окна другой набор отсчётов")
    if window.series:
        check_drift(window.series)
    return {"window": window.window, "model_id": row[1], "score": row[2],
            "alert": bool(row[3]), "rule": bool(row[4])}


@app.get("/status")
def status():
    with closing(sqlite3.connect(JOURNAL)) as db:
        db.row_factory = sqlite3.Row
        counts = db.execute("SELECT count(*), coalesce(sum(alert),0) FROM predictions").fetchone()
        windows = db.execute("""
            SELECT window, score, alert, rule, temperature_mean
            FROM predictions ORDER BY sequence DESC LIMIT 10
        """).fetchall()
        reports = db.execute("""
            SELECT series, batch, p_value FROM drift_reports ORDER BY sequence DESC LIMIT 10
        """).fetchall()
    return {"windows": counts[0], "alerts": counts[1], "recent": [dict(row) for row in windows],
            "threshold": THRESHOLD, "batch_size": BATCH_SIZE, "reports": [
                {**dict(row), "drift": row["p_value"] < THRESHOLD} for row in reports
            ]}


@app.get("/reports/{series}/{batch}", include_in_schema=False)
def download_report(series: str, batch: int):
    from re import fullmatch

    if not fullmatch(NAME, series) or batch < 1:
        raise HTTPException(404)
    path = report_path(series, batch)
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="text/html; charset=utf-8")


@app.get("/trend.png", include_in_schema=False)
def trend():
    with closing(sqlite3.connect(JOURNAL)) as db:
        rows = db.execute("""
            SELECT sequence, temperature_mean, score FROM predictions
            WHERE temperature_mean IS NOT NULL ORDER BY sequence DESC LIMIT 60
        """).fetchall()
    with PLOT_LOCK:
        picture = Figure(figsize=(9, 3.1), layout="constrained")
        top, bottom = picture.subplots(2, 1, sharex=True)
        for ax in (top, bottom):
            ax.grid(axis="y", alpha=.22)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        top.set_ylabel("Температура, °C")
        bottom.set(xlabel="Запись в журнале", ylabel="Оценка модели", ylim=(0, 1))
        if rows:
            x, t, s = zip(*reversed(rows))
            top.plot(x, t, color="#31526b", marker=".", linewidth=1.2)
            bottom.plot(x, s, color="#31786b", marker=".", linewidth=1.2)
        else:
            top.text(.5, .5, "Ожидание первого окна", transform=top.transAxes, ha="center")
        buffer = BytesIO()
        picture.savefig(buffer, format="png", dpi=125)
    return Response(buffer.getvalue(), media_type="image/png")


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    current = status()
    lines = [
        "# TYPE extrusion_windows_total counter", f"extrusion_windows_total {current['windows']}",
        "# TYPE extrusion_alerts_total counter", f"extrusion_alerts_total {current['alerts']}",
    ]
    if current["recent"]:
        lines.extend(["# TYPE extrusion_last_score gauge",
                      f"extrusion_last_score {current['recent'][0]['score']}"])
    if current["reports"]:
        report = current["reports"][0]
        lines.extend(["# TYPE extrusion_drift_p_value gauge",
                      f"extrusion_drift_p_value {report['p_value']}",
                      "# TYPE extrusion_drift_detected gauge",
                      f"extrusion_drift_detected {int(report['drift'])}"])
    return "\n".join(lines) + "\n"
