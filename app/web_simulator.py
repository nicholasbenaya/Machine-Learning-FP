"""Awwwards-grade Dual-Mode Web Policy Simulator server (zero extra dependencies).

Serves app/static/simulator.html and exposes fast (<15ms) live predictions
from the verified LightGBM BayesOpt models (PISA 2022 and Combined 2022+2025).

Run:
    python app/web_simulator.py
Then open:
    http://localhost:8000
"""

from __future__ import annotations

import json
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATIC_HTML = ROOT / "app" / "static" / "simulator.html"
LEVEL2_CUTOFF = 420.07

DATASET_CONFIGS = {
    "2022": {
        "label": "PISA 2022",
        "detail": "13,439 students, 56 features",
        "metrics": "RMSE 49.22 | R² 0.375 | ROC-AUC 0.819",
        "data": ROOT / "data" / "processed" / "pisa_idn_2022.parquet",
        "schema": ROOT / "data" / "processed" / "feature_schema.json",
        "reg": ROOT / "outputs" / "models" / "best_tabular_reg.joblib",
        "cls": ROOT / "outputs" / "models" / "best_tabular_cls.joblib",
    },
    "2022_2025": {
        "label": "2022 + 2025",
        "detail": "27,607 students, 40 shared features",
        "metrics": "RMSE 50.02 | R² 0.328 | ROC-AUC 0.799",
        "data": ROOT / "data" / "processed" / "pisa_idn_2022_2025.parquet",
        "schema": ROOT / "data" / "processed" / "feature_schema_multi_cycle.json",
        "reg": ROOT / "outputs" / "multi_cycle" / "best_multi_cycle_reg.joblib",
        "cls": ROOT / "outputs" / "multi_cycle" / "best_multi_cycle_cls.joblib",
    },
}


class ModelRegistry:
    """Loads all available LightGBM models and empirical baselines once at startup."""

    def __init__(self) -> None:
        self.models: dict[str, dict] = {}
        for mode, cfg in DATASET_CONFIGS.items():
            if not all(cfg[k].exists() for k in ("data", "schema", "reg", "cls")):
                continue
            df = pd.read_parquet(cfg["data"])
            schema = json.loads(cfg["schema"].read_text(encoding="utf-8"))
            reg = joblib.load(cfg["reg"])
            cls = joblib.load(cfg["cls"])
            base_row = self._build_baseline(df, schema)
            base_score = float(reg.predict(base_row)[0])
            base_risk = float(cls.predict_proba(base_row)[0, 1]) * 100.0
            defaults = {
                "ESCS": round(float(base_row["ESCS"].iloc[0]), 1),
                "ICTRES": round(float(base_row["ICTRES"].iloc[0]), 1),
                "ST322Q01JA": int(max(1, min(5, round(float(base_row["ST322Q01JA"].iloc[0]))))),
                "ST322Q06JA": int(max(1, min(5, round(float(base_row["ST322Q06JA"].iloc[0]))))),
                "TEACHSUP": round(float(base_row["TEACHSUP"].iloc[0]), 1),
                "EDUSHORT": round(float(base_row["EDUSHORT"].iloc[0]), 1),
                "ST255Q01JA": int(max(1, min(6, round(float(base_row["ST255Q01JA"].iloc[0]))))),
            }
            if mode == "2022":
                defaults["ST273Q06JA"] = int(max(1, min(4, round(float(base_row["ST273Q06JA"].iloc[0])))))
                defaults["DISCLIM"] = round(float(base_row["DISCLIM"].iloc[0]), 1)
            else:
                defaults["cycle"] = 2025

            self.models[mode] = {
                "meta": {
                    "mode": mode,
                    "label": cfg["label"],
                    "detail": cfg["detail"],
                    "metrics": cfg["metrics"],
                    "base_score": round(base_score, 2),
                    "base_risk": round(base_risk, 2),
                    "defaults": defaults,
                },
                "base_row": base_row,
                "reg": reg,
                "cls": cls,
            }

    @staticmethod
    def _build_baseline(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
        row = {}
        for col in schema["numeric_features"] + schema["ordinal_features"]:
            row[col] = float(df[col].median())
        for col in schema["nominal_features"]:
            modes = df[col].dropna().mode()
            row[col] = str(modes.iloc[0]) if len(modes) > 0 else "Missing"
        return pd.DataFrame([row])

    def init_payload(self) -> dict:
        default_mode = "2022_2025" if "2022_2025" in self.models else next(iter(self.models))
        return {
            "cutoff": LEVEL2_CUTOFF,
            "default_mode": default_mode,
            "modes": {k: v["meta"] for k, v in self.models.items()},
        }

    def predict(self, mode: str, overrides: dict) -> dict:
        if mode not in self.models:
            raise KeyError(f"Unknown mode: {mode}")
        entry = self.models[mode]
        sim = entry["base_row"].copy()
        for k, val in overrides.items():
            if k in sim.columns:
                sim[k] = float(val)
        score = float(entry["reg"].predict(sim)[0])
        risk = float(entry["cls"].predict_proba(sim)[0, 1]) * 100.0
        base_score = entry["meta"]["base_score"]
        base_risk = entry["meta"]["base_risk"]
        return {
            "score": round(score, 1),
            "risk": round(risk, 1),
            "delta_score": round(score - base_score, 1),
            "delta_risk": round(risk - base_risk, 1),
            "gap_to_l2": round(LEVEL2_CUTOFF - score, 1),
        }


REGISTRY: ModelRegistry | None = None


class SimulatorHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return  # Keep terminal output clean during presentation

    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path).path
        if parsed in ("/", "/index.html"):
            html = STATIC_HTML.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif parsed == "/api/init":
            assert REGISTRY is not None
            self._send_json(REGISTRY.init_payload())
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            assert REGISTRY is not None
            result = REGISTRY.predict(payload["mode"], payload.get("values", {}))
            self._send_json(result)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def main() -> None:
    global REGISTRY
    port = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8000
    no_browser = "--no-browser" in sys.argv
    print("Loading OECD PISA LightGBM models (2022 & Combined 2022+2025)...")
    REGISTRY = ModelRegistry()
    if not REGISTRY.models:
        raise RuntimeError("No trained model artifacts found in outputs/.")
    server = ThreadingHTTPServer(("127.0.0.1", port), SimulatorHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"Policy Simulator live at {url}  (Ctrl+C to stop)")
    if not no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
