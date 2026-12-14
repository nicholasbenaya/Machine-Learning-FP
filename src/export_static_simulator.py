"""Export trained LightGBM regression + classification pipelines to a compact static JSON bundle.

Enables exact client-side inference (<1e-5 parity with Python LightGBM) for GitHub Pages
without needing a Python backend server.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from web_simulator import ModelRegistry, LEVEL2_CUTOFF  # noqa: E402


def flatten_tree(tree_structure: dict) -> list:
    """Flatten a LightGBM tree dict into compact parallel arrays [feat, thresh, left, right, val]."""
    feat: list[int] = []
    thresh: list[float] = []
    left: list[int] = []
    right: list[int] = []
    val: list[float] = []

    def visit(node: dict) -> int:
        idx = len(feat)
        if "split_index" in node:
            assert node.get("decision_type", "<=") == "<=", f"Unsupported split type: {node.get('decision_type')}"
            feat.append(int(node["split_feature"]))
            thresh.append(float(node["threshold"]))
            left.append(-1)
            right.append(-1)
            val.append(0.0)
            left[idx] = visit(node["left_child"])
            right[idx] = visit(node["right_child"])
        else:
            feat.append(-1)
            thresh.append(0.0)
            left.append(-1)
            right.append(-1)
            val.append(round(float(node["leaf_value"]), 7))
        return idx

    visit(tree_structure)
    return [feat, thresh, left, right, val]


def eval_forest_py(trees: list, x: list[float]) -> float:
    total = 0.0
    for f, t, l, r, v in trees:
        idx = 0
        while f[idx] >= 0:
            idx = l[idx] if x[f[idx]] <= t[idx] else r[idx]
        total += v[idx]
    return total


def export_bundle(out_path: Path) -> dict:
    registry = ModelRegistry()
    init_data = registry.init_payload()
    bundle = {
        "cutoff": LEVEL2_CUTOFF,
        "default_mode": init_data["default_mode"],
        "modes": {},
    }

    control_keys = [
        "cycle", "ST322Q01JA", "ST322Q06JA",
        "ICTRES", "ESCS", "EDUSHORT", "TEACHSUP", "ST255Q01JA", "DISCLIM",
    ]

    for mode, entry in registry.models.items():
        base_row = entry["base_row"]
        reg_pipe = entry["reg"]
        cls_pipe = entry["cls"]

        reg_prep = reg_pipe.named_steps[reg_pipe.steps[0][0]]
        cls_prep = cls_pipe.named_steps[cls_pipe.steps[0][0]]
        reg_est = reg_pipe.named_steps[reg_pipe.steps[-1][0]]
        cls_est = cls_pipe.named_steps[cls_pipe.steps[-1][0]]

        # Numeric/ordinal columns sit at indices 0..k-1 with no scaling (median imputer only).
        num_cols_reg = list(reg_prep.transformers_[0][2])
        num_cols_cls = list(cls_prep.transformers_[0][2])
        assert num_cols_reg == num_cols_cls, "Reg/Cls feature order mismatch"

        base_vec_reg = [float(v) for v in reg_prep.transform(base_row)[0]]
        base_vec_cls = [float(v) for v in cls_prep.transform(base_row)[0]]

        feat_map = {k: num_cols_reg.index(k) for k in control_keys if k in num_cols_reg}

        reg_trees = [flatten_tree(t["tree_structure"]) for t in reg_est.booster_.dump_model()["tree_info"]]
        cls_trees = [flatten_tree(t["tree_structure"]) for t in cls_est.booster_.dump_model()["tree_info"]]

        # Self-check parity against live Python LightGBM across presets + 30 random states
        rng = np.random.default_rng(42)
        test_cases = [
            {},
            {"ICTRES": 1.5},
            {"ST322Q01JA": 1, "ST322Q06JA": 5},
            {"ST322Q01JA": 5, "ST322Q06JA": 1},
            {"ST322Q01JA": 5, "ST322Q06JA": 1, "ESCS": 1.5, "ICTRES": 1.5, "EDUSHORT": -2.0, "ST255Q01JA": 6},
        ]
        for _ in range(30):
            tc = {
                "ST322Q01JA": int(rng.integers(1, 6)),
                "ST322Q06JA": int(rng.integers(1, 6)),
                "ICTRES": round(float(rng.uniform(-3.0, 2.0)), 1),
                "ESCS": round(float(rng.uniform(-3.5, 1.5)), 1),
                "EDUSHORT": round(float(rng.uniform(-2.0, 2.5)), 1),
                "TEACHSUP": round(float(rng.uniform(-2.5, 2.0)), 1),
                "ST255Q01JA": int(rng.integers(1, 7)),
            }
            if mode == "2022":
                tc["DISCLIM"] = round(float(rng.uniform(-2.5, 2.0)), 1)
            else:
                tc["cycle"] = int(rng.choice([2022, 2025]))
            test_cases.append(tc)

        max_score_err = 0.0
        max_risk_err = 0.0
        for tc in test_cases:
            sim = base_row.copy()
            for k, val in tc.items():
                if k in sim.columns:
                    sim.loc[sim.index[0], k] = val
            py_score = float(reg_pipe.predict(sim)[0])
            py_risk = float(cls_pipe.predict_proba(sim)[0, 1]) * 100.0
            xr = list(base_vec_reg)
            xc = list(base_vec_cls)
            for k, val in tc.items():
                if k in feat_map:
                    xr[feat_map[k]] = float(val)
                    xc[feat_map[k]] = float(val)
            js_score = eval_forest_py(reg_trees, xr)
            raw_cls = eval_forest_py(cls_trees, xc)
            js_risk = (1.0 / (1.0 + math.exp(-raw_cls))) * 100.0
            max_score_err = max(max_score_err, abs(js_score - py_score))
            max_risk_err = max(max_risk_err, abs(js_risk - py_risk))

        print(f"[{mode}] verified {len(test_cases)} cases | max_score_err={max_score_err:.8f} | max_risk_err={max_risk_err:.8f}")
        assert max_score_err < 1e-4, f"Score parity failed for {mode}: {max_score_err}"
        assert max_risk_err < 1e-4, f"Risk parity failed for {mode}: {max_risk_err}"

        bundle["modes"][mode] = {
            **entry["meta"],
            "feat_map": feat_map,
            "base_vec_reg": base_vec_reg,
            "base_vec_cls": base_vec_cls,
            "reg_trees": reg_trees,
            "cls_trees": cls_trees,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported static bundle -> {out_path} ({size_kb:.1f} KB)")
    return bundle


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "models.json"
    export_bundle(out)
