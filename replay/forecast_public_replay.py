#!/usr/bin/env python3
"""Frozen public replay for the forecasting strand (claim TS-01).

Re-reads the frozen TDo1 forecast and the public development data, and checks
them against the contract recorded in TD1/TD2/TDo1. It estimates nothing:

* the seasonal-naive baseline (no parameters) is recomputed exactly on the three
  frozen TD2 origins and compared with the recorded TD2 values;
* ETS/SARIMA per-origin MAE are re-read from the frozen configuration, and the
  predeclared 5% release rule is re-applied to them;
* the release forecast CSV is checked for hash, dates, columns and interval order.

Writes one JSON result and exits with status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.forecasting import seasonal_naive  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    checks: list[dict] = []

    def check(name: str, passed: bool, detail) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Public data: exact bytes and time contract.
    data = config["dataset"]
    dev_path = ROOT / data["development_csv"]
    fut_path = ROOT / data["future_features_csv"]
    dev_hash, fut_hash = sha256(dev_path), sha256(fut_path)
    check("development_data_sha256", dev_hash == data["development_sha256"], dev_hash)
    check("future_features_sha256", fut_hash == data["future_features_sha256"], fut_hash)

    demand = pd.read_csv(dev_path, parse_dates=["date"])
    dates = demand["date"]
    contiguous = bool((dates.diff().dropna() == pd.Timedelta(days=1)).all())
    check(
        "development_time_contract",
        len(demand) == data["development_rows"]
        and str(dates.iloc[0].date()) == data["first_date"]
        and str(dates.iloc[-1].date()) == data["last_date"]
        and contiguous
        and not dates.duplicated().any()
        and np.isfinite(demand[data["target"]]).all(),
        {"rows": len(demand), "first": str(dates.iloc[0].date()), "last": str(dates.iloc[-1].date()), "contiguous_daily": contiguous},
    )

    # 2. Frozen release artifact.
    release = config["release_artifact"]
    forecast_path = ROOT / release["path"]
    forecast_hash = sha256(forecast_path)
    check("release_forecast_sha256", forecast_hash == release["sha256"], forecast_hash)

    forecast = pd.read_csv(forecast_path)
    future = pd.read_csv(fut_path)
    check("release_columns", list(forecast.columns) == release["columns"], list(forecast.columns))
    check("release_has_no_target_column", data["target"] not in forecast.columns, data["target"])
    check(
        "release_dates_match_public_horizon",
        len(forecast) == release["horizon_days"]
        and forecast["date"].tolist() == future["date"].tolist()
        and forecast["date"].iloc[0] == release["first_date"]
        and forecast["date"].iloc[-1] == release["last_date"],
        {"rows": len(forecast), "first": forecast["date"].iloc[0], "last": forecast["date"].iloc[-1]},
    )
    numeric = forecast[["forecast", "lower_80", "upper_80", "lower_95", "upper_95"]]
    ordered = (
        (forecast.lower_95 <= forecast.lower_80)
        & (forecast.lower_80 <= forecast.forecast)
        & (forecast.forecast <= forecast.upper_80)
        & (forecast.upper_80 <= forecast.upper_95)
    )
    check(
        "release_intervals_finite_and_nested",
        bool(np.isfinite(numeric.to_numpy()).all() and ordered.all()),
        {"nested_rows": int(ordered.sum()), "of": len(forecast)},
    )
    check("release_model_label", set(forecast["model"]) == {release["model"]}, sorted(set(forecast["model"])))

    # 3. Seasonal-naive baseline recomputed on the frozen TD2 origins (no estimation).
    protocol = config["protocol"]
    recorded = config["td2_recorded_mae"]
    values = demand[data["target"]].to_numpy(float)
    horizon, season, tolerance = protocol["horizon"], protocol["season"], protocol["recorded_mae_tolerance"]
    baseline_rows = []
    for origin in protocol["origins"]:
        actual = values[origin : origin + horizon]
        prediction = seasonal_naive(values[:origin], horizon, season)
        mae = float(np.mean(np.abs(actual - prediction)))
        baseline_rows.append(
            {
                "origin": origin,
                "train_end_date": str(dates.iloc[origin - 1].date()),
                "test_window": f"{dates.iloc[origin].date()} -> {dates.iloc[origin + horizon - 1].date()}",
                "seasonal_naive_mae_recomputed": round(mae, 6),
                "seasonal_naive_mae_td2": recorded[origin]["seasonal_naive"],
                "matches_td2": abs(mae - recorded[origin]["seasonal_naive"]) <= tolerance,
            }
        )
    check("seasonal_naive_mae_matches_td2", all(row["matches_td2"] for row in baseline_rows), baseline_rows)

    # 4. Predeclared 5% release rule re-applied to the recorded per-origin MAE.
    models = ["seasonal_naive", "ets", "sarima"]
    per_origin = pd.DataFrame(recorded).T.loc[protocol["origins"], models]
    mean_mae = per_origin.mean()
    best_model = str(mean_mae.idxmin())
    rule = config["release_rule"]
    ratio = float(mean_mae[rule["candidate"]] / mean_mae[best_model])
    decision = "publish_sarima" if ratio <= rule["max_ratio_to_best"] else f"publish_{best_model}"
    check("release_rule_reproduces_tdo1_decision", decision == rule["expected_decision"], {"ratio": round(ratio, 4), "decision": decision})

    winners = per_origin.idxmin(axis=1)
    failure_origins = [
        {
            "origin": int(origin),
            "winner": str(winners[origin]),
            "sarima_mae": float(per_origin.loc[origin, "sarima"]),
            "winner_mae": float(per_origin.loc[origin].min()),
            "test_window": next(row["test_window"] for row in baseline_rows if row["origin"] == origin),
        }
        for origin in per_origin.index
        if winners[origin] != rule["candidate"]
    ]

    passed = all(item["passed"] for item in checks)
    result = {
        "schema_version": 1,
        "strand": "forecasting",
        "claim_id": config["claim_id"],
        "status": "pass" if passed else "fail",
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scope": "public development contract only; the protected 28-day horizon is scored by the instructor receipt",
        "estimation_performed": False,
        "not_recomputed": "ETS/SARIMA MAE and TDo1 interval coverage need model estimation; they are re-read from configs/forecast_replay.yaml",
        "release_artifact": {"path": release["path"], "sha256": forecast_hash, "model": release["model"]},
        "per_origin_mae": {
            int(origin): {model: float(per_origin.loc[origin, model]) for model in models} | {"winner": str(winners[origin])}
            for origin in per_origin.index
        },
        "mean_mae": {model: round(float(mean_mae[model]), 4) for model in models},
        "release_rule": {"candidate": rule["candidate"], "best_mean_mae_model": best_model, "ratio_to_best": round(ratio, 4), "max_ratio": rule["max_ratio_to_best"], "decision": decision, "fallback": rule["fallback"]},
        "failure_periods": failure_origins,
        "tdo1_recorded_intervals": config["tdo1_recorded_intervals"],
        "checks": checks,
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"forecasting replay: {result['status']} ({sum(c['passed'] for c in checks)}/{len(checks)} checks)")
    for item in checks:
        if not item["passed"]:
            print(f"  FAILED {item['check']}: {item['detail']}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
