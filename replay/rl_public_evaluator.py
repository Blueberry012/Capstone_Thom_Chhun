#!/usr/bin/env python3
"""Frozen public evaluator for the reinforcement-learning strand (claim RL-01).

Loads the frozen TD4 Q-table (no pickle), checks its hash and shape, and
evaluates it greedily, with no learning update, next to the random and reorder
comparators on the TDo2 public safety episodes. Per-episode cost and fill rate
must reproduce the values recorded in TDo2; the predeclared release rule is then
re-applied. Public episodes are provisional evidence: the instructor's hidden
batch receipt remains the release evidence.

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
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.evaluation import mean_ci95  # noqa: E402
from shared.rl import evaluate_policies, q_table_policy, random_policy, reorder_policy  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--q-table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    checks: list[dict] = []

    def check(name: str, passed: bool, detail) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Frozen policy artifact.
    artifact = config["policy_artifact"]
    q_path = ROOT / args.q_table
    check("q_table_path_matches_config", args.q_table.as_posix() == artifact["path"], args.q_table.as_posix())
    q_hash = sha256(q_path)
    check("q_table_sha256", q_hash == artifact["sha256"], q_hash)
    q_table = np.load(q_path, allow_pickle=False)
    check("q_table_shape_and_finite", list(q_table.shape) == artifact["shape"] and bool(np.isfinite(q_table).all()), list(q_table.shape))

    # 2. Same public episodes for all three policies (greedy, no learning).
    protocol = config["protocol"]
    seeds = [seed + protocol["seed_offset"] for seed in protocol["public_seeds"]]
    policies = {"random": random_policy, "reorder": reorder_policy, "q_learning": q_table_policy(q_table)}
    episodes = evaluate_policies({name: policies[name] for name in protocol["policies"]}, seeds=seeds)
    check("episode_grid_complete", len(episodes) == len(seeds) * len(protocol["policies"]), len(episodes))

    # 3. Reproduce the TDo2 per-episode record.
    recorded = config["tdo2_recorded_episodes"]
    mismatches = []
    for row in episodes.itertuples():
        expected = recorded[row.policy][row.seed]
        if abs(row.episode_cost - expected["cost"]) > protocol["comparison_tolerance"] or abs(row.mean_fill_rate - expected["fill"]) > config["recorded_fill_tolerance"]:
            mismatches.append({"policy": row.policy, "seed": int(row.seed), "cost": row.episode_cost, "fill": row.mean_fill_rate, "recorded": expected})
    check("episodes_match_tdo2_record", not mismatches, mismatches or f"{len(episodes)} episodes identical to TDo2")

    # 4. Aggregate with 95% Student-t intervals (episodes are the sampling units).
    aggregate = {}
    for policy, group in episodes.groupby("policy", sort=False):
        cost, fill = mean_ci95(group.episode_cost), mean_ci95(group.mean_fill_rate)
        aggregate[policy] = {
            "n_episodes": int(len(group)),
            "mean_cost": round(cost[0], 4), "cost_ci95": [round(cost[1], 4), round(cost[2], 4)],
            "cost_std": round(float(group.episode_cost.std(ddof=1)), 4),
            "mean_fill": round(fill[0], 4), "fill_ci95": [round(fill[1], 4), round(fill[2], 4)],
            "min_episode_fill": round(float(group.mean_fill_rate.min()), 4),
            "mean_unmet_demand": round(float(group.unmet_demand.mean()), 4),
            "mean_stock": round(float(group.mean_stock.mean()), 4),
        }
    paired = episodes.pivot(index="seed", columns="policy", values="episode_cost")
    paired_difference = (paired["q_learning"] - paired["reorder"]).round(4)

    # 5. Predeclared release rule (public replay: provisional only).
    rule = config["release_rule"]
    q, r = aggregate["q_learning"], aggregate["reorder"]
    ratio = q["mean_cost"] / r["mean_cost"]
    service_ok = q["mean_fill"] >= rule["fill_floor"]
    cost_ok = ratio <= rule["max_cost_ratio_vs_reorder"]
    if not service_ok:
        decision = "reject: service floor failed (keep reorder)"
    elif not cost_ok:
        decision = "reject: cost above 105% of reorder (keep reorder)"
    elif q["mean_cost"] < r["mean_cost"]:
        decision = "accept q_learning (empirical rule, not statistical superiority)"
    else:
        decision = "hold: no cost improvement (keep reorder)"

    passed = all(item["passed"] for item in checks)
    result = {
        "schema_version": 1,
        "strand": "reinforcement_learning",
        "claim_id": config["claim_id"],
        "status": "pass" if passed else "fail",
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scope": "public safety episodes only; the instructor hidden-batch receipt is the release evidence",
        "learning_performed": False,
        "policy_artifact": {"path": artifact["path"], "sha256": q_hash, "shape": list(q_table.shape)},
        "environment": config["environment"],
        "public_seeds": seeds,
        "aggregate": aggregate,
        "paired_cost_difference_q_minus_reorder": {int(seed): float(value) for seed, value in paired_difference.items()},
        "q_learning_cheaper_episodes": int((paired_difference < 0).sum()),
        "release_rule": {
            "fill_floor": rule["fill_floor"], "q_mean_fill": q["mean_fill"], "service_ok": bool(service_ok),
            "cost_ratio_vs_reorder": round(ratio, 4), "max_ratio": rule["max_cost_ratio_vs_reorder"], "cost_ok": bool(cost_ok),
            "public_decision": decision, "provisional": rule["public_replay_is_provisional"], "fallback": rule["fallback"],
        },
        "episodes": episodes.round(6).to_dict(orient="records"),
        "checks": checks,
    }
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"reinforcement-learning replay: {result['status']} ({sum(c['passed'] for c in checks)}/{len(checks)} checks)")
    for item in checks:
        if not item["passed"]:
            print(f"  FAILED {item['check']}: {item['detail']}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
