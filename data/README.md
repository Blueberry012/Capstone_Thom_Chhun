# Data and environment provenance

Complete both rows. Each declared replay input must match a `data_inputs` path
in `configs/replay.yaml`; the success receipt binds its SHA256.

| Strand | Dataset/environment ID | Version or SHA256 | Declared replay input(s) | Access/licence | Unit and target/reward | Evaluation boundary | Known limitation |
|---|---|---|---|---|---|---|---|
| forecasting | `daily_demand:esilv_advanced_ml_daily_demand_v1` | development CSV `b275d65b07f447957dd01b2b2e5c0b23a7d96d9ee791b2edacfd4bfcab6e4765`; future features `7ccbb7c0b3b9baae9186dfe420bed5fb1626fd87833fc7cc39cc489df9aa0708` (`shared/datasets/PUBLIC_RELEASE_MANIFEST.yaml`) | `shared/datasets/daily_demand_development.csv`, `shared/datasets/daily_demand_future_features.csv`, `artifacts/final_forecast.csv` | synthetic course data | daily demand | frozen rolling origins and public replay window | synthetic series; one protected 28-day horizon |
| reinforcement_learning | `InventoryControlEnv:course_shared_code` | `shared/inventory_env.py` `c8855fee79739cf14df1b610c60d7527785deedd25c2f40c1dfac8ac8cc91256` | `shared/inventory_env.py`, `artifacts/q_table.npy` | synthetic course environment | inventory cost and fill rate | frozen policy on independent public seeds | discrete simplified dynamics |

Do not copy protected demand targets, controlled RL seeds, private episode rows,
personal data or restricted datasets. If approved data remains external, commit
and hash the course-issued manifest used by the replay.
