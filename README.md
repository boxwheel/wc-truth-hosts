# WC Truth Hosts

Layer 2 experiment lane for the World Cup "Surprising Truths" campaign.

Hypothesis: the famous host-nation boost is mostly a pre-2002 pattern; from
2002-2022 the average host win-rate gap versus the same-tournament field is
near zero.

## Reproduce

Set `KAGGLE_API_TOKEN` in the environment, then run:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/host_era_advantage.py
```

Outputs are written under `artifacts/`:

- `hero_host_edge_faded.png`
- `hero_host_edge_faded.svg`
- `host_era_metrics.csv`
- `host_campaign_gaps.csv`
- `summary.json`

Data source: Kaggle dataset `piterfm/fifa-football-world-cup`, file
`matches_1930_2022.csv`, downloaded via the Kaggle API.
