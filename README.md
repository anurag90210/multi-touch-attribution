# Multi-touch attribution, checked against the truth

**Which marketing channels actually bring in orders?** This project builds 11 attribution models from raw event data, then does something a real business can't: it checks each one against the known true effect of every channel.

The data is simulated for a fictional online brand, Velora: 30,000 people, 540,000 ad events and $88.6k of media spend over 90 days. Because it is a simulation, any channel can be switched off and the orders that disappear can be counted.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anurag90210/multi-touch-attribution/blob/main/MTA_walkthrough.ipynb)

![Orders credited per channel by each model, compared with the true effect](images/models_vs_truth.png)

## Key findings

- **Attribution models reward channels that are present, not channels that persuade.** Brand search truly added about 12 orders. The 11 models credited it with 380 to 780, because people search for a brand once they have already decided to buy.
- **Ad platforms over-claim.** Added together, their claims came to 2,860 orders. Only 2,453 completed orders existed.
- **Experiments fix much of this.** Calibrating the model with lift tests (hiding ads from a random group) cut total error to 316 orders, from 990 for the best uncalibrated model.
- **The budget call changes.** Brand search looks profitable in the model, with a return on ad spend (ROAS) of 3.64. Its calibrated return is 0.18, against a break-even of 1.67. Brand search and Meta retargeting take 32% of spend, and both fall below break-even even at the top of their test's 95% interval.

![Total error of each method](images/error_by_method.png)

## Recommendations for Velora

| Channel | Spend | Model ROAS | Incremental ROAS | Recommendation |
| --- | ---: | ---: | ---: | --- |
| YouTube | $12,775 | 1.98 | 2.49 | Scale up in steps, re-test |
| Meta prospecting | $13,642 | 2.72 | 2.02 | Hold, too close to call |
| Meta retargeting | $11,128 | 0.72 | 0.00 | Cut back, watch total orders |
| Brand search | $17,270 | 3.64 | 0.18 | Cut back, watch total orders |
| Generic search, display, affiliate, email | $33,797 | 0.92 to 4.56 | not tested | Run a lift test before moving budget |

*Incremental ROAS* counts only orders that would not have happened without the channel. Break-even is 1 ÷ an assumed 60% gross margin.

## How it works

```mermaid
flowchart LR
    A[Raw events, orders, spend] --> B[Clean: duplicates, bots, consent]
    B --> C[Join devices into people]
    C --> D[Build journeys]
    D --> E[11 attribution models]
    E --> F[Calibrate with lift tests]
    F --> G[Scorecard and recommendations]
    G --> H[Score against the truth]
```

| Type | Models | Idea |
| --- | --- | --- |
| Rules | First touch, last touch, last non-direct, linear, time decay, position-based | Someone picks how credit is split |
| Markov chain | First and second order | Remove a channel from the journey map and see how far the chance of an order falls |
| Shapley value | Full and simplified | A channel's average contribution across all combinations of channels |
| Counterfactual | Logistic regression on fading ad exposure | Predict each order with and without the channel. Based on the published idea behind Google's data-driven attribution, whose exact model is private |

The analysis also covers what each ad platform would claim under simplified attribution windows, and how much the results move when the lookback window changes.

## Run it

```bash
git clone https://github.com/anurag90210/multi-touch-attribution.git
cd multi-touch-attribution
pip install -r requirements.txt
python run_analysis.py      # creates the dataset on first run, then the report and charts
python -m pytest            # checks the models on small journeys with known answers
```

| File | What it is |
| --- | --- |
| [`MTA_walkthrough.ipynb`](MTA_walkthrough.ipynb) | The full analysis, step by step, with results |
| [`mta.py`](mta.py) | Cleaning, journeys, attribution models and calibration |
| [`run_analysis.py`](run_analysis.py) | Runs everything and writes the report |
| [`generate_data.py`](generate_data.py) | The customer simulation |
| [`charts.py`](charts.py) | The charts above |
| [`tests/`](tests) | Tests on journeys small enough to check by hand |
| [`data/`](data) | Input files. `touchpoints.csv` (46 MB) is created on first run |
| [`outputs/`](outputs) | [Excel report](outputs/attribution_report.xlsx) and [each model scored against the truth](outputs/method_vs_truth.csv) |

## Limitations

- **This is one simulated brand.** Which model came closest depends on how the simulation was built, so the ranking may not hold elsewhere. Spend is scaled to fit, so its costs are not benchmarks.
- **Calibration only helps where there is a test.** Untested channels use the tested channels' average multiplier. That moved generic search further from the truth (62 orders, against a true 193).
- **The data is richer than most businesses have.** Ad platforms rarely share who saw an ad, so real models lean on clicks and tend to undervalue channels like YouTube.
- **ROAS here is an average.** It does not say what the next dollar would return.

**Built with** Python, pandas, NumPy, scikit-learn, Matplotlib. Released under the [MIT License](LICENSE).
