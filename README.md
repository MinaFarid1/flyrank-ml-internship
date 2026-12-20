# Which pages should an SEO team review first?

**Mina Awad** · FlyRank AI Machine Learning Internship · November 2026

[Read the paper](https://minafarid1.github.io/flyrank-ml-internship/) · [Capstone notebook](work/notebooks/capstone.ipynb) · [Validation notebook](work/notebooks/w06_validation_audit.ipynb)

If an editor can review 50 pages a month, is it worth training a model to choose them? I compared three models with a simple rule for finding pages where Google Search impressions had fallen and were likely to stay low.

**I’d start with the rule.** Take pages with at least 500 impressions in the last 30 days. Compare impressions in the first 15 days with the last 15, then review the largest percentage drops first.

## Key findings

A page counted as a decline if its impressions fell by more than 20% from one 30-day period to the next. I split clients into training and test groups 20 different ways. For each split, I counted the declines in each method’s four monthly lists.

With a minimum of 100 impressions, XGBoost found a median of **6 more declines** than the simple ranking. When I raised the minimum to 500 for both methods, the median gap fell to **0.5**.

Here’s how the models compared with the rule at the 500-impression minimum. A win means the model found more declines than the rule across the four lists for that split.

| Model | Wins | Ties | Losses | Median difference in declines |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 10 | 3 | 7 | +0.5 |
| Random Forest | 6 | 2 | 12 | −1.5 |
| Logistic Regression | 2 | 2 | 16 | −27.5 |

[See all comparisons in Table 7 of the paper](https://minafarid1.github.io/flyrank-ml-internship/#split-table)

## Methodology

I used Google Search Console metrics from a table of 78.8 million daily records in FlyRank’s [gated dataset](https://huggingface.co/datasets/FlyRank/internship-warehouse). The five inputs were impressions, clicks, click-through rate, average position and the percentage change in impressions between the two 15-day periods.

For each split, I trained the models once and tested them on four later periods with nine clients held out of training. April’s results helped me develop the rule, leaving May and June as the two later checks. All tests used historical data.

![Training ended in February 2026. The four evaluation periods cover March through June. April outcomes informed the rule.](docs/figures/fig2_study_design.png)

## Limitations

Most of the selected pages had already experienced substantial drops in impressions. The evaluation primarily measured [whether those declines persisted](https://minafarid1.github.io/flyrank-ml-internship/#label-check).

Results also varied across clients. In one evaluation period, all 50 pages selected by the rule belonged to a single client. The overall score can hide how unevenly the recommendations are distributed across clients.

The study did not evaluate whether editing the selected pages would improve their performance.

## Code and notebooks

- **Preparing the data** · [Page summaries](work/scripts/data_helpers.py) · [Leakage checks](work/notebooks/w03_feature_leakage_check.ipynb)
- **Comparing methods** · [Signal audit](work/notebooks/w04_signal_audit.ipynb) · [Baseline](work/notebooks/w04_baseline_score.ipynb) · [Model comparison](work/notebooks/w05_model.ipynb)
- **Using the results** · [Editorial playbook](work/notebooks/w07_action_playbook.ipynb) · [Results behind the paper](work/outputs/capstone_paper_numbers.json)

## Reproducibility

You can rebuild the five figures and summary tables from the [saved metrics](work/outputs/) without warehouse access. Run these commands from the repository root in a Python 3.12 environment, then run all cells in the notebook.

```bash
python -m pip install -r work/requirements.txt jupyterlab
jupyter lab work/notebooks/capstone.ipynb
```

Retraining the models requires access to FlyRank’s warehouse. See the [setup instructions and notebook order](https://minafarid1.github.io/flyrank-ml-internship/#reproducibility) and [FlyRank’s data use rules](DATA_USE.md).

## Acknowledgments

FlyRank provided the data, assignment templates and [reference pipeline](scripts/). The [original starter README](STARTER_README.md) covers that sample project. My [analysis](work/) and [capstone paper](docs/index.html) use the larger warehouse release.
