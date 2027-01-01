# Circular economy adoption and readiness

How ready is a business to adopt circular practices, and how well do survey answers predict reported adoption? This project treats those as two separate questions.

[Scoring](ce_ml_project/src/ce_index.py) · [Survey cleaning](ce_ml_project/src/process_survey.py) · [Baseline models](ce_ml_project/src/train_models.py) · [Pipeline](ce_ml_project/src/pipeline.py)

| Task | Inputs | Output |
| --- | --- | --- |
| Describe readiness | Available answers from eight survey domains | Score from 0 to 1, coverage and a readiness band |
| Predict adoption | Survey indicators and a separate adoption response | Held-out classification metrics for three models |

## Run without survey data

The demo generates 90 fictional responses with a fixed seed. It runs offline after the dependencies are installed. Use Python 3.12 on Linux or WSL.

```bash
git clone https://github.com/atpavanv/eipr.git
cd eipr
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-core.txt
python -m unittest discover -s ce_ml_project/src -v
python -m ce_ml_project.src.pipeline --demo --out outputs/demo
```

Open `outputs/demo/models/model_results_summary.csv` to compare logistic regression, a decision tree and a random forest. For class-level recall and precision, open `out_of_fold_report.csv` in the same directory. The synthetic results illustrate the pipeline only. They cannot establish which factors drive adoption in the population.

## How readiness is calculated

A 1–5 answer becomes `(answer − 1) / 4`. The score is the weighted average over answered domains. Coverage is the fraction of total weight represented by those answers.

| Domain | Weight |
| --- | ---: |
| Innovation capability, access to funding | 15% each |
| Sustainability knowledge, digital maturity, resource availability, government incentives, circular integration | 12% each |
| Customer demand | 10% |

For example, a 5 for innovation and a 3 for funding give a score of **0.75** with **30% coverage** if all other answers are missing. The readiness band is high, but the low coverage matters. A fully unanswered row keeps its score and band blank.

The cutoffs are low below 0.40, moderate from 0.40 to below 0.70, and high from 0.70 onward. Weights and cutoffs are modelling assumptions. The fixed scale allows a single row to be scored without a reference cohort. Earlier exports used different normalization, so regenerate scores before comparing runs.

## Use a local CSV

For a survey without an independent adoption response, calculate descriptive scores only.

```bash
python -m ce_ml_project.src.pipeline --survey data/raw/survey.csv --score-only --out outputs/scored
```

For labelled data, name the adoption column explicitly. Replace `Adoption response` with the actual question header.

```bash
python -m ce_ml_project.src.pipeline --survey data/raw/survey.csv --target-column "Adoption response" --out outputs/labelled
```

- The question mapping in [process_survey.py](ce_ml_project/src/process_survey.py) accepts known survey headers with differences in case and whitespace.
- The target can use `Low Adoption`, `Moderate Adoption`, `High Adoption` or a 1–5 rating. The endpoints 1 and 5 map to low and high. Ratings 2–4 map to moderate.
- If no target column is supplied, the cleaner checks for `CE_adoption_class` and then a single readiness question with explicit anchors. Review the cleaned labels before treating a readiness response as a proxy for adoption.
- Missing or unknown labels stay blank. Training excludes those rows. Use separate output directories for separate runs.

## How the baseline is evaluated

The classifier receives only named survey indicators. It excludes the selected target, derived readiness columns, identifiers and demographic codes. The smallest class determines the number of stratified folds, up to five. At least two classes with two labelled rows each are required.

Each fold fits median imputation on its training portion. Class metrics use out-of-fold predictions. Final pipelines are then refitted on all labelled rows for local reuse. Feature importance describes the fitted forest and does not demonstrate causation.

## Scope and reproducibility

The commands above exercise the baseline path. The earlier full training, SHAP and Flask experiments under `ce_ml_project/src` use separate dependencies and artifacts. Their historical evaluation results are outside this baseline. The optional `--fetch-wb` path requires additional packages from [the full dependency list](ce_ml_project/requirements.txt).

Keep respondent data and model artifacts local. The ignore rules cover new exports and outputs. Existing tracked files remain in Git history. Use the synthetic demo for examples and automated tests.
