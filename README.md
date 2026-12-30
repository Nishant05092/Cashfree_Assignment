# Bank Application Fraud Detection – Cashfree Onboarding Risk Prototype

A machine-learning prototype that ranks incoming applications by fraud risk and helps a risk team prioritise a limited number of manual reviews. The project uses the **Bank Account Fraud (BAF) Base dataset** as a proxy for an application-onboarding use case.

> **Project status:** Logistic Regression baseline evaluated. The handwritten rule comparison and validation-derived fixed threshold are still pending. This is a research/portfolio prototype, not a production fraud decision system.

## 1. Project objective

The goal is to identify potentially fraudulent applications early enough for a risk team to review them. The model predicts `fraud_bool`:

- `1` – fraudulent application
- `0` – legitimate application

The business constraint used in this experiment is a **5% manual-review capacity**. Rather than relying on the default 0.5 classification threshold, applications are ranked by model score and the highest-risk 5% are selected for review.

The model is intended to support review prioritisation. A fraud flag is not proof of fraud, and a case sent for review is not automatically prevented.

## 2. Why this dataset?

The BAF dataset is a more relevant proxy for application-onboarding fraud than a conventional credit-card transaction dataset because each row represents a **bank account opening application**, rather than an individual transaction. The dataset suite was introduced in the NeurIPS 2022 paper *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation*. It was generated using tabular data-generation techniques from an anonymised real-world bank-account-opening fraud dataset, with privacy preservation in mind.

It is useful for this exercise because it has:

| Cashfree-style onboarding risk problem | BAF dataset characteristic |
|---|---|
| Review new merchant applications | Each record represents an account-opening application |
| Identify potentially fraudulent applicants | Binary fraud label (`fraud_bool`) |
| Fraud is relatively rare | Approximately 1.1% fraud in the dataset used here |
| Score applications using application-time signals | Applicant, contact, device and behavioural attributes |
| Test performance as behaviour changes | Eight monthly cohorts (`month` 0–7) |
| Work within limited review capacity | A top-5% review policy can be simulated |

**Important limitation:** BAF is not Cashfree data and bank-account onboarding is not identical to merchant onboarding. Results should be interpreted as a prototype on a related public benchmark, not as an estimate of Cashfree's real-world fraud rate or expected production performance.

Dataset and paper references:

- [NeurIPS paper – Turning the Tables (2022)](https://papers.neurips.cc/paper_files/paper/2022/hash/d9696563856bd350e4e7ac5e5812f23c-Abstract-Datasets_and_Benchmarks.html)
- [Official Feedzai BAF repository and dataset documentation](https://github.com/feedzai/bank-account-fraud)
- [BAF dataset on Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)

## 3. Dataset overview before modelling

The Base dataset used in this experiment contains **1,000,000 rows and 32 original columns**. The target is `fraud_bool` and `month` identifies the monthly cohort.

| Target class | Applications | Share |
|---|---:|---:|
| Legitimate (`0`) | 988,971 | 98.8971% |
| Fraudulent (`1`) | 11,029 | 1.1029% |
| **Total** | **1,000,000** | **100%** |

This is a highly imbalanced classification problem. A model that predicts every application as legitimate would achieve about 98.9% accuracy while detecting no fraud. For this reason, accuracy is not used as the main selection metric.

### Feature groups

The original data contains applicant information, contact and identity-related attributes, device information, application attributes, and behavioural or aggregated signals. Some fields may be available only after an application has been processed or may contain information whose timing needs to be verified. Feature availability at the actual decision point is therefore a key data-quality question.

## 4. Data cleaning and preprocessing

The following steps were used to prepare the modelling data:

1. **Target and schema checks:** Confirmed `fraud_bool` as the target and inspected the original feature set, data types, missing values and class distribution.
2. **Potential leakage / timing review:** Conservatively excluded the following 13 fields from this baseline:

   `device_fraud_count`, `proposed_credit_limit`, `credit_risk_score`, `session_length_in_minutes`, `keep_alive_session`, `days_since_request`, `bank_branch_count_8w`, `velocity_6h`, `velocity_24h`, `velocity_4w`, `zip_count_4w`, `device_distinct_emails_8w`, `date_of_birth_distinct_emails_4w`.

   These were removed because their availability at the exact application decision time was not established or they could be vulnerable to leakage. This is a conservative modelling choice, **not proof that every excluded field is invalid**. A production review should validate each field against event timestamps and the application decision workflow.
3. **Sentinel values:** Investigated negative sentinel values such as `-1` in count/month fields. Where a value was confirmed to mean unavailable or missing, it was treated as missing and a missingness indicator was retained where appropriate. The meaning of each sentinel should be checked against the dataset documentation before reusing the pipeline.
4. **Categorical encoding:** Applied one-hot encoding to `payment_type`, `employment_status`, `housing_status`, `source` and `device_os`.
5. **Numerical transformations:** Used Yeo-Johnson transformation for selected skewed numerical fields (including `intended_balcon_amount` and address-month count fields) and standardisation for selected continuous features such as `income`, `name_email_similarity`, `customer_age` and `bank_months_count`.
6. **Missing-value handling:** Used an imputer fitted on training data and applied the same fitted imputer to validation and test data. Missing target labels were not imputed; rows with invalid target labels must be excluded from evaluation while keeping features and labels aligned.

For a fully leakage-safe production pipeline, categorical encoders, imputers and numerical transformers should all be fitted on the training period only and then applied unchanged to validation and test periods. In the exploratory workflow, one-hot encoding was initially performed before splitting; this can expose the encoder to categories from later months. It should be moved into a scikit-learn `Pipeline` / `ColumnTransformer` for a stricter final experiment.

## 5. Train, validation and test strategy

A chronological split was used to better reflect scoring future applications with past data:

| Split | Month values | Purpose |
|---|---|---|
| Training | 0–5 | Fit preprocessing and Logistic Regression |
| Validation | 6 | Compare models and select the operating threshold |
| Test | 7 | Final retrospective evaluation |

The exported test split used for the reported results contains **96,843 applications**, including **1,428 fraud cases** (1.475% prevalence). The validation split contains **35,722 applications**, including **500 fraud cases**.

A temporal split is preferable to a random split for this use case because it tests performance on a later cohort. It does not, by itself, guarantee that all feature-timing or leakage problems have been removed.

## 6. Baseline model: Logistic Regression

A class-weighted Logistic Regression classifier was used as the first baseline:

```python
from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    solver="lbfgs",
    random_state=42
)

lr_model.fit(X_train, y_train)

# Fraud risk scores (probability for class 1)
val_scores = lr_model.predict_proba(X_val)[:, 1]
test_scores = lr_model.predict_proba(X_test)[:, 1]
```

`class_weight="balanced"` gives additional weight to the rare fraud class during training. The model is used as a **ranking baseline**: its score is used to order applications from higher to lower predicted fraud risk.

The selected model is Logistic **Regression**, not ordinary Linear Regression. Logistic Regression is designed for binary classification.

## 7. Evaluation metrics

The evaluation focuses on metrics that reflect the operational review process:

- **Recall@5%:** Share of all fraud cases included in the top 5% review queue.
- **Precision@5%:** Share of reviewed applications that are actually fraudulent.
- **Auto-approval fraud rate:** Fraud cases among applications not selected for review, divided by all auto-approved applications.
- **Average Precision (AP):** Summary of the precision-recall ranking performance; useful for imbalanced classification.
- **ROC-AUC:** Measures ranking discrimination across score thresholds; useful as a secondary metric.
- **Lift@5%:** Precision in the review queue divided by the overall fraud prevalence.
- **Confusion matrix:** Counts of fraud and legitimate applications sent to review or auto-approved.

### Validation results at the default 0.5 classification threshold

These results are included as a diagnostic only. The 0.5 threshold is **not** the chosen business operating point.

| Metric | Validation result |
|---|---:|
| ROC-AUC | 0.8770 |
| Average Precision | 0.1253 |
| Fraud precision | 0.05 (approximately 5%) |
| Fraud recall | 0.82 (approximately 82%) |
| Fraud F1-score | 0.09 |
| Accuracy | 0.77 |

Confusion matrix at threshold 0.5 (rows = actual class `[legitimate, fraud]`; columns = predicted class `[legitimate, fraud]`):

```text
                  Predicted legitimate   Predicted fraud
Actual legitimate          27,181              8,041
Actual fraud                   89                411
```

The high recall at 0.5 comes with many legitimate applications being flagged. It should not be confused with Recall@5%, which is evaluated under a fixed reviewer-capacity constraint.

### Test results at 5% review capacity

Applications were ranked by `test_scores`; exactly `int(0.05 * number_of_test_applications)` highest-scoring rows were selected for review. This produced a review queue of 4,842 applications.

| Business metric | Test result |
|---|---:|
| Applications | 96,843 |
| Actual fraud cases | 1,428 |
| Review capacity | 5.00% |
| Applications sent for review | 4,842 |
| Fraud cases sent for review (TP) | 655 |
| Legitimate applications sent for review (FP) | 4,187 |
| Fraud cases not reviewed (FN) | 773 |
| Legitimate applications auto-approved (TN) | 91,228 |
| **Recall@5%** | **45.87%** |
| **Precision@5%** | **13.53%** |
| **Auto-approval fraud rate** | **0.84%** |
| **Lift@5%** | **9.17×** |
| Average Precision | 0.1534 |
| ROC-AUC | 0.8744 |

Confusion matrix at 5% review capacity (rows = actual class `[legitimate, fraud]`; columns = decision `[auto-approve, review]`):

```text
                  Auto-approve   Send to review
Actual legitimate      91,228          4,187
Actual fraud              773            655
```

**Interpretation:** The model sends 5% of applications to manual review and captures 655 of the 1,428 fraud cases (45.87%). Reviewed applications are approximately 9.17 times as fraud-concentrated as a random selection. However, 4,187 legitimate applications also enter the review queue, and 773 fraud cases remain in the auto-approved group.

For context, random selection at the test-set fraud prevalence (1.475%) would be expected to capture around 71 fraud cases in a 4,842-application review queue. The model captured 655 in this retrospective test.

## 8. Threshold policy

Two policies should be distinguished:

### Capacity-based ranking

For a known batch, rank applications by score and select the top 5%. This directly respects the review budget. The reported test result uses this policy. The score cutoff observed on this test batch was approximately `0.81947`, but it was calculated from the test scores and is reported only as a retrospective descriptive value. It must **not** be presented as a threshold selected before testing.

### Fixed score threshold

For real-time decisions, select a score threshold using validation data, freeze it, and apply it unchanged to test or future data. This fixed-threshold evaluation has **not yet been completed**. Review volume may move above or below 5% if the incoming population or score distribution changes.

The model-selection rule for the next experiment should be **validation Recall@5%**, with precision, auto-approval fraud rate, AP and reviewer workload considered alongside it. The test set should remain untouched until model and threshold selection are complete.

## 9. Handwritten business rule (pending)

A simple analyst-proposed rule is:

> Flag an application when `name_email_similarity < 0.10`.

The hypothesis is that very low similarity between the applicant's name and email address may indicate inconsistent or fabricated applicant information. The cutoff should be fixed before examining test outcomes.

This rule has **not yet been evaluated** in the current results. It must be applied to the original, unscaled `name_email_similarity` field, not to its standardised or transformed version. The raw test feature must be aligned row-for-row with `y_test`.

The next comparison should include:

1. **Rule only:** all applications satisfying the rule are flagged; report the actual review volume and fraud metrics.
2. **Model only:** top 5% by Logistic Regression score.
3. **Rule + model:** prioritise rule-positive cases, then use model score to fill the remaining review slots; if rule-positive cases exceed 5%, rank those cases by model score.

The rule should not become a mandatory review condition unless it improves fraud capture or another agreed risk outcome without consuming disproportionate capacity.

## 10. Limitations and items not yet trusted

- **Synthetic data:** The dataset is privacy-preserving synthetic data derived from anonymised real data. Its patterns may not fully reproduce live merchant-onboarding behaviour.
- **Use-case mismatch:** Bank account opening is a proxy for merchant onboarding, not an exact match to Cashfree's application process.
- **Feature timing:** The project conservatively removed 13 potentially problematic fields, but the timing and lineage of every retained field still need verification. Association with fraud does not establish that a feature is valid at decision time.
- **Temporal variation:** Only eight monthly cohorts are available. Fraud prevalence and attacker behaviour can change further in production.
- **Fairness:** The BAF benchmark was designed to support fairness analysis, but subgroup performance and disparate error rates have not yet been evaluated in this experiment.
- **Review outcomes:** A flagged case is not necessarily confirmed fraud. Reviewer effectiveness, false-decline cost, fraud loss amount and customer friction are not available in the current evaluation.
- **Probability calibration:** Class weighting can affect probability calibration. Current scores are used for ranking; calibration has not been assessed.
- **Preprocessing leakage:** The exploratory one-hot encoding was initially performed before the temporal split. Refit all encoders and transformers on training data only for the final pipeline.
- **Model comparison:** Logistic Regression is the baseline currently reported. Random Forest, gradient-boosted models and other alternatives have not yet been compared on the same validation protocol.

## 11. Recommended next steps

1. Rebuild preprocessing as a single train-fitted `ColumnTransformer` / `Pipeline`, including one-hot encoding and imputation.
2. Select a fixed threshold on validation data and measure its review rate and fraud capture on the untouched test set.
3. Complete the `< 0.10` raw-feature rule evaluation and compare rule-only, model-only and hybrid review strategies at the same capacity.
4. Train at least one nonlinear model (for example, Random Forest or gradient-boosted trees) and compare models using validation Recall@5% and AP.
5. Check calibration, month-wise performance and fairness metrics before considering any operational use.
6. If real deployment is considered, validate the model on representative, permissioned merchant-onboarding data and agree business costs with the risk team.

## 12. Reproducing the experiment

### Environment

Python 3.10+ is recommended. Install the core packages:

```bash
pip install numpy pandas scikit-learn matplotlib jupyter pyarrow
```

### Data preparation

1. Download the BAF Base variant from the [dataset source](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022).
2. Keep the raw dataset outside version control if required by the dataset licence or repository policy.
3. Run the notebook steps for data inspection, leakage review, encoding, transformation and chronological splitting.
4. Export the processed splits as `fraud_train.csv`, `fraud_validation.csv` and `fraud_test.csv` if using the two-notebook workflow described in this project.

### Load processed splits

```python
import pandas as pd

train_df = pd.read_csv("fraud_train.csv")
val_df = pd.read_csv("fraud_validation.csv")
test_df = pd.read_csv("fraud_test.csv")

target = "fraud_bool"
X_train = train_df.drop(columns=[target, "month"], errors="ignore")
y_train = train_df[target]

X_val = val_df.drop(columns=[target, "month"], errors="ignore")
y_val = val_df[target]

X_test = test_df.drop(columns=[target, "month"], errors="ignore")
y_test = test_df[target]
```

If the CSVs already contain transformed features, **do not fit another scaler or encoder** on them. Check for missing target labels and feature NaNs before training. Fit any additional imputer on `X_train` only, then use the same fitted imputer to transform validation and test data. Never impute `fraud_bool`.

### Train and score the baseline

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    solver="lbfgs",
    random_state=42
)

lr_model.fit(X_train, y_train)
val_scores = lr_model.predict_proba(X_val)[:, 1]
test_scores = lr_model.predict_proba(X_test)[:, 1]

print("Validation ROC-AUC:", roc_auc_score(y_val, val_scores))
print("Validation AP:", average_precision_score(y_val, val_scores))
print("Test ROC-AUC:", roc_auc_score(y_test, test_scores))
print("Test AP:", average_precision_score(y_test, test_scores))
```

Use the business-metric function from the analysis notebook to calculate top-5% review results. Ensure that test metrics are computed only after model selection and threshold policy are finalised.

## 13. Suggested repository structure

The following is a suggested layout; adapt it to the files actually present in your repository.

```text
project/
├── README.md
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing_and_split.ipynb
│   └── 03_model_training_and_evaluation.ipynb
├── data/
│   ├── raw/                 # downloaded dataset; do not commit large/raw data
│   └── processed/           # train/validation/test CSVs; generally do not commit
├── reports/
│   └── Cashfree_Fraud_Risk_Report_Simple.pdf
└── requirements.txt
```

## 14. Citation

If you use the BAF dataset, cite the original work:

```bibtex
@article{jesusTurningTablesBiased2022,
  title   = {Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation},
  author  = {Jesus, Sérgio and Pombal, José and Alves, Duarte and Cruz, André and Saleiro, Pedro and Ribeiro, Rita P. and Gama, João and Bizarro, Pedro},
  journal = {Advances in Neural Information Processing Systems},
  year    = {2022}
}
```

---

**Disclaimer:** This project is for educational and experimental purposes. It does not make or recommend real financial decisions, and it has not been validated for production use.
