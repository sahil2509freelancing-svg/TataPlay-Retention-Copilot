# Tata Play Subscriber Retention & Support Copilot

## Overview

The Tata Play Subscriber Retention & Support Copilot is an end-to-end machine learning and support automation project built using synthetic subscriber, recharge, and customer support data.

The project combines data engineering, churn prediction, customer segmentation, revenue-at-risk analysis, ticket classification, structured information extraction, Retrieval-Augmented Generation (RAG), and automated retention brief generation.

The application is designed to help a fictional subscription television provider identify subscribers at risk of churning, understand customer support issues, retrieve relevant company policies, and recommend retention actions.

**Important:** All subscriber data, recharge records, policies, plans, and prices in this project are synthetic and created for educational purposes. They do not represent actual Tata Play customer data, policies, or commercial offers.

### Project structure

```text
TataPlay-Retention-Copilot/
│
├── data/
│   ├── raw/
│   ├── clean/
│   ├── policies/
│   └── tataplay.db
│
├── outputs/
│   ├── churn_model.joblib
│   ├── test_scores.csv
│   ├── segments.csv
│   ├── retention_priority.csv
│   ├── ticket_classification.csv
│   ├── ticket_extractions.jsonl
│   ├── rag_eval.csv
│   └── retention_briefs.jsonl
│
├── sql/
│   └── queries.sql
│
├── src/
│   ├── create_database.py
│   ├── data_cleaning.py
│   ├── run_sql.py
│   ├── train_churn_model.py
│   ├── customer_segmentation.py
│   ├── ticket_classifier.py
│   ├── ticket_extractor.py
│   ├── policy_rag.py
│   ├── evaluate_policy_rag.py
│   └── retention_brief.py
│
├── copilot.py
├── generate_data.py
├── mock_llm.py
├── llm_client.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproduce

### 1. Requirements

- Python 3.14.7 (development environment)
- pip
- Git
- Windows, macOS, or Linux

### 2. Clone the repository

```bash
git clone https://github.com/sahil2509freelancing-svg/TataPlay-Retention-Copilot.git
cd TataPlay-Retention-Copilot
```

### 3. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Generate synthetic data

```bash
python generate_data.py
```

### 6. Run Part A: Data Foundation

```bash
python src/data_cleaning.py
python src/create_database.py
python src/run_sql.py
```

### 7. Run Part B: Churn Prediction

```bash
python src/train_churn_model.py
```

### 8. Run Part C: Customer Segmentation and Revenue at Risk

```bash
python src/customer_segmentation.py
```

### 9. Run Part D: Support Copilot

```bash
python src/ticket_classifier.py
python src/ticket_extractor.py
python src/policy_rag.py
python src/evaluate_policy_rag.py
python src/retention_brief.py
```

The first policy indexing run may download the ONNX embedding model used by ChromaDB. An internet connection is required for this initial download.

### 10. Launch the integrated Copilot

```bash
python copilot.py
```

The interactive application provides four menu options:

1. Classify and extract a customer ticket.
2. Ask a question about company policies.
3. View a subscriber retention brief.
4. Exit.

The project uses the supplied offline `mock_llm.py` implementation. No paid API account or API key is required.

## Part A — Data Foundation

### Synthetic data generation

Synthetic data was generated for subscribers, recharge transactions, plans, customer support tickets, policy evaluation questions, and few-shot ticket classification examples.

### Data cleaning

Pandas was used to inspect and clean the generated datasets.

Subscriber data:
- Original records: 2,415
- Exact duplicate records removed: 15
- Cleaned subscriber records: 2,400
- Missing age values filled using the median.
- Missing payment modes filled using the mode.
- City names and payment modes standardized.
- Missing next-cycle recharge values retained rather than artificially filled.

Recharge data:
- Original records: 13,055
- Duplicate records removed: 60
- Invalid subscriber references removed: 10
- Cleaned recharge records: 12,985

### SQLite database

The cleaned data and supporting datasets were loaded into `data/tataplay.db`.

| Table | Records |
|---|---:|
| subscribers | 2,400 |
| recharges | 12,985 |
| plans | 6 |
| tickets | 150 |

Fourteen SQL queries were executed and their results saved in the `outputs/` directory.

### Key SQL findings

| Metric | Result |
|---|---:|
| Total subscribers | 2,400 |
| Churned subscribers | 514 |
| Overall churn rate | 21.42% |
| Highest city churn rate | Chennai — 24.30% |
| Lowest city churn rate | Kolkata — 16.67% |
| Churn rate without auto-renew | 29.52% |
| Churn rate with auto-renew | 10.91% |

The analysis indicates that subscribers without auto-renew have a higher observed churn rate in this synthetic dataset.

## Part B — Churn Prediction

### Objective

Build a machine learning model to estimate the probability that a subscriber will churn.

### Feature engineering and leakage prevention

The target variable is `churned`.

The following columns were excluded from model training:
- `subscriber_id`, because it is an identifier.
- `closure_request_logged`, because it may directly reveal churn-related intent.
- `next_cycle_recharge_inr`, because it may contain information unavailable at prediction time.

Numerical and categorical preprocessing was implemented using scikit-learn pipelines.

### Models evaluated

1. Logistic Regression
2. Random Forest Classifier

A stratified train, validation, and test split was used:

| Dataset | Records |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Test | 480 |

The Random Forest model was selected using validation ROC-AUC.

### Validation results

| Model | Validation ROC-AUC |
|---|---:|
| Logistic Regression | 0.7994 |
| Random Forest | 0.8068 |

### Selected model: Random Forest

Test performance:

| Metric | Score |
|---|---:|
| Accuracy | 0.8187 |
| Precision | 0.5851 |
| Recall | 0.5340 |
| F1-score | 0.5584 |
| ROC-AUC | 0.8239 |

Confusion matrix:

```text
                 Predicted
                 0     1
Actual 0       338    39
Actual 1        48    55
```

The model and evaluation results are saved in:

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`
- `outputs/churn_validation_scores.csv`
- `outputs/churn_test_predictions.csv`

## Part C — Customer Segmentation and Revenue at Risk

### Customer segmentation

K-Means clustering was used to divide subscribers into four customer segments.

The clustering features included:
- Tenure
- Monthly recharge amount
- Weekly viewing hours
- Support calls
- Add-on count
- Channels watched

### Segment profiles

| Segment | Subscribers | Avg. Tenure (Months) | Avg. Recharge (INR) | Churn Rate |
|---|---:|---:|---:|---:|
| 0 | 851 | 14.56 | 396.74 | 19% |
| 1 | 716 | 28.46 | 612.53 | 11% |
| 2 | 401 | 36.15 | 943.11 | 11% |
| 3 | 432 | 15.36 | 423.92 | 53% |

Segment 3 has the highest observed churn rate and is a priority group for retention analysis.

Segment 2 has the highest average monthly recharge amount.

### Revenue at risk

Estimated monthly revenue at risk was calculated using the monthly recharge amounts of churned subscribers.

**Estimated monthly revenue at risk: INR 255,770.**

A subscriber-level retention priority ranking was generated to help identify customers associated with higher revenue risk.

### Recharge prediction

A Linear Regression model was also developed to estimate recharge amounts.

| Metric | Result |
|---|---:|
| MAE | INR 133.60 |
| RMSE | INR 171.72 |
| R-squared | 0.5673 |

These regression metrics were calculated on the training data and should not be interpreted as unbiased estimates of performance on unseen customers.

Generated outputs:

- `outputs/segments.csv`
- `outputs/customer_segment_profiles.csv`
- `outputs/retention_priority.csv`
- `outputs/recharge_predictions.csv`
- `outputs/customer_segmentation_model.joblib`
- `outputs/recharge_regression_model.joblib`

## Part D — Support Copilot

### 1. Ticket classification

A TF-IDF vectorizer and Logistic Regression classifier were used to categorize customer support tickets.

The four categories are:
- Billing
- Signal
- Plan change
- Cancellation

The dataset contains 150 synthetic support tickets.

The classifier was evaluated using a stratified 75/25 train-test split.

**Observed test accuracy: 100%.**

This result is based on only 38 synthetic test tickets. It does not establish that the model will achieve the same accuracy on real-world customer support tickets.

Output files:

- `outputs/ticket_classifier.joblib`
- `outputs/ticket_classification.csv`
- `outputs/ticket_classification_metrics.csv`

### 2. Ticket information extraction

A rule-based extraction system using regular expressions and Pydantic validation was implemented.

It extracts:
- Subscriber ID
- Recharge amount
- Mobile number
- Ticket category
- Issue keywords

Results:
- Tickets processed: 150
- Validated extractions: 150
- Validation errors: 0

Output files:

- `outputs/ticket_extractions.jsonl`
- `outputs/ticket_validation_errors.csv`

### 3. Policy question answering using RAG

A policy knowledge base was built using ChromaDB.

Five synthetic policy documents were indexed:

- Cancellation policy
- Plan change policy
- Recharge and refund policy
- Retention offers policy
- Technical support policy

The implementation uses the ChromaDB `ONNXMiniLM_L6_V2` embedding function.

Retrieved policy chunks are supplied as context to the policy assistant. The assistant is instructed to answer only using the retrieved context and to reject unsupported questions.

### RAG evaluation

A synthetic evaluation dataset of 16 questions was used.

| Evaluation | Result |
|---|---:|
| Correct evaluations | 16 |
| Total questions | 16 |
| Accuracy | 100% |

The evaluation included in-scope policy questions and out-of-scope questions that should be rejected.

Output:

- `outputs/rag_eval.csv`

### 4. Retention brief generation

The retention brief generator combines churn predictions, subscriber information, customer segments, and retrieved policy context.

It generates a structured brief for each subscriber.

Each brief includes:
- Subscriber ID
- Churn probability
- Risk band
- Customer segment
- Tenure
- Failed recharge count
- Monthly recharge
- Estimated monthly revenue at risk
- Recommended retention action
- Policy source

Results:

| Metric | Count |
|---|---:|
| Total subscribers | 2,400 |
| Retention briefs generated | 2,400 |
| Low risk | 1,599 |
| Medium risk | 488 |
| High risk | 313 |

The generated briefs are stored in:

`outputs/retention_briefs.jsonl`

### 5. Integrated application

The root-level `copilot.py` integrates the ticket classifier, ticket extraction, policy RAG, and retention brief lookup into one interactive command-line application.

The offline mock LLM is used through `llm_client.py`, so the application does not require a paid API service.

## Limitations and Next Steps

### Limitations

1. **Synthetic data:** All data is generated for this educational project. Results may not represent actual subscriber behavior.

2. **Churn model:** Model performance is based on a synthetic test dataset. Further validation on representative real-world data would be necessary before deployment.

3. **Ticket classification:** The 100% accuracy result comes from a small synthetic test set of 38 tickets. More diverse and realistic support tickets are needed.

4. **Recharge regression:** The reported MAE, RMSE, and R-squared were calculated on training data. A separate holdout evaluation is needed.

5. **Retention risk thresholds:** The Low, Medium, and High risk bands use project-defined probability thresholds of 0.35 and 0.65. These thresholds are assumptions, not business-approved values.

6. **Mock LLM:** The supplied mock LLM is deterministic and offline. It is not equivalent to a production language model.

7. **Retention offer rules:** The mock retention brief generator does not fully enforce every policy condition, including closure-request eligibility and checking whether an offer was accepted within the previous 180 days. Generated actions should therefore be reviewed before real-world use.

8. **RAG evaluation:** The 16-question evaluation set is small and synthetic. Broader testing is required to assess retrieval quality and answer reliability.

9. **Deployment:** The current implementation is a command-line prototype. Authentication, monitoring, audit trails, production data security, and human approval workflows would be needed before deployment.

### Next Steps

- Validate the models on representative and larger datasets.
- Improve churn recall and precision through further feature engineering and model tuning.
- Evaluate recharge prediction using a separate test set.
- Expand ticket categories and test with varied customer language.
- Increase the number and diversity of policy evaluation questions.
- Enforce all retention eligibility, offer-combination, and prior-offer restrictions.
- Add human approval and audit logging for retention recommendations.
- Develop a web-based interface for customer support agents.
- Monitor model performance and data drift over time.

---

**Project:** Tata Play Subscriber Retention & Support Copilot  
**Data:** Synthetic educational dataset  
**Currency:** Indian Rupees (INR)  
**LLM:** Supplied offline mock implementation

