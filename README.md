
# 📺 Tata Play Subscriber Retention & Support Copilot

An end-to-end machine learning and customer support application designed to analyze subscriber churn risk, classify customer complaints, retrieve policy information, and generate retention recommendations.

The project uses synthetic Tata Play-style subscriber data and combines machine learning, natural language processing (NLP), retrieval-augmented generation (RAG), and an interactive Streamlit dashboard.

## 🚀 Project Overview

The Tata Play Subscriber Retention & Support Copilot helps demonstrate how customer analytics and AI-assisted support workflows can be used to improve subscriber experience and support retention decisions.

### Project Statistics

| Metric | Value |
|---|---:|
| Total Subscribers | 2,400 |
| Total Recharge Records | 12,985 |
| Available Plans | 6 |
| Application Features | 5 |

## ✨ Key Features

### 1. Subscriber Search
- Search subscribers using their subscriber ID.
- View personal and subscription information.
- Explore payment and recharge history.
- Review viewing behaviour and customer support information.
- Display churn probability and retention recommendations.

### 2. Ticket Classification
- Automatically classify customer complaints using a machine learning model.
- Extract important information from ticket text.
- Identify subscriber IDs, recharge amounts, mobile numbers, and issue keywords.
- Generate structured ticket information.

### 3. Policy Assistant
- Retrieve relevant information from policy documents.
- Use ChromaDB for vector-based document retrieval.
- Answer questions using retrieved policy context.
- Provide policy-grounded answers about recharge rules and retention offers.

### 4. Retention Brief
- Retrieve subscriber-specific retention information.
- Display churn risk and churn probability.
- Review failed recharge history and revenue at risk.
- Generate recommended retention actions.
- Identify the policy source used for recommendations.

### 5. Subscriber Analytics
- Explore subscriber information and customer metrics.
- Review overall subscriber and recharge statistics.
- Support data-driven customer analysis.

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Pandas | Data processing and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and ticket classification |
| TF-IDF | Text feature extraction |
| ChromaDB | Vector database for policy retrieval |
| Pydantic | Structured ticket data validation |
| Joblib | Model persistence |
| Streamlit | Interactive web application |

## 🏗️ Project Architecture

```text
TataPlay-Retention-Copilot/
│
├── app.py
├── copilot.py
├── llm_client.py
├── mock_llm.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   └── clean/
│
├── models/
│
├── outputs/
│   ├── retention_briefs.jsonl
│   └── policy_chroma_db/
│
├── policies/
│
└── src/
    ├── ticket_classifier.py
    ├── ticket_extractor.py
    ├── policy_rag.py
    ├── retention_brief.py
    └── ...
```

*Note: Generated model files, databases, and data files may vary depending on the project setup. The policy ChromaDB index is generated locally.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sahil2509freelancing-svg/TataPlay-Retention-Copilot.git
```

### 2. Navigate to the project directory

```bash
cd TataPlay-Retention-Copilot
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser, normally at:

```text
http://localhost:8501
```

## 🧪 Testing

The following application workflows were tested:

- Subscriber profile lookup using subscriber ID.
- Customer ticket classification and information extraction.
- Policy question answering using retrieved policy context.
- Subscriber retention brief generation.
- Dashboard metric display.

Python syntax validation:

```bash
python -m py_compile app.py
python -m py_compile copilot.py
```

## 📊 Example Retention Recommendation

Example subscriber: `TP00066`

| Attribute | Result |
|---|---|
| Risk Band | High |
| Churn Probability | 68.52% |
| Tenure | 6 months |
| Monthly Recharge | ₹498 |
| Revenue at Risk | ₹498 |
| Retention Eligible | Yes |
| Recommended Action | Free add-on pack for 2 months |

## 🔐 Data and Model Notes

- The project uses synthetic subscriber and recharge records for demonstration.
- It does not use actual Tata Play customer information.
- The policy assistant retrieves information from the policy documents included in the project.
- The current LLM interface uses a mock/offline implementation where configured; it does not imply a live external LLM connection.

## 🔮 Future Improvements

- Integrate a production-grade language model.
- Add real-time customer support integrations.
- Improve ticket classification with additional training data.
- Introduce model monitoring and performance evaluation.
- Add retention campaign tracking and outcome analysis.
- Deploy the application to a cloud platform.

## 👨‍💻 Author

Developed as a machine learning and customer support automation project.

---

**Disclaimer:** This is an educational demonstration project using synthetic data. It is not an official Tata Play product or service.
