
<h1 align="center">AI Risk Sentinel</h1>

<h3 align="center">
AI-Powered Payment Fraud Detection & Abuse-Ring Prevention
</h3>

<p align="center">
Developed for Razorpay Buildathon
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/LightGBM-299E42?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Next.js-000000?style=for-the-badge&logo=nextdotjs&logoColor=white"/>
  <img src="https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white"/>
</p>

---

## Overview

AI Risk Sentinel is a machine learning-based payment risk management system designed to identify fraudulent transactions, detect coordinated abuse networks and support merchant loss prevention.

The system combines traditional machine learning, Graph Neural Networks (GNNs), ensemble learning, probability calibration and cost-sensitive decision-making to evaluate transactional risk.

Instead of relying solely on classification accuracy, the solution considers the expected financial consequences of fraudulent transactions, false positives and customer friction.

The repository contains two development stages: an initial fraud detection baseline and an upgraded graph-based risk management system.

---

## Problem Statement

Traditional fraud detection systems often evaluate transactions independently, making it difficult to identify coordinated fraudulent activity across interconnected entities.

Fraud prevention systems must also balance multiple objectives:

- Detect fraudulent transactions accurately.
- Identify coordinated abuse rings.
- Minimize false-positive transaction blocks.
- Reduce merchant losses.
- Avoid unnecessary friction for legitimate customers.
- Provide explainable risk assessments.

AI Risk Sentinel addresses these challenges through relational fraud modeling and cost-sensitive policy optimization.

---

## Key Features

- Transaction-level fraud risk prediction
- Graph-based abuse-ring detection
- Relational multi-entity data modeling
- LightGBM-based fraud classification
- GraphSAGE neural network architecture
- Community detection using the Leiden algorithm
- Isolation Forest-based anomaly detection
- Stacked ensemble learning
- Isotonic probability calibration
- Cost-sensitive decision optimization
- Explainable transaction risk assessment
- Server-side ALLOW, REVIEW and BLOCK decisions
- FastAPI backend and Next.js analyst dashboard

---

## System Architecture

```mermaid
flowchart TD
    A[Transaction and Identity Data] --> B[Data Processing and Feature Engineering]

    B --> C[LightGBM Model]
    B --> D[Relational Graph Construction]

    D --> E[GraphSAGE GNN]
    D --> F[Leiden Community Detection]

    B --> G[Isolation Forest]

    C --> H[Logistic Meta-Model]
    E --> H
    F --> H
    G --> H

    H --> I[Isotonic Probability Calibration]
    I --> J[Cost-Sensitive Policy Optimizer]

    J --> K[ALLOW]
    J --> L[REVIEW]
    J --> M[BLOCK]

    K --> N[FastAPI Backend]
    L --> N
    M --> N

    N --> O[Next.js Analyst Dashboard]
```

---

## Machine Learning Architecture

### 1. Transaction-Level Risk Modeling

LightGBM analyzes transaction-level and historical features to estimate fraud risk.

The initial baseline uses Model D with 408 engineered features and a leakage-aware evaluation methodology.

### 2. Relational Graph Modeling

A normalized SQLite schema represents relationships between transaction-associated entities.

These relationships enable the system to incorporate information beyond individual transaction attributes.

### 3. GraphSAGE Neural Network

GraphSAGE aggregates information from neighboring graph nodes to learn representations that capture relational risk patterns.

This supports fraud detection where suspicious behavior may emerge from interconnected entities rather than isolated transactions.

### 4. Community Detection

The Leiden algorithm identifies communities within the relational graph, providing additional signals for coordinated abuse detection.

### 5. Anomaly Detection

Isolation Forest identifies unusual patterns that may not be adequately represented by supervised classification alone.

### 6. Stacked Ensemble Learning

A logistic meta-model combines signals from:

- Gradient-boosted decision trees
- GraphSAGE representations
- Graph community features
- Anomaly detection scores

The ensemble integrates multiple perspectives on transactional risk.

### 7. Probability Calibration

Isotonic calibration improves the correspondence between predicted fraud probabilities and observed fraud frequencies.

The calibrated probabilities are subsequently used for risk-based decision-making.

### 8. Cost-Sensitive Optimization

Instead of selecting decision thresholds based only on conventional classification metrics, the policy optimizer considers the expected costs associated with fraud, customer friction and chargebacks.

---

## Risk Decision Framework

| Decision | Purpose |
|---|---|
| ALLOW | Permit transactions assessed as sufficiently low risk. |
| REVIEW | Flag transactions requiring additional risk assessment. |
| BLOCK | Prevent transactions assessed as high risk under the configured policy. |

The decision framework separates fraud probability estimation from business policy selection.

---

## Experimental Results

### Chronological Test Split

The following results are reported from the project's documented offline evaluation.

| Model | PR-AUC | ROC-AUC | Best F1 | FPR at Best F1 | Expected Loss |
|---|---:|---:|---:|---:|---:|
| Initial GBD Baseline | 0.03987 | 0.53954 | 0.07979 | 9.116% | INR 644,603.31 |
| GBD - Tabular Only | 0.08789 | 0.73968 | 0.18954 | 6.226% | INR 191,308.79 |
| GBD + Graph Features | 0.16358 | 0.77431 | 0.25763 | 5.538% | INR 191,308.79 |
| GraphSAGE GNN | **0.18020** | **0.78122** | **0.26442** | 4.812% | INR 152,011.04 |
| Stacked Ensemble | 0.12132 | 0.74395 | 0.21429 | **3.578%** | **INR 143,417.88** |

### Key Findings

- GraphSAGE achieved the highest PR-AUC, ROC-AUC and best F1 among the compared models.
- The stacked ensemble achieved the lowest reported false-positive rate at its best F1 operating point.
- The stacked ensemble achieved the lowest estimated financial loss.
- Estimated financial loss decreased by approximately 77.75% compared with the initial baseline.
- Isotonic calibration achieved a reported Expected Calibration Error (ECE) of 1.4%.

### Model Champion vs Policy Champion

| Category | Selected Model |
|---|---|
| Classification Performance | GraphSAGE GNN |
| Financial Risk Policy | Stacked Ensemble |

This distinction demonstrates that the model with the strongest predictive metrics does not necessarily produce the best financial outcome under a cost-sensitive decision policy.

---

## Initial Baseline Results

The original Model D evaluation reported:

| Metric | Result |
|---|---:|
| Engineered Features | 408 |
| Held-Out Test Split | 15% |
| Test Transactions | 88,581 |
| False Positive Rate | 2.94% |
| Estimated Net Loss Avoided | USD 144,893.32 |

These results belong to the earlier baseline evaluation and should not be directly compared with the later INR-based experiment without matching evaluation conditions.

All reported financial outcomes are offline estimates, not realized merchant savings.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, TypeScript |
| Machine Learning | LightGBM, Isolation Forest, Logistic Regression |
| Deep Learning | PyTorch |
| Graph Learning | GraphSAGE |
| Community Detection | Leiden Algorithm |
| Ensemble Learning | Stacked Logistic Meta-Model |
| Probability Calibration | Isotonic Calibration |
| Risk Optimization | Cost-Sensitive Decision Policies |
| Database | SQLite |
| Backend | FastAPI, Uvicorn |
| Frontend | Next.js |
| Version Control | Git, GitHub |

---

## Repository Structure

```text
Razorpay_Buildathon/
├── ai-risk-sentinel-baseline/
│   └── data-pipeline/
│       └── data/
│           └── raw/
├── abuse-ring-sentinel/
│   ├── api/
│   │   └── main.py
│   ├── frontend/
│   └── requirements.txt
├── AGENTS.md
├── .gitignore
└── README.md
```

### Development Stages

| Directory | Responsibility |
|---|---|
| `ai-risk-sentinel-baseline/` | Initial data pipeline, Model D and baseline evaluation. |
| `abuse-ring-sentinel/` | Upgraded relational risk modeling, graph learning, ensemble optimization and analyst dashboard. |

The upgraded system is the primary workspace for running the application.

---

## Getting Started

### Prerequisites

- Python
- Node.js and npm
- Git
- Required datasets and trained model artifacts

### 1. Clone the Repository

```bash
git clone https://github.com/kishormaity/Razorpay_Buildathon.git
cd Razorpay_Buildathon
```

### 2. Set Up the Backend

Navigate to the upgraded application:

```bash
cd abuse-ring-sentinel
python -m venv .venv
```

Activate the virtual environment.

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Start the API server:

```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Backend:

```text
http://localhost:8000
```

### 3. Set Up the Frontend

Open another terminal from the repository root.

```bash
cd abuse-ring-sentinel/frontend
npm install
npm run dev
```

Open the analyst dashboard:

```text
http://localhost:3000
```

Ensure the required model artifacts and datasets are available before running inference.

---

## Engineering Highlights

- Multi-stage machine learning system development
- Leakage-aware feature engineering
- Chronological model evaluation
- Graph-based relational learning
- Supervised and unsupervised signal integration
- Ensemble model development
- Probability calibration
- Cost-sensitive optimization
- Explainable fraud risk decisions
- Full-stack integration of ML models with an analyst dashboard

---

## Limitations

- Model performance depends on dataset quality and representativeness.
- Fraud patterns may evolve over time, requiring retraining and drift monitoring.
- Graph-based detection depends on the completeness of entity relationships.
- Estimated financial benefits depend on the configured cost assumptions.
- Offline evaluation does not establish live payment-system performance.

This project is a Buildathon prototype and research-oriented engineering implementation. It is not a certified production payment authorization system.

---

## Future Improvements

- Real-time transaction streaming
- Automated model drift monitoring
- Incremental graph updates
- Online and temporal graph learning
- Improved probability calibration monitoring
- Human-in-the-loop fraud investigation
- Scalable data and model serving infrastructure
- Real-world shadow-mode validation

---

## Developer

**Kishor Maity**

B.Tech Computer Science and Engineering, BIT Mesra '27

- [GitHub](https://github.com/kishormaity)
- [LinkedIn](https://www.linkedin.com/in/kishor-maity/)
- [Portfolio](https://kishor-maity-portfolio.netlify.app/)

---

<p align="center">
  Developed for Razorpay Buildathon
</p>
