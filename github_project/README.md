# 🌳 Decision Trees & Random Forests — ARTI308 Machine Learning

> **Student:** Mohammed Fathi Ali Alsheef  
> **ID:** 2240003937  
> **Course:** ARTI308 - Machine Learning

---

## 📋 Project Overview

This project covers the theory and practical implementation of **Decision Trees** and **Random Forests** using Python and scikit-learn. Two real-world datasets are analyzed:

| Dataset | Task | Rows | Target |
|---------|------|------|--------|
| `kyphosis.csv` | Medical classification | 81 | Kyphosis present/absent |
| `loan_data.csv` | Loan default prediction | 9,578 | not.fully.paid (0/1) |

---

## 📁 Project Structure

```
├── data/
│   ├── kyphosis.csv          # Medical spine surgery dataset
│   └── loan_data.csv         # LendingClub loan dataset (2007–2010)
│
├── notebooks/
│   ├── 01-Decision_Trees_and_Random_Forests.ipynb   # Lecture notebook (Kyphosis)
│   └── 02-Decision_Trees_and_Random_Forest_Project.ipynb  # Project notebook (Loans)
│
├── images/
│   ├── kyphosis_pairplot.png
│   ├── fico_credit_policy.png
│   ├── fico_not_fully_paid.png
│   ├── loans_purpose_count.png
│   ├── fico_vs_intrate.png
│   └── lmplot_fico_intrate.png
│
├── outputs/
│   └── Decision_Trees_Random_Forest_Report.pdf   # Full PDF report
│
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/decision-trees-random-forests.git
cd decision-trees-random-forests
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch Jupyter Notebook
```bash
jupyter notebook
```
Then open the notebooks inside the `notebooks/` folder.

---

## 📊 Part 1: Kyphosis Dataset (Lecture Notebook)

**Goal:** Predict whether kyphosis (spinal deformity) is present or absent after corrective surgery.

### Features
| Column | Description |
|--------|-------------|
| `Kyphosis` | Target — absent / present |
| `Age` | Patient age in months |
| `Number` | Number of vertebrae involved |
| `Start` | Starting vertebra of operation |

### Results

| Model | Accuracy |
|-------|----------|
| Decision Tree | 68% |
| **Random Forest** | **80%** ✅ |

#### Kyphosis Pairplot
![Kyphosis Pairplot](images/kyphosis_pairplot.png)

---

## 💰 Part 2: LendingClub Loan Dataset (Project Notebook)

**Goal:** Predict whether a borrower will fully repay their loan or default.

### Key Features
| Column | Description |
|--------|-------------|
| `credit.policy` | Meets LendingClub credit criteria (1/0) |
| `purpose` | Purpose of loan |
| `int.rate` | Interest rate |
| `fico` | FICO credit score |
| `not.fully.paid` | **Target** — 1 = defaulted, 0 = paid |

### EDA Visualizations

#### FICO Score by Credit Policy
![FICO Credit Policy](images/fico_credit_policy.png)

#### FICO Score by Loan Repayment Status
![FICO Not Fully Paid](images/fico_not_fully_paid.png)

#### Loans by Purpose
![Loans Purpose Count](images/loans_purpose_count.png)

#### FICO vs Interest Rate
![FICO vs Interest Rate](images/fico_vs_intrate.png)

#### Linear Trend — FICO vs Rate by Repayment & Credit Policy
![LM Plot](images/lmplot_fico_intrate.png)

### Results

| Model | Accuracy | Notes |
|-------|----------|-------|
| Decision Tree | 73% | Recall for defaults = 22% |
| **Random Forest** | **85%** ✅ | High accuracy, but recall for defaults = 3% |

> ⚠️ **Note:** The dataset is imbalanced (~84% fully paid). The Random Forest achieves higher overall accuracy, but the Decision Tree catches more actual defaults. For a real lending use case, recall on the minority class (defaulters) may be more important than overall accuracy.

---

## 🧠 Key Concepts

### Decision Tree
- Splits data recursively using Gini impurity or Information Gain
- Easy to interpret and visualize
- Prone to overfitting on training data

### Random Forest
- Ensemble of many decision trees trained on random data/feature subsets (Bagging)
- Reduces variance and overfitting
- Higher accuracy, but less interpretable

---

## 📦 Libraries Used

```python
pandas        # Data manipulation
numpy         # Numerical operations
matplotlib    # Plotting
seaborn       # Statistical visualizations
scikit-learn  # ML models (DecisionTreeClassifier, RandomForestClassifier)
```

---

## 📄 License

This project is for academic purposes only — ARTI308, Machine Learning course.

---

*Mohammed Fathi Ali Alsheef — 2240003937*
