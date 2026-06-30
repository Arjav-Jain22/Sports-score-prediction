# 🏏 Sports Score Prediction — Custom Regression Models Using NumPy

A complete **Machine Learning Capstone Project** that implements 4 regression algorithms **from scratch using only NumPy** to predict IPL cricket match scores. Built as part of the **LaunchED Global Internship — Machine Learning Domain**.


---

## 📌 Project Overview

This project demonstrates **strong conceptual understanding** of regression algorithms by:
- Implementing **Linear, Ridge, Lasso, and Decision Tree** regressors **entirely from scratch**
- Predicting **IPL first-innings cricket scores** based on live match situations
- Validating every implementation against **Scikit-learn** to confirm correctness
- Deploying a **beautiful Streamlit web app** for real-time predictions

> 🏆 **Best Model:** Decision Tree Regressor — **R² = 0.73**

---

## 🎯 Key Features

✅ **4 Regression Models** built from scratch using pure NumPy  
✅ **Multiple optimization techniques** — Normal Equation, Gradient Descent, Coordinate Descent  
✅ **Custom preprocessing pipeline** — StandardScaler, Train-Test Split (NumPy only)  
✅ **Custom evaluation module** — MSE, RMSE, MAE, R²  
✅ **Hyperparameter tuning** with visualizations  
✅ **Lasso feature selection analysis**  
✅ **Comprehensive model comparison dashboard**  
✅ **Validated against Scikit-learn** for mathematical correctness  
✅ **Live Streamlit web application**  

---

## 📊 Dataset

| Property | Detail |
|----------|--------|
| **Source** | [IPL Complete Dataset 2008-2020 (Kaggle)](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020) |
| **Files Used** | `matches.csv`, `deliveries.csv` |
| **Records** | 800+ matches, 190,000+ ball-by-ball deliveries |
| **Target Variable** | `total_score` (final innings score) |
| **Total Features** | 54 (after one-hot encoding) |

### 🔧 Engineered Features

| Feature | Description |
|---------|-------------|
| `current_score` | Cumulative runs at any point in innings |
| `balls_left` | Balls remaining in 20 overs |
| `wickets_left` | Wickets in hand (10 − fallen) |
| `crr` | Current Run Rate |
| `last_five_runs` | Runs scored in last 5 overs (momentum) |
| `last_five_wickets` | Wickets lost in last 5 overs (pressure) |
| `batting_team`, `bowling_team`, `city` | One-hot encoded categorical features |

---

## 🤖 Models Implemented (All From Scratch)

| Model | Methods Implemented | Key Concept |
|-------|---------------------|-------------|
| **Linear Regression** | Normal Equation + Gradient Descent | Ordinary Least Squares |
| **Ridge Regression (L2)** | Closed-form + Gradient Descent | L2 regularization |
| **Lasso Regression (L1)** | Subgradient + Coordinate Descent | L1 sparsity / feature selection |
| **Decision Tree Regressor** | Recursive binary splitting | Variance reduction (MSE) |

---

## 📈 Final Results

| Rank | Model | MSE | RMSE | MAE | R² |
|------|-------|-----|------|-----|-----|
| 🥇 | **Decision Tree** | **~262** | **~16.2** | **~12.1** | **0.7278** |
| 🥈 | Linear Regression | ~318 | ~17.8 | ~13.5 | 0.6648 |
| 🥈 | Ridge Regression | ~318 | ~17.8 | ~13.5 | 0.6648 |
| 🥈 | Lasso Regression | ~318 | ~17.8 | ~13.5 | 0.6648 |

### 🏆 Top Predictive Features (Identified by Lasso)

1. `current_score` (weight: 32.58) — Strongest predictor
2. `balls_left` (weight: 21.09)
3. `wickets_left` (weight: 8.65)
4. `crr` (weight: 5.74)
5. `city_Mumbai`, `city_Bangalore` — Venue impact

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| **Language** | Python |
| **Core ML Library** | NumPy (all models from scratch) |
| **Data Handling** | Pandas |
| **Visualization** | Matplotlib, Seaborn |
| **Deployment** | Streamlit |
| **Environment** | Jupyter Notebook (WSL + VS Code) |


---

## 📁 Project Structure
```

Sports_Score_Prediction/
│
├── data/                 # Raw & preprocessed data
│ ├── matches.csv         # IPL matches dataset
│ ├── deliveries.csv      # IPL ball-by-ball dataset
│ ├── X_train_scaled.npy  # Preprocessed training features
│ ├── X_test_scaled.npy   # Preprocessed test features
│ ├── y_train.npy         # Training labels
│ ├── y_test.npy          # Test labels
│ ├── scaler.pkl          # Saved StandardScaler
│ └── feature_names.pkl   # Saved feature column names
│
├── models/               # Trained models for deployment
│ ├── decision_tree_model.pkl
│ ├── linear_regression_model.pkl
│ ├── scaler.pkl
│ └── feature_names.pkl
│
├── notebooks/
│ └── main_project.ipynb   # 🌟 Main project notebook
│
├── src/ # Reusable Python modules
│ ├── linear_regression.py    # Linear Regression class
│ ├── ridge_regression.py     # Ridge Regression class
│ ├── lasso_regression.py     # Lasso Regression class
│ ├── decision_tree_regressor.py # Decision Tree class
│ ├── preprocessing.py        # StandardScaler class
│ └── evaluation.py           # MSE, RMSE, R², MAE functions
│
├── reports/                  # All charts, analysis, and reports
│ ├── all_models_predictions.png
│ ├── error_distributions.png
│ ├── gd_convergence.png
│ ├── linear_regression_predictions.png
│ ├── model_comparison_bars.png
│ ├── model_comparison.csv
│ ├── model_ranking.csv
│ ├── residual_analysis.png
│ ├── project_report.md      # Final analytical report
│ └── insights.md            # Key insights summary
│
├── app.py                   # 🌐 Streamlit deployment app
├── requirements.txt         # Python dependencies
├── README.md 
```

---

## 🚀 How to Run This Project

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/<Arjav-Jain22>/Sports_Score_Prediction.git
cd Sports_Score_Prediction
```
### 2️⃣ Create and Activate Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate 
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Jupyter Notebook
```bash
jupyter notebook notebooks/main_project.ipynb
```

### 5️⃣ Launch the Streamlit Web App
```bash
streamlit run app.py
```


---

## 👨‍💻 Author

Arjav Jain
- 🎓 [Poornima University]
- 📚 [B.tech CSE with AI&DS]
- 🚀 LaunchED Global Internship — Machine Learning Domain