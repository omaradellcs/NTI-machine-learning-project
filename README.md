# 💼 Global AI & Tech Salaries: Analytics & High-Earner Predictor

An end-to-end data project that explores AI and tech salary trends worldwide (2020–2025) and predicts whether a role falls in the **high-earner tier (> $200,000/year)** using Logistic Regression. It includes an interactive Streamlit dashboard.

🔗 **Live demo:** _add your Streamlit link here_

## Features

- **🔮 High-Earner Predictor:** enter job details (role, experience, country, company size, AI adoption level, etc.) and get the probability of earning over $200K.
- **📊 Interactive Market Insights:** Plotly charts with sidebar filters for survey year and work setting, covering the remote/hybrid/on-site shift, top countries by high-earner share, and stock grant likelihood by company size and experience.
- **📈 Model Evaluation:** accuracy, precision, recall, F1-score, and a confusion matrix on a held-out test set.

## Exploratory Analysis

The notebook (`NTI_project.ipynb`) answers questions such as:

- How did median compensation evolve from 2020 to 2025?
- How much does experience level affect pay?
- Which job categories, skills, and countries pay the most?
- Does remote work pay more or less than on-site?
- Is a Master's or PhD worth it at different career stages?

## Model

- **Algorithm:** Logistic Regression in a scikit-learn pipeline
- **Preprocessing:** `StandardScaler` for numeric features, `OrdinalEncoder` for ordered levels (experience, education, company size, AI adoption), `OneHotEncoder` for nominal categories
- **No data leakage:** base salary, bonus, and stock grant columns are removed before training, so predictions rely only on job characteristics
- **Split:** 80/20 stratified train/test

## Project Structure

```
├── app.py                                   # Streamlit app
├── NTI_project.ipynb                        # EDA and app source notebook
├── global_ai_tech_salaries_2020_2025.csv    # Dataset
├── requirements.txt
└── README.md
```

## Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
pip install -r requirements.txt
python -m streamlit run app.py
```

Then open http://localhost:8501.

## Tech Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · Plotly · scikit-learn · Streamlit

## Author

**Omar** · Built as part of the NTI program.
