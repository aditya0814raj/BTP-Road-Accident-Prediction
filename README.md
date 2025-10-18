# Road Accident Severity Prediction (BTP Project)

This project is a B.Tech Project (BTP) that analyzes road accident data in India to predict the severity of an accident. It includes data preprocessing, exploratory data analysis (EDA), machine learning modeling, and an interactive dashboard.

## Project Goal
The goal is to analyze factors contributing to road accidents and build a model that can predict severity (Slight, Serious, or Fatal). This could help authorities in resource allocation and hotspot identification.

## Key Findings
- **Class Imbalance:** The dataset is heavily imbalanced, with "Slight Injury" accidents (84.6%) being far more common than "Fatal" (1.3%).
- **Most Important Features:** The `Hour` of the day, `Number_of_casualties`, and `Number_of_vehicles_involved` were found to be the strongest predictors of severity.
- **Key Risk Factors:** Accidents are proportionally more severe when they occur in "Darkness - no lighting" and on weekends ("Saturday" or "Sunday").

## Tech Stack
- **Data Analysis:** Python, Pandas, NumPy
- **Modeling:** Scikit-learn (RandomForest, MLPClassifier), XGBoost, Imbalanced-learn (SMOTE)
- **Visualization:** Matplotlib, Seaborn
- **Dashboard:** Plotly Dash

## How to Run the Dashboard
1. Clone this repository.
2. Create a virtual environment: `python -m venv venv`
3. Activate it: `.\venv\Scripts\activate`
4. Install requirements: `pip install dash pandas plotly`
5. Run the app: `python app.py`
6. Open `http://127.0.0.1:8050/` in your browser.

