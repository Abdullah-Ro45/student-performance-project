# 🎓 AI-Powered Student Performance Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-streamlit-link-here.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange.svg)](https://scikit-learn.org/)

## 📝 Project Overview
Educational institutions hold a massive amount of data, but the real challenge is turning that data into actionable insights. This project is an end-to-end Machine Learning web application designed to predict a student's final academic performance based on historical metrics. 

By analyzing metrics like weekly study hours, attendance percentages, and past assignment scores, the system forecasts a student's final grade and flags high-risk profiles for early academic intervention.

## ✨ Key Features
* **Predictive Modeling:** Utilizes a Random Forest Regressor to predict final marks based on multiple academic factors.
* **Data Pipeline:** Includes robust data preprocessing (handling missing values, dropping duplicates, and feature scaling via `StandardScaler`).
* **Mesmerizing EDA Dashboard:** Features a futuristic, custom-styled Streamlit interface.
* **Interactive Visualizations:** Includes an interactive 3D Correlation Matrix, Holographic Attribute Radar Charts, and Dynamic Prediction Gauges using Plotly.
* **Real-time Inference:** Users can adjust parameters via intuitive sliders to see live predictions.

## 🛠️ Tech Stack
* **Language:** Python
* **Machine Learning:** Scikit-Learn (`RandomForestRegressor`, `LinearRegression`, `DecisionTreeRegressor`)
* **Data Manipulation:** Pandas, NumPy
* **Data Visualization:** Plotly (`plotly.express`, `plotly.graph_objects`), Statsmodels
* **Web Deployment:** Streamlit, Streamlit Community Cloud

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/student-performance-project.git](https://github.com/your-username/student-performance-project.git)
   cd student-performance-project
