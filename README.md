# 🏠 Enhanced California Housing Price Prediction
### Feature Engineering | Model Optimization | Performance Comparison | Machine Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Regression-orange" />
  <img src="https://img.shields.io/badge/Algorithms-25-purple" />
  <img src="https://img.shields.io/badge/Evaluation%20Metrics-14-success" />
  <img src="https://img.shields.io/badge/Model%20Optimization-Hyperparameter%20Tuning-blueviolet" />
  <img src="https://img.shields.io/badge/Scikit--Learn-Model%20Training-F7931E?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-Boosting-189B65" />
  <img src="https://img.shields.io/badge/LightGBM-Boosting-2E8B57" />
  <img src="https://img.shields.io/badge/CatBoost-Boosting-FFCC00" />
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Matplotlib-Visualization-11557C" />
  <img src="https://img.shields.io/badge/Seaborn-Visualization-4C72B0" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/Joblib-Model%20Persistence-blue" />
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/GitHub-Repository-181717?logo=github&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>


## 📌 Project Overview

This project focuses on enhancing a **California Housing Price Prediction System** through feature preprocessing, feature scaling, machine learning model optimization, and performance comparison.

Building upon the basic Linear Regression implementation from Task 1, this project explores multiple supervised learning algorithms, ensemble learning techniques, and deep learning approaches to identify the best-performing regression model.

The project follows an end-to-end Machine Learning workflow, covering:

- Data loading and exploratory data analysis (EDA).
- Data preprocessing and feature preparation.
- Feature scaling using different scaling techniques.
- Training and evaluating multiple regression algorithms.
- Comparing model performance using 10 evaluation metrics.
- Selecting the best-performing model based on RMSE.
- Saving the selected model and preprocessing objects.
- Generating predictions and exporting results to CSV.

The primary objective is to develop a structured and measurable Machine Learning pipeline and understand how different algorithms perform on the same regression problem.

## 🎯 Project Objectives

- Understand advanced concepts in supervised Machine Learning.
- Perform Exploratory Data Analysis (EDA).
- Prepare and preprocess the California Housing Dataset.
- Apply feature scaling techniques.
- Experiment with multiple regression algorithms.
- Explore ensemble learning methods.
- Implement a Multilayer Perceptron (MLP) regression model.
- Compare different algorithms using evaluation metrics.
- Understand overfitting and model generalization.
- Identify the best-performing model using RMSE.
- Save the selected model and preprocessing objects.
- Generate predictions using the saved model.

## 📂 Project Structure

```text
Enhanced-California-Housing-Price-Prediction/
│
├── app.py                       # Optional prediction application
│
├── dataset/                     # Original and processed datasets
│
├── images/                      # EDA plots and evaluation graphs
│
├── model/                       # Saved model and preprocessing objects
│   ├── best_regression_model.pkl
│   └── scaler.pkl
│
├── notebooks/
│   └── AI_ML_Task2_Model_Comparison.ipynb
│
├── predicted_output/
│   ├── house_price_predictions.csv
│   └── model_comparison_results.csv
│
├── reports/                     # Project methodology and results PDF
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

*Note: The structure shows the intended project organization. Include only the files and directories actually present in your repository.*

## 📊 Dataset Description

**Dataset:** California Housing Dataset

The California Housing Dataset contains housing-related information collected from California census block groups.

It includes eight independent input features and one dependent target variable.

| Feature | Description |
|---|---|
| MedInc | Median income |
| HouseAge | Median house age |
| AveRooms | Average number of rooms |
| AveBedrms | Average number of bedrooms |
| Population | Block group population |
| AveOccup | Average household occupancy |
| Latitude | Geographical latitude |
| Longitude | Geographical longitude |
| MedHouseVal | Median house value (target) |

**Target Variable:** `MedHouseVal`

The objective is to predict median house values using the eight input features.

## ⚙️ Technologies & Tools

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning algorithms and evaluation |
| XGBoost | Gradient boosting |
| LightGBM | Gradient boosting |
| CatBoost | Gradient boosting |
| Joblib | Model serialization |
| Pickle | Object serialization |
| Jupyter Notebook | Model development and experimentation |
| Streamlit | Optional prediction application |

## 🧠 Concepts Covered

| Concept | Purpose |
|---|---|
| Feature Engineering | Preparing and transforming input variables |
| Feature Scaling | Bringing features to comparable numerical ranges |
| Model Optimization | Improving model performance |
| Model Comparison | Identifying the best-performing algorithm |
| Ensemble Learning | Combining multiple models |
| Deep Learning | Learning complex patterns using neural networks |
| Cross-Validation | Assessing model generalization |
| Overfitting | Understanding poor generalization |
| Model Serialization | Saving trained models for reuse |
| Performance Evaluation | Measuring prediction quality |

## 🔄 Machine Learning Workflow

1. **Data Loading** – Load the California Housing Dataset.
2. **Exploratory Data Analysis** – Analyze distributions, relationships, and correlations.
3. **Data Preprocessing** – Inspect and prepare input features.
4. **Feature Engineering** – Apply appropriate feature transformations where required.
5. **Feature Scaling** – Experiment with StandardScaler, MinMaxScaler, and other scaling methods.
6. **Train-Test Split** – Divide the dataset into training and testing sets.
7. **Model Training** – Train multiple supervised regression algorithms.
8. **Ensemble Learning** – Experiment with bagging, boosting, stacking, and other ensemble techniques.
9. **Deep Learning** – Implement Multilayer Perceptron regression.
10. **Model Evaluation** – Evaluate all models using regression metrics.
11. **Performance Comparison** – Compare algorithms using a structured results table.
12. **Best Model Selection** – Select the model with the lowest RMSE.
13. **Model Serialization** – Save the selected model and scaler.
14. **Prediction** – Generate predictions using the saved model.
15. **Output Generation** – Export prediction results and model comparisons to CSV.

## 🤖 Machine Learning Algorithms

This project explores 25 algorithms and algorithmic approaches across three categories.

### 1. Supervised Learning (12)

| No. | Algorithm |
|---:|---|
| 1 | Linear Regression |
| 2 | Polynomial Regression |
| 3 | Ridge Regression |
| 4 | Lasso Regression |
| 5 | Elastic Net Regression |
| 6 | Bayesian Regression |
| 7 | Quantile Regression |
| 8 | Poisson Regression |
| 9 | Support Vector Regression (SVR) |
| 10 | Decision Tree Regressor |
| 11 | K-Nearest Neighbors (KNN) Regressor |
| 12 | Stochastic Gradient Descent (SGD) Regressor |

### 2. Ensemble Learning (12)

| No. | Algorithm |
|---:|---|
| 1 | Bagging |
| 2 | Boosting |
| 3 | Random Forest |
| 4 | Extra Trees |
| 5 | AdaBoost |
| 6 | Gradient Boosting Machines |
| 7 | XGBoost |
| 8 | LightGBM |
| 9 | CatBoost |
| 10 | Stacking |
| 11 | Blending |
| 12 | Voting |

### 3. Deep Learning (1)

| No. | Algorithm |
|---:|---|
| 1 | Multilayer Perceptron (MLP) Regressor |

**Total: 25 algorithms and algorithmic approaches.**

*Note: Bagging, Boosting, Stacking, Blending, and Voting are ensemble learning strategies rather than individual estimator algorithms. Polynomial Regression is implemented using polynomial feature transformation with a regression estimator. SVR and SVC are different estimators; this regression project uses SVR.*

## 📐 Feature Scaling Techniques

Feature scaling is important because the dataset contains input variables with different numerical ranges.

The project explores preprocessing techniques such as:

| Scaling Technique | Purpose |
|---|---|
| StandardScaler | Standardizes features using mean and standard deviation |
| MinMaxScaler | Scales features to a specified range |
| RobustScaler | Uses median and interquartile range |
| MaxAbsScaler | Scales features using maximum absolute values |
| QuantileTransformer | Transforms feature distributions using quantiles |
| Normalizer | Normalizes individual samples |

The appropriate preprocessing method depends on the algorithm and the distribution of the input features.

**Important:** Scalers must be fitted using training data only. The fitted scaler is then applied to the test data and new prediction inputs to prevent data leakage.

## 📊 Model Evaluation Metrics

The project uses 10 regression evaluation metrics to assess and compare model performance.

| Metric | Description | Preferred Direction |
|---|---|---|
| MAE | Mean Absolute Error | Lower |
| MSE | Mean Squared Error | Lower |
| RMSE | Root Mean Squared Error | Lower |
| R² | Coefficient of Determination | Higher |
| Adjusted R² | R² adjusted for the number of predictors | Higher |
| Median AE | Median Absolute Error | Lower |
| Explained Variance | Measures explained variation | Higher |
| Max Error | Maximum absolute prediction error | Lower |
| MBE | Mean Bias Error | Closer to 0 |
| WAPE | Weighted Absolute Percentage Error | Lower |

### Model Selection Criteria

The primary selection metric is **Root Mean Squared Error (RMSE)**.

- Lower RMSE indicates better prediction performance.
- Higher R² indicates better explanatory power.
- MAE measures the average absolute prediction error.
- MBE helps identify systematic overprediction or underprediction.
- WAPE measures total absolute error relative to actual values.

The model with the lowest test RMSE is selected as the best-performing model, subject to checking for overfitting and valid evaluation.

## 📈 Visualizations

The `images/` directory contains visualizations generated during data exploration, model training, and evaluation.

Examples include:

- Feature distribution plots.
- Correlation heatmap.
- Feature scaling comparisons.
- Actual vs. Predicted values.
- Residual analysis.
- Model performance comparison charts.
- RMSE comparison across algorithms.
- MAE and R² comparison.
- Feature importance plots for supported models.
- Coefficient visualization for models with coefficients.
- Prediction error distribution.

*Note: Feature importance and coefficient plots are model-dependent. Not every regression algorithm provides coefficients or feature importance values.*

## 🏆 Best Model Selection

After training and evaluating the candidate models, their performance is compared using the evaluation metrics.

The best-performing model is selected based on the lowest RMSE on the test dataset.

The selected model and its associated preprocessing objects are saved using Joblib.

Example model artifacts:

```text
model/
├── best_regression_model.pkl
└── scaler.pkl
```

The saved model can be reused for future predictions without repeating the complete training process.

## 💾 Model Serialization & Prediction

The project supports saving and loading trained models using Joblib.

Example:

```python
import joblib

# Save the selected model
joblib.dump(
    best_model,
    "model/best_regression_model.pkl"
)

# Save the fitted scaler
joblib.dump(
    scaler,
    "model/scaler.pkl"
)
```

Load the saved objects:

```python
import joblib

best_model = joblib.load(
    "model/best_regression_model.pkl"
)

scaler = joblib.load(
    "model/scaler.pkl"
)
```

For new predictions, apply the same preprocessing steps used during training before passing the input features to the model.

## 📁 Prediction Output

The `predicted_output/` directory stores generated prediction results and model comparison tables.

Example:

```text
predicted_output/
├── house_price_predictions.csv
└── model_comparison_results.csv
```

The prediction CSV can contain:

- Actual house prices.
- Predicted house prices.
- Prediction errors.
- Absolute prediction errors.

The model comparison CSV stores the evaluation metrics for the trained algorithms.

## 🖥️ Optional Streamlit Application

An interactive Streamlit application can be developed using the selected model.

**Application features:**

- User-friendly input interface.
- Housing feature selection.
- Prediction using the saved model.
- Display of predicted house values.
- Reuse of saved preprocessing objects.

### Run the Application

```bash
streamlit run app.py
```

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

### 2. Navigate to the Project Directory

```bash
cd YOUR_REPOSITORY
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
notebooks/AI_ML_Task2_Model_Comparison.ipynb
```

### 6. Launch the Optional Streamlit Application

```bash
streamlit run app.py
```

## 📦 Requirements

The project dependencies may include:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
notebook
joblib
streamlit
xgboost
lightgbm
catboost
```

Install the dependencies using:

```bash
pip install -r requirements.txt
```

Optional boosting libraries can be installed separately if they are not included in your environment.

## 📚 Key Learning Outcomes

After completing this project, you will be able to:

- Understand the importance of data preprocessing.
- Apply feature scaling techniques.
- Implement multiple regression algorithms.
- Explore ensemble learning approaches.
- Understand the fundamentals of neural network regression.
- Compare algorithms using multiple evaluation metrics.
- Interpret model performance and prediction errors.
- Identify potential overfitting.
- Select a model using measurable performance criteria.
- Save and reuse trained models.
- Generate predictions and export results.
- Understand an industry-aligned Machine Learning workflow.

## 📋 Project Deliverables

**Mandatory Deliverables**

- Jupyter Notebook: `AI_ML_Task2_Model_Comparison.ipynb`
- Model performance comparison table.
- PDF report explaining methodology, results, and conclusions.

**Additional Implementation**

- Saved best-performing regression model.
- Saved preprocessing/scaling object.
- Prediction results in CSV format.
- Model comparison results in CSV format.
- Visualization of model performance.
- Optional Streamlit prediction application.

## 🔮 Future Improvements

- Implement advanced feature engineering techniques.
- Perform hyperparameter optimization using GridSearchCV and RandomizedSearchCV.
- Apply K-Fold Cross-Validation.
- Experiment with advanced ensemble methods.
- Improve model generalization.
- Implement SHAP-based model explainability.
- Add interactive performance dashboards.
- Deploy the prediction application to a cloud platform.
- Develop an automated model comparison pipeline.

## ⚠️ Disclaimer

This project is developed for educational purposes and Machine Learning practice.

The predictions are model-generated estimates based on the California Housing Dataset and should not be considered actual property valuations or real estate investment advice.

## 👨‍💻 Author

**Sandeep Mohamed Kunju**

Data Analytics | Machine Learning | Artificial Intelligence | Data Science

- 💼 [LinkedIn](https://www.linkedin.com/in/sandeep-mohamed-641080195/)
- 💻 [GitHub](https://github.com/sandeepmohamed666)
- 🌐 [Portfolio](https://sandeepmsite.wordpress.com/)

---

<p align="center">
  ⭐ If you find this project useful, consider giving it a star!
</p>

<p align="center">
  <b>Built with Python, Machine Learning & Data Science ❤️</b>
</p>
