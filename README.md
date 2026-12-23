# Crop Yield Prediction, Classification & Soil Clustering

<p>
  <img src="https://img.shields.io/badge/Python-0B1221?style=flat-square&logo=python&logoColor=22D3EE" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-0B1221?style=flat-square&logo=scikitlearn&logoColor=F7931E" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Pandas-0B1221?style=flat-square&logo=pandas&logoColor=38BDF8" alt="Pandas" />
  <img src="https://img.shields.io/badge/Seaborn-0B1221?style=flat-square&logo=python&logoColor=8B5CF6" alt="Seaborn" />
  <img src="https://img.shields.io/badge/Jupyter-0B1221?style=flat-square&logo=jupyter&logoColor=F97316" alt="Jupyter Notebook" />
</p>

## Project Overview

A multi-task machine learning Jupyter Notebook (`regression project.ipynb`) analysing agricultural soil and climate data (`Crop_Yield_Prediction.csv`). Rather than regression alone, the notebook covers **three ML workflows** plus exploratory data visualisations:

1. **Regression**: Linear Regression to predict crop `Yield`.
2. **Classification**: Random Forest Classifier to predict `Crop` type across 22 classes.
3. **Clustering**: K-Means Clustering (`k=3`) with the Elbow Method (`k=1..9`) to group soil samples.

## Problem Statement

Agricultural planning benefits from understanding both quantitative yield outcomes and which crops best match given soil nutrient and weather profiles. This project applies supervised and unsupervised scikit-learn models alongside visual EDA to explore those relationships.

## Key Features & Workflow

- **Data Preparation**: Loads `Crop_Yield_Prediction.csv`, strips column whitespace, encodes categorical `Crop` labels with category codes, and applies an 80/20 `train_test_split` (`random_state=42`).
- **Linear Regression (`Yield`)**: Fits `sklearn.linear_model.LinearRegression` and evaluates test performance using Mean Squared Error (MSE).
- **Random Forest Classifier (`Crop`)**: Fits `sklearn.ensemble.RandomForestClassifier` and outputs a per-class `classification_report`.
- **K-Means Clustering (Soil Features)**: Evaluates inertia across `k = 1..9` using the Elbow Method, assigns 3 clusters (`random_state=42`), and plots clusters on `Nitrogen` vs. `Phosphorus`.
- **Exploratory Visualizations**:
  - Feature correlation heatmap (`sns.heatmap`)
  - Yield distribution histogram with KDE
  - Nutrient (`Nitrogen`, `Phosphorus`, `Potassium`) boxplots by crop
  - Pairplot of nutrients, temperature, humidity, and yield
  - Mean yield bar chart by crop

## Tech Stack

- **Language**: Python
- **Machine Learning**: scikit-learn (`LinearRegression`, `RandomForestClassifier`, `KMeans`)
- **Data & Visualisation**: Pandas, Matplotlib, Seaborn
- **Environment**: Jupyter Notebook (Anaconda)

## Recorded Notebook Results

Values captured directly from the executed cells in `regression project.ipynb`:

| Task | Model | Evaluation Metric | Recorded Output |
| :--- | :--- | :--- | :--- |
| Crop Yield Regression | `LinearRegression` | Mean Squared Error (MSE) | `6,770,620.09` (unscaled target) |
| Crop Classification (22 classes) | `RandomForestClassifier` | Accuracy (`n = 440` test rows) | **0.99** (macro & weighted F1: `0.99`) |
| Soil Segmentation | `KMeans` | Elbow Method (`k = 1..9`), final `k = 3` | 3 soil clusters visualised |

*Note: All metrics reflect the exact saved output of the notebook run; `Crop_Yield_Prediction.csv` is not included in the repository.*

## Installation & Execution

1. Clone the repository:
   ```bash
   git clone https://github.com/12205120/Regression.git
   cd Regression
   ```
2. Install dependencies:
   ```bash
   pip install pandas scikit-learn matplotlib seaborn jupyter
   ```
3. Place `Crop_Yield_Prediction.csv` in the repository root directory.
4. Launch Jupyter and open `regression project.ipynb`:
   ```bash
   jupyter notebook "regression project.ipynb"
   ```

## Limitations & Future Improvements

- **Missing Dataset File**: `Crop_Yield_Prediction.csv` is not committed — adding a dataset source link or sample schema helps reproducibility.
- **Label Encoding for Linear Regression**: Encoding nominal `Crop` categories as integer codes introduces artificial ordinal relationships; one-hot encoding (`OneHotEncoder`) is more appropriate for linear models.
- **Expanded Regression Metrics**: Add RMSE, MAE, and $R^2$ alongside MSE, and compare `LinearRegression` with `RandomForestRegressor` / gradient boosting.
- **Reproducibility & Deprecation Cleanup**: Set `random_state` on `RandomForestClassifier`, replace deprecated Seaborn `ci=None` with `errorbar=None`, and configure `OMP_NUM_THREADS` for Windows KMeans MKL warnings.
- **Repository Name**: Consider renaming `Regression` to `crop-yield-ml-analysis` to reflect the regression, classification, and clustering workflows inside.

## Author

**Shaik Rameez** — [GitHub @12205120](https://github.com/12205120)
