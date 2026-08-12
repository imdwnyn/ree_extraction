# Machine Learning Framework for Predicting Rare Earth Element Recovery

A machine learning framework for predicting **Rare Earth Element (REE) recovery** from hydrometallurgical leaching conditions using regression models and explainable AI.

The project compares **Linear Regression, Random Forest, and XGBoost** to predict REE recovery and uses **SHAP** to understand which process parameters have the greatest influence on model predictions.

---

## 📌 Project Overview

Rare Earth Elements (REEs) are important materials used in technologies such as electric vehicles, wind turbines, electronics, and other advanced applications.

One challenge in REE extraction is identifying suitable operating conditions for achieving high recovery. Traditionally, finding good conditions can require a large number of laboratory experiments, which can be time-consuming and resource-intensive.

This project explores whether machine learning can be used to **predict REE recovery under different process conditions**, allowing researchers to screen possible conditions before carrying out physical experiments.

The project was developed during the **Satyendra Nath Bose Summer Internship at NIT Silchar** under the guidance of **Dr. Ashish B. Deoghare**.

---

## 🎯 Problem Statement

The objective is to predict:

> **What percentage of Rare Earth Elements can be recovered under a given set of hydrometallurgical leaching conditions?**

The model takes process and material parameters as input and predicts the expected **REE recovery percentage**.

### Input Features

The dataset contains eight input features:

| Feature              | Type        | Description                      |
| -------------------- | ----------- | -------------------------------- |
| `ore_type`           | Categorical | Type of REE-bearing feedstock    |
| `acid_type`          | Categorical | Type of acid used for leaching   |
| `acid_conc_M`        | Numerical   | Acid concentration in mol/L      |
| `temperature_C`      | Numerical   | Leaching temperature             |
| `leaching_time_h`    | Numerical   | Duration of the leaching process |
| `solid_liquid_ratio` | Numerical   | Solid mass per litre of solution |
| `particle_size_um`   | Numerical   | Feedstock particle size          |
| `initial_REE_ppm`    | Numerical   | Initial REE concentration        |

### Target

`REE_recovery_%`

The target represents the percentage of REEs recovered during the leaching process.

---

## 🧩 Dataset

A major challenge in the project was the lack of a large, consistent public dataset containing all the required REE leaching parameters.

A large number of laboratory experiments could not be performed within the available internship timeframe. Therefore, a **physics-informed synthetic dataset containing 500 observations** was developed using parameter ranges and process-response relationships reported in published REE leaching studies.

The dataset covers:

* **5 feedstock types**

  * Coal Fly Ash
  * Phosphogypsum
  * Red Mud
  * Ionic Clay
  * Mine Tailings

* **5 acid types**

  * H₂SO₄
  * HCl
  * HNO₃
  * Citric Acid
  * Acetic Acid

* Multiple operating conditions covering acid concentration, temperature, leaching time, particle size, solid-to-liquid ratio, and initial REE concentration.

The synthetic data was generated to follow commonly reported process trends rather than being randomly generated. Gaussian noise was also introduced to represent experimental variation.

> **Important:** The current model is trained on synthetic data. The results should therefore be considered a demonstration of the ML framework rather than proof of industrial-level predictive performance.

---

## 🔬 Methodology

The overall workflow is:

```text
Literature-Based Process Understanding
                ↓
     Physics-Informed Dataset
                ↓
       Exploratory Data Analysis
                ↓
        Data Preprocessing
                ↓
         Train/Test Split
                ↓
      ┌─────────┼─────────┐
      ↓         ↓         ↓
 Linear       Random     XGBoost
Regression    Forest
      └─────────┼─────────┘
                ↓
        Model Comparison
                ↓
       Cross-Validation
                ↓
       Feature Importance
                ↓
             SHAP
                ↓
      Model Interpretation
```

---

## 📊 Exploratory Data Analysis

Before training the models, Exploratory Data Analysis was performed to understand the dataset and identify relationships between the process parameters and REE recovery.

The analysis included:

* Target distribution
* Recovery by ore type
* Recovery by acid type
* Correlation matrix
* Temperature vs recovery analysis
* Numerical feature relationships

Some important observations included:

* Acid concentration showed the strongest positive Pearson correlation among the numerical features.
* Temperature and leaching time were positively related to recovery.
* Higher solid-to-liquid ratios generally reduced recovery.
* Recovery varied significantly across feedstock and acid types.

---

## ⚙️ Data Preprocessing

The categorical features:

```text
ore_type
acid_type
```

were converted into numerical values using **Label Encoding**.

The dataset was then divided into:

```text
80% Training → 400 samples
20% Testing  → 100 samples
```

A `random_state` of `42` was used for reproducibility.

### Note on Encoding

Label Encoding introduces an artificial numerical ordering between categories. It was used in this project because the primary models were tree-based.

A future version could use **One-Hot Encoding** or another categorical encoding strategy.

---

## 🤖 Machine Learning Models

Three regression models were compared.

### 1. Linear Regression

Linear Regression was used as the baseline model.

It assumes a relatively linear relationship between the input features and target.

```text
R² = 0.540
MAE = 8.68%
```

The relatively lower performance suggested that the relationship between the process parameters and REE recovery was more complex than a simple linear relationship.

---

### 2. Random Forest

Random Forest combines predictions from multiple decision trees.

It is useful for capturing non-linear relationships and reducing the variance of individual decision trees.

Configuration:

```python
RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
```

Performance:

```text
R² = 0.800
MAE = 5.87%
```

---

### 3. XGBoost

XGBoost uses gradient boosting, where decision trees are built sequentially and later trees attempt to improve upon the errors made by earlier trees.

Configuration:

```python
XGBRegressor(
    n_estimators=100,
    random_state=42
)
```

Performance:

```text
R² = 0.828
MAE = 5.13%
```

XGBoost produced the best performance among the three evaluated models and was therefore selected for further analysis.

---

## 📈 Model Performance

| Model             |        R² |       MAE |
| ----------------- | --------: | --------: |
| Linear Regression |     0.540 |     8.68% |
| Random Forest     |     0.800 |     5.87% |
| **XGBoost**       | **0.828** | **5.13%** |

### What does this mean?

An **R² of 0.828** means that the XGBoost model explains a substantial portion of the variation in REE recovery within the test data.

An **MAE of 5.13%** means that the model's predictions were, on average, about **5.13 percentage points away from the actual recovery values**.

> R² should not be interpreted as 82.8% prediction accuracy.

---

## 🔄 Cross-Validation

To check whether the XGBoost performance was dependent on a particular train-test split, **5-fold cross-validation** was performed.

Result:

```text
5-Fold CV R² = 0.816 ± 0.033
```

The cross-validation performance was reasonably close to the test-set R² of 0.828, suggesting that the model's performance was relatively stable across different data splits.

---

## 🔍 Model Explainability with SHAP

A good predictive model should not only make predictions but should also provide insight into what is driving those predictions.

**SHAP (SHapley Additive exPlanations)** was used to interpret the XGBoost model.

The SHAP analysis helped answer questions such as:

* Which features have the greatest influence?
* Does a feature increase or decrease the predicted recovery?
* Which features are important for individual predictions?

### Key Finding

`acid_type` was the most influential feature in the XGBoost model.

The feature importance score for acid type was approximately:

```text
0.70
```

It was followed by:

```text
ore_type          → 0.11
acid_conc_M       → 0.06
solid_liquid_ratio → 0.04
```

The SHAP analysis showed that mineral acids generally pushed predicted recovery higher, while higher solid-to-liquid ratios generally pushed predictions lower.

---

## 💡 Key Findings

The project produced several useful observations:

### 1. XGBoost performed best

XGBoost achieved the highest test performance among the evaluated models.

### 2. The problem is non-linear

The large improvement from Linear Regression to tree-based models suggests that the relationship between process parameters and recovery is not purely linear.

### 3. Acid type was highly influential

Acid type had the largest contribution to the model's predictions.

### 4. Feedstock also matters

Different feedstocks contain REEs in different mineral forms, which can affect how easily they are leached.

### 5. Solid-to-liquid ratio matters

Higher solid-to-liquid ratios generally reduced predicted recovery because less acid solution is available per unit mass of feedstock.

### 6. Initial REE concentration had low model importance

This is reasonable because the target is **recovery percentage**, rather than the absolute quantity of REEs recovered.

---

## 🛠️ Tech Stack

### Programming

* Python

### Data Processing

* Pandas
* NumPy

### Machine Learning

* Scikit-learn
* XGBoost

### Explainable AI

* SHAP

### Visualization

* Matplotlib
* Seaborn

### Environment

* Jupyter Notebook / Google Colab

---

## 📁 Project Structure

```text
REE-Extraction-ML/
│
├── ree_extraction_dataset_v2.csv
│
├── ree_extraction.ipynb
│
├── README.md
│
└── figures/
    ├── recovery_distribution.png
    ├── correlation_matrix.png
    ├── model_comparison.png
    ├── feature_importance.png
    ├── actual_vs_predicted.png
    └── shap_beeswarm.png
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone <repository-url>
cd REE-Extraction-ML
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap jupyter
```

### 3. Launch the notebook

```bash
jupyter notebook
```

Open:

```text
ree_extraction.ipynb
```

### 4. Run the notebook

Make sure the dataset:

```text
ree_extraction_dataset_v2.csv
```

is available in the same directory as the notebook.

---

## 📌 Example Prediction Workflow

The basic modelling workflow is:

```python
from xgboost import XGBRegressor

model = XGBRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
```

The model can then be evaluated using:

```python
from sklearn.metrics import r2_score, mean_absolute_error

r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print("R²:", r2)
print("MAE:", mae)
```

---

## 🔮 Future Improvements

Several improvements can make the framework more suitable for real-world applications.

### Real Experimental Data

The most important improvement would be to validate the model using real laboratory measurements and progressively replace the synthetic observations.

### Better Categorical Encoding

One-Hot Encoding or more suitable categorical representations could be explored instead of Label Encoding.

### Hyperparameter Optimisation

XGBoost could be tuned using techniques such as:

* Grid Search
* Randomised Search
* Bayesian optimisation

Parameters such as learning rate, tree depth, number of estimators and regularisation could be optimised.

### More Process Variables

Future datasets could include additional variables related to:

* Leaching kinetics
* Reaction rates
* Diffusion
* Mineralogical composition
* Individual REE concentrations
* Reagent consumption

### Optimisation

The prediction model could be combined with an optimisation algorithm to find operating conditions that maximise recovery while also considering:

* Acid consumption
* Processing cost
* Energy consumption
* Environmental impact

### Individual REE Prediction

Instead of predicting only overall REE recovery, future versions could predict recovery for individual elements such as:

```text
La
Ce
Nd
Pr
```

---

## ⚠️ Limitations

### Synthetic Dataset

The dataset is synthetic and based on relationships reported in published literature. It may not capture every experimental condition, measurement error or unexpected interaction that occurs in real experiments.

### Limited Dataset Scope

The current dataset covers five feedstock types, five acid types and specific operating ranges. Predictions outside these ranges may not be reliable.

### Label Encoding

Label Encoding introduces an artificial ordering between categorical values.

### No Explicit Kinetic Model

The current model uses leaching time as an input but does not explicitly model reaction kinetics, diffusion or shrinking-core behaviour.

### Single Target

The model predicts overall REE recovery rather than recovery of individual REE elements.

Because of these limitations, the current framework should be viewed as a **research and ML modelling framework**, rather than a production-ready industrial process model.

---

## 📚 Research Basis

The dataset features, parameter ranges and process relationships were developed using information from published REE leaching studies.

The research considers REE-bearing secondary resources including:

* Coal fly ash
* Phosphogypsum
* Red mud
* Ionic clay
* Mine tailings

The underlying research and methodology are documented in the accompanying paper:

**A Machine Learning Framework for Predicting Rare Earth Element Extraction Yield from Hydrometallurgical Leaching Processes**

---

## 👨‍💻 Author

**Dwinayan Deb**

Mechanical Engineering
National Institute of Technology Silchar

Summer Research Intern
Satyendra Nath Bose Summer Internship Programme

Under the guidance of:

**Dr. Ashish B. Deoghare**
National Institute of Technology Silchar

---

## ⭐ Project Highlights

```text
500 synthetic observations
8 input features
3 regression models
XGBoost R² = 0.828
XGBoost MAE = 5.13%
5-Fold CV R² = 0.816 ± 0.033
SHAP-based model interpretation
Physics-informed dataset generation
```

---

## 📖 References

1. Balaram, V. Rare earth elements: A review of applications, occurrence, exploration, analysis, recycling, and environmental impact. *Geoscience Frontiers*, 2019.
2. Ganguli, R., Cook, D.R. Rare earths: A review of the landscape. *MRS Energy & Sustainability*, 2018.
3. Peelman, S. et al. Leaching of rare earth elements: Review of past and present technologies. *Rare Earths Industry*, 2016.
4. Diwa, R.R. et al. Rare earths leaching from Philippine phosphogypsum using Taguchi method, regression, and artificial neural network analysis. *Journal of Material Cycles and Waste Management*, 2023.
5. Rao, S.A., Serajuddin, M. On the characterization and leaching of rare earths from a coal fly ash of Indian origin. *Separation Science and Technology*, 2021.
6. van Wyk, P. et al. Characterisation and hydrochloric acid leaching of rare earth elements in discard coal and coal fly ash. *Minerals*, 2024.
7. Maina, L. et al. Sulfuric acid leaching recovery of rare earth elements from Wizów's phosphogypsum in Poland. *Sustainability*, 2024.

---

## 📄 Disclaimer

This project is intended for **research and educational purposes**.

The reported machine learning performance is based on a physics-informed synthetic dataset and should not be interpreted as validated industrial performance. Real experimental validation is required before using the model for actual process design or operational decision-making.
