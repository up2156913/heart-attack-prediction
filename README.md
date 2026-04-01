# Heart Attack Prediction Using Machine Learning

A comparative study of machine learning classifiers for predicting heart disease using health indicator data. This project implements and evaluates Decision Tree, Random Forest, K-Nearest Neighbours (KNN), and Artificial Neural Network (ANN) models, with a focus on maximising recall for clinical screening applications.

## Dataset

The dataset contains **~130,000 records** with 16 features including health indicators such as BMI, blood pressure, cholesterol, smoking status, diabetes, physical activity, and demographic variables. The target variable is `HeartDiseaseorAttack` (binary classification).

**Key challenge:** The dataset is significantly imbalanced, with far fewer positive (heart disease) cases than negative cases.

## Project Overview

### Data Preprocessing
- Missing value imputation (median imputation for BMI)
- Duplicate removal
- Feature scaling with `StandardScaler`
- Class imbalance handling via **SMOTE** oversampling on the training set
- Stratified 80/20 train-test split

### Models Implemented

| Model | Approach |
|-------|----------|
| **Decision Tree** | Baseline → SMOTE → Hyperparameter tuning with balanced class weights |
| **Random Forest** | Baseline → SMOTE → Tuned with balanced weights, 200 estimators |
| **KNN** | Baseline → SMOTE → Optimal K selection via cross-validation (K=7) |
| **ANN (MLPClassifier)** | Baseline → SMOTE → Architecture search → Activation function comparison |

### Enhancement Strategies
- **Probability threshold optimisation** — adjusting the classification threshold from 0.5 to maximise recall, yielding significant improvements for the screening use case
- **Ensemble method** — soft voting classifier combining ANN and Decision Tree (weighted 2:1)
- **Feature engineering** — interaction term creation (tested but found to decrease performance)

### Evaluation
Models were evaluated using accuracy, precision, recall, F1-score, ROC-AUC, and precision-recall curves. Given the medical screening context, **recall (sensitivity)** was prioritised to minimise false negatives.

## Repository Structure

```
├── heart_attack_analysis.ipynb   # Full analysis notebook
├── heart_attack.csv              # Dataset
├── requirements.txt              # Python dependencies
└── README.md
```

## Getting Started

### Prerequisites
- Python 3.9+

### Installation

```bash
git clone https://github.com/up2156913/heart-attack-prediction.git
cd heart-attack-prediction
pip install -r requirements.txt
```

### Running the Notebook

```bash
jupyter notebook heart_attack_analysis.ipynb
```

## Dependencies

- pandas, numpy
- scikit-learn
- TensorFlow / Keras
- imbalanced-learn (SMOTE)
- matplotlib, seaborn

## Key Findings

- SMOTE oversampling substantially improved recall across all models by addressing class imbalance
- Probability threshold optimisation was the most effective enhancement strategy for maximising recall
- The ensemble approach (ANN + Decision Tree) offered a balanced tradeoff between precision and recall
- Feature engineering with interaction terms did not improve performance in this case

## Acknowledgements

Developed as coursework for **AI Foundations in Practice (M33515)** at the University of Portsmouth.
