# Machine-Learning Prediction of Pharmaceutical Concentrations in China's Surface Waters

## Overview

This repository contains the R workflow used to predict pharmaceutical concentrations in China's surface waters using machine-learning methods. Erythromycin (ERY) is provided as an example compound.

The workflow includes a preliminary comparison of six machine-learning models, feature selection, Random Forest hyperparameter analysis, and spatial prediction.

## Research Purpose

The purpose of this workflow is to develop a reproducible machine-learning framework for predicting pharmaceutical concentrations in surface waters. Using ERY as an example, six candidate machine-learning algorithms are evaluated under a consistent model-assessment framework:

1. Decision Tree
2. Random Forest
3. Gradient Boosting Decision Tree (GBDT)
4. K-Nearest Neighbors (KNN)
5. Support Vector Regression (SVR)
6. Extreme Gradient Boosting (XGBoost)

The subsequent analyses use Random Forest for feature selection, hyperparameter analysis, and spatial prediction.

## Workflow Structure

The complete workflow is organized into four steps:

### Step 1. Preliminary Experiment Based on Six Machine-Learning Models

Six candidate models are trained and evaluated using the same training and test sets, cross-validation folds, predictor variables, and evaluation metrics. The results provide a basis for selecting the final algorithm.

### Step 2. Feature Selection

Backward stepwise feature selection is performed using Random Forest. Highly correlated predictors are subsequently examined to reduce redundancy among the selected variables.

### Step 3. Hyperparameter Analysis

A grid-search procedure is used to assess key Random Forest hyperparameters, including the number of trees, maximum tree depth, minimum node size, and the number of candidate predictors sampled at each split.

### Step 4. Spatial Prediction

The final Random Forest model is applied to spatial predictor data to generate annual ERY concentration predictions for China's surface waters from 2010 to 2022.

## Repository Structure

The current repository contains one R script:

```text
.
├── README.md
└── ERY_machine_learning_workflow.R
```

The script includes all four steps of the analysis workflow.

## Software Environment

The analyses were conducted in:

```text
R version 4.4.2
```

The workflow uses the following R packages:

```r
caret
rpart
randomForest
gbm
kernlab
kknn
xgboost
Metrics
openxlsx
dplyr
doParallel
corrplot
ranger
writexl
terra
sf
FNN
```

Required packages can be installed in R using:

```r
install.packages(c(
  "caret", "rpart", "randomForest", "gbm", "kernlab", "kknn",
  "xgboost", "Metrics", "openxlsx", "dplyr", "doParallel",
  "corrplot", "ranger", "writexl", "terra", "sf", "FNN"
))
```

## How to Run the Workflow

1. Download or clone this repository.
2. Open `ERY_machine_learning_workflow.R` in RStudio.
3. Set the project directory and data paths in the parameter section at the beginning of the script.
4. Run the script from Step 1 onward.

The script is designed to be executed sequentially:

```text
Step 1 → Step 2 → Step 3 → Step 4
```

Users should update the file paths according to the local storage locations of the input data.

## Data Availability

The data sources used in this workflow are described in the associated study:

> *Mapping Pharmaceutical Risks in China’s Surface Water with Machine Learning: Insights into Multi-Risk Overlap*

Please refer to the manuscript and its Supporting Information for details on pharmaceutical concentration records, sampling locations, predictor variables, and external data sources.

Some input data may be subject to third-party access conditions and are therefore not included in this repository.

## Citation

Citation information will be added after publication of the associated study.

## Notes

ERY is used as an example compound in this repository. The same analytical framework can be adapted for other pharmaceuticals by updating the input data, predictor variables, and output file names.
