# ==============================================================================
# ERYTHROMYCIN (ERY) CONCENTRATION PREDICTION WORKFLOW
# ==============================================================================
#
# This script contains four steps:
#   Step 1. Preliminary experiment based on six machine-learning models
#   Step 2. Feature selection using backward stepwise random forest
#   Step 3. Random forest hyperparameter analysis
#   Step 4. Spatial prediction of annual surface-water ERY concentrations
#
# ==============================================================================


# ==============================================================================
# 0. PROJECT PATHS: MODIFY THIS SECTION ONLY IF NECESSARY
# ==============================================================================

PROJECT_DIR <- "."
DATA_DIR <- file.path(PROJECT_DIR, "data")
RESULTS_DIR <- file.path(PROJECT_DIR, "results")

# Tabular input data
ERY_XLSX <- file.path(DATA_DIR, "ERY.xlsx")

# Output directories
STEP1_OUT_DIR <- file.path(RESULTS_DIR, "step1_preliminary_models")
STEP2_OUT_DIR <- file.path(RESULTS_DIR, "step2_feature_selection")
STEP3_OUT_DIR <- file.path(RESULTS_DIR, "step3_hyperparameter_analysis")
STEP4_OUT_DIR <- file.path(RESULTS_DIR, "step4_spatial_prediction")
FINAL_MODEL_DIR <- file.path(RESULTS_DIR, "final_model")
FINAL_MODEL_FILE <- file.path(FINAL_MODEL_DIR, "best_rf_model_ERY_final.rds")

# Spatial input directories used in Step 4
SPATIAL_DIR <- file.path(DATA_DIR, "spatial")
WATER_FILE <- file.path(SPATIAL_DIR, "water", "water_inland.shp")
GDP_DIR <- file.path(SPATIAL_DIR, "gdp")
POI_NLMY_DIR <- file.path(SPATIAL_DIR, "poi_nlmy")
POI_HOSPITAL_DIR <- file.path(SPATIAL_DIR, "poi_hospital")
BOUNDARY_DIR <- file.path(SPATIAL_DIR, "boundaries")
PRECIPITATION_DIR <- file.path(SPATIAL_DIR, "climate", "precipitation")
TEMPERATURE_DIR <- file.path(SPATIAL_DIR, "climate", "temperature")
WATER_QUALITY_DIR <- file.path(SPATIAL_DIR, "water_quality")

# Create output directories if they do not already exist.
dir.create(STEP1_OUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(STEP2_OUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(STEP3_OUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(STEP4_OUT_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(FINAL_MODEL_DIR, recursive = TRUE, showWarnings = FALSE)


# ==============================================================================
# STEP 1. PRELIMINARY EXPERIMENT BASED ON SIX MACHINE-LEARNING MODELS
# ==============================================================================
#
# Candidate models:
#   1. Decision Tree (rpart)
#   2. Random Forest (rf)
#   3. Gradient Boosting Decision Tree (gbm)
#   4. K-Nearest Neighbors (knn)
#   5. Support Vector Regression (svmRadial)
#   6. Extreme Gradient Boosting (xgbTree)
#
# All models use the same training/test split, cross-validation folds,
# evaluation metrics, and predictor variables.
# ==============================================================================


# ==============================================================================
# 1.1 PARAMETERS
# ==============================================================================

target <- "con"

features <- c(
  "temp", "pre", "landuse", "gdp", "pop", "nearest_dist_nlmy",
  "NO_DSC", "NO_RZCL", "NO_PIG", "NO_SHEET", "NO_SCP",
  "nearest_dist_hospital", "nearest_dist_yygs",
  "Cond", "DO", "pH", "TN", "TP", "Tur",
  "PI", "SI", "TI", "NO_WSJG", "NO_ZLRC",
  "PROB_BCSY", "PRODUCT_HXYY", "WWPT"
)

# Cross-validation settings
CV_K <- 5
CV_REPEATS <- 3

# Random seeds for reproducibility
SEED_SPLIT <- 42
SEED_FOLDS <- 2025

# Minimum frequency for each land-use category.
# Rare categories are merged into "Other" to avoid unseen factor levels
# in the independent test set.
MIN_COUNT_LANDUSE <- 5

# Output file
OUT_XLSX <- file.path(
  STEP1_OUT_DIR,
  "ERY_6Models_caret_results.xlsx"
)

# Enable parallel computing
USE_PARALLEL <- TRUE


# ==============================================================================
# 1.2 INSTALL AND LOAD REQUIRED PACKAGES
# ==============================================================================

packages <- c(
  "caret", "rpart", "randomForest", "gbm",
  "kernlab", "kknn", "xgboost", "Metrics", "openxlsx", "dplyr",
  "doParallel"
)

new_packages <- packages[
  !(packages %in% installed.packages()[, "Package"])
]

if (length(new_packages) > 0) {
  install.packages(new_packages)
}

invisible(
  lapply(packages, library, character.only = TRUE)
)


# ==============================================================================
# 1.3 ENABLE PARALLEL COMPUTING
# ==============================================================================

if (USE_PARALLEL) {
  n_cores <- max(1, parallel::detectCores() - 1)
  cl <- parallel::makeCluster(n_cores)
  doParallel::registerDoParallel(cl)
}


# ==============================================================================
# 1.4 LOAD AND PREPARE THE DATA
# ==============================================================================

# Load ERY data from the relative project path.
ERY <- openxlsx::read.xlsx(ERY_XLSX)
df <- ERY

# Check whether all required fields are available.
need_cols <- c(target, features)
missing_cols <- setdiff(need_cols, colnames(df))

if (length(missing_cols) > 0) {
  stop(
    "The ERY dataset is missing the following columns:\n",
    paste(missing_cols, collapse = ", ")
  )
}

df <- df[, need_cols]

# Convert variable types.
df$landuse <- as.factor(df$landuse)

# Convert numeric predictors into numeric variables.
# This step addresses character-format issues that may occur when importing
# data from Excel files.
num_predictors <- setdiff(features, "landuse")

df[num_predictors] <- lapply(
  df[num_predictors],
  function(x) as.numeric(as.character(x))
)

df[[target]] <- as.numeric(as.character(df[[target]]))

# Merge rare land-use categories into "Other".
lvl_tab <- table(df$landuse)
rare_lvls <- names(lvl_tab[lvl_tab < MIN_COUNT_LANDUSE])

if (length(rare_lvls) > 0) {
  df$landuse <- as.character(df$landuse)
  df$landuse[df$landuse %in% rare_lvls] <- "Other"
  df$landuse <- as.factor(df$landuse)
}

# Remove observations with missing values.
df <- na.omit(df)


# ==============================================================================
# 1.5 SPLIT THE DATA INTO TRAINING AND TEST SETS
# ==============================================================================

set.seed(SEED_SPLIT)

train_index <- caret::createDataPartition(
  df[[target]],
  p = 0.8,
  list = FALSE
)

train_df <- df[train_index, ]
test_df <- df[-train_index, ]

# Align land-use factor levels between the training and test sets.
train_df$landuse <- factor(train_df$landuse)
test_df$landuse <- factor(
  test_df$landuse,
  levels = levels(train_df$landuse)
)

if (any(is.na(test_df$landuse))) {
  stop(
    paste(
      "The test set contains land-use categories that are absent from the",
      "training set. Increase MIN_COUNT_LANDUSE or inspect the data split."
    )
  )
}


# ==============================================================================
# 1.6 CREATE DUMMY VARIABLES
# ==============================================================================

# Apply the same dummy-variable transformation to all candidate models.
# The target variable is excluded from this transformation.
dummies <- caret::dummyVars(
  ~ .,
  data = train_df[, features],
  fullRank = TRUE
)

X_train <- as.data.frame(
  predict(dummies, newdata = train_df[, features])
)

X_test <- as.data.frame(
  predict(dummies, newdata = test_df[, features])
)

y_train <- train_df[[target]]
y_test <- test_df[[target]]


# ==============================================================================
# 1.7 DEFINE CONSISTENT EVALUATION METRICS
# ==============================================================================

# The same R2 definition is used for cross-validation and test-set evaluation.
mySummary <- function(data, lev = NULL, model = NULL) {
  obs <- data$obs
  pred <- data$pred
  
  ss_res <- sum((obs - pred)^2)
  ss_tot <- sum((obs - mean(obs))^2)
  r2 <- 1 - ss_res / ss_tot
  
  rmse <- sqrt(mean((obs - pred)^2))
  mae <- mean(abs(obs - pred))
  
  c(R2 = r2, RMSE = rmse, MAE = mae)
}

calc_metrics <- function(obs, pred) {
  ss_res <- sum((obs - pred)^2)
  ss_tot <- sum((obs - mean(obs))^2)
  r2 <- 1 - ss_res / ss_tot
  
  rmse <- sqrt(mean((obs - pred)^2))
  mae <- mean(abs(obs - pred))
  
  c(R2 = r2, RMSE = rmse, MAE = mae)
}


# ==============================================================================
# 1.8 CREATE IDENTICAL CROSS-VALIDATION FOLDS FOR ALL MODELS
# ==============================================================================

set.seed(SEED_FOLDS)

folds <- caret::createMultiFolds(
  y_train,
  k = CV_K,
  times = CV_REPEATS
)

ctrl <- caret::trainControl(
  method = "repeatedcv",
  number = CV_K,
  repeats = CV_REPEATS,
  index = folds,
  summaryFunction = mySummary,
  savePredictions = "final",
  returnResamp = "final",
  allowParallel = TRUE,
  verboseIter = FALSE
)


# ==============================================================================
# 1.9 DEFINE THE HYPERPARAMETER GRIDS
# ==============================================================================

p <- ncol(X_train)

# 1. Decision Tree: complexity parameter
grid_rpart <- expand.grid(
  cp = 10^seq(-4, -1, length.out = 10)
)

# 2. Random Forest: number of candidate predictors sampled at each split
mtry_rf <- sort(
  unique(
    pmax(
      1,
      pmin(
        p,
        round(c(sqrt(p), p / 3, p / 2, 2 * p / 3))
      )
    )
  )
)

grid_rf <- expand.grid(mtry = mtry_rf)

# 3. Gradient Boosting Decision Tree
grid_gbm <- expand.grid(
  n.trees = c(200, 500, 1000),
  interaction.depth = c(1, 3, 5),
  shrinkage = c(0.01, 0.05),
  n.minobsinnode = c(5, 10)
)

# 4. K-Nearest Neighbors
grid_knn <- expand.grid(
  k = seq(3, 31, by = 2)
)

# 5. Support Vector Regression
set.seed(777)

sigma_est <- kernlab::sigest(
  as.matrix(X_train),
  frac = 1
)

sigma_vals <- 2^seq(
  log2(sigma_est[1]),
  log2(sigma_est[3]),
  length.out = 5
)

C_vals <- 2^seq(-2, 8, by = 2)

grid_svr <- expand.grid(
  sigma = sigma_vals,
  C = C_vals
)

# 6. Extreme Gradient Boosting
grid_xgb <- expand.grid(
  nrounds = c(200, 500, 800),
  max_depth = c(3, 6, 9),
  eta = c(0.05, 0.1),
  gamma = 0,
  colsample_bytree = 0.8,
  min_child_weight = c(1, 5),
  subsample = 0.8
)


# ==============================================================================
# 1.10 TRAIN THE SIX MACHINE-LEARNING MODELS
# ==============================================================================

models <- list()

# Model 1: Decision Tree
set.seed(2001)

models$DecisionTree <- caret::train(
  x = X_train,
  y = y_train,
  method = "rpart",
  trControl = ctrl,
  tuneGrid = grid_rpart,
  metric = "RMSE"
)

# Model 2: Random Forest
set.seed(2002)

models$RandomForest <- caret::train(
  x = X_train,
  y = y_train,
  method = "rf",
  trControl = ctrl,
  tuneGrid = grid_rf,
  metric = "RMSE",
  ntree = 500
)

# Model 3: Gradient Boosting Decision Tree
# The original seed value has been retained to preserve reproducibility.
set.seed(2004)

models$GBDT <- caret::train(
  x = X_train,
  y = y_train,
  method = "gbm",
  trControl = ctrl,
  tuneGrid = grid_gbm,
  metric = "RMSE",
  verbose = FALSE
)

# Model 4: K-Nearest Neighbors
# Standardization is required for distance-based models.
set.seed(2005)

models$KNN <- caret::train(
  x = X_train,
  y = y_train,
  method = "knn",
  trControl = ctrl,
  tuneGrid = grid_knn,
  metric = "RMSE",
  preProcess = c("center", "scale")
)

# Model 5: Support Vector Regression
# Standardization is recommended for kernel-based models.
set.seed(2006)

models$SVR <- caret::train(
  x = X_train,
  y = y_train,
  method = "svmRadial",
  trControl = ctrl,
  tuneGrid = grid_svr,
  metric = "RMSE",
  preProcess = c("center", "scale")
)

# Model 6: Extreme Gradient Boosting
set.seed(2007)

models$XGBoost <- caret::train(
  x = X_train,
  y = y_train,
  method = "xgbTree",
  trControl = ctrl,
  tuneGrid = grid_xgb,
  metric = "RMSE",
  verbose = 0,
  nthread = max(1, parallel::detectCores() - 1)
)


# ==============================================================================
# 1.11 SUMMARIZE CROSS-VALIDATION PERFORMANCE
# ==============================================================================

# Summarize the mean and standard deviation of the cross-validation metrics
# corresponding to the optimal hyperparameter combination for each model.
cv_mean_sd_one <- function(model, model_name) {
  res <- model$resample
  
  data.frame(
    Model = model_name,
    R2_mean = mean(res$R2, na.rm = TRUE),
    R2_sd = sd(res$R2, na.rm = TRUE),
    RMSE_mean = mean(res$RMSE, na.rm = TRUE),
    RMSE_sd = sd(res$RMSE, na.rm = TRUE),
    MAE_mean = mean(res$MAE, na.rm = TRUE),
    MAE_sd = sd(res$MAE, na.rm = TRUE),
    stringsAsFactors = FALSE
  )
}

cv_summary <- dplyr::bind_rows(
  lapply(
    names(models),
    function(nm) {
      cv_mean_sd_one(models[[nm]], nm)
    }
  )
) %>%
  dplyr::arrange(RMSE_mean)


# ==============================================================================
# 1.12 EVALUATE THE MODELS ON THE INDEPENDENT TEST SET
# ==============================================================================

test_metrics <- dplyr::bind_rows(
  lapply(
    names(models),
    function(nm) {
      pred <- predict(models[[nm]], newdata = X_test)
      met <- calc_metrics(y_test, pred)
      
      data.frame(
        Model = nm,
        R2 = as.numeric(met["R2"]),
        RMSE = as.numeric(met["RMSE"]),
        MAE = as.numeric(met["MAE"]),
        stringsAsFactors = FALSE
      )
    }
  )
) %>%
  dplyr::arrange(RMSE)


# ==============================================================================
# 1.13 EXTRACT THE OPTIMAL HYPERPARAMETERS
# ==============================================================================

best_tune <- dplyr::bind_rows(
  lapply(
    names(models),
    function(nm) {
      bt <- models[[nm]]$bestTune
      bt$Model <- nm
      bt$Method <- models[[nm]]$method
      bt
    }
  )
) %>%
  dplyr::relocate(Model, Method)


# ==============================================================================
# 1.14 EXTRACT THE COMPLETE HYPERPARAMETER-TUNING RESULTS
# ==============================================================================

tuning_results <- dplyr::bind_rows(
  lapply(
    names(models),
    function(nm) {
      out <- models[[nm]]$results
      out$Model <- nm
      out$Method <- models[[nm]]$method
      out
    }
  )
) %>%
  dplyr::relocate(Model, Method)


# ==============================================================================
# 1.15 EXPORT THE RESULTS
# ==============================================================================

openxlsx::write.xlsx(
  x = list(
    CV_Mean_SD_BestTune = cv_summary,
    Test_Metrics = test_metrics,
    Best_Hyperparameters = best_tune,
    Tuning_Results_All = tuning_results
  ),
  file = OUT_XLSX,
  overwrite = TRUE
)

cat("\n===== CV Summary: Ranked by RMSE_mean =====\n")
print(cv_summary)

cat("\n===== Test Metrics: Ranked by RMSE =====\n")
print(test_metrics)

cat("\nResults exported to: ", OUT_XLSX, "\n")

# Stop the cluster after completing Step 1.
if (USE_PARALLEL) {
  parallel::stopCluster(cl)
}


# ==============================================================================
# STEP 2. FEATURE SELECTION USING BACKWARD STEPWISE RANDOM FOREST
# ==============================================================================


# ==============================================================================
# 2.1 LOAD REQUIRED PACKAGES AND DATA
# ==============================================================================

library(openxlsx)
library(caret)
library(corrplot)
library(ranger)

data <- openxlsx::read.xlsx(ERY_XLSX)
data <- na.omit(data)

target <- "con"

features <- c(
  "temp", "pre", "landuse", "gdp", "pop",
  "nearest_dist_hospital", "nearest_dist_nlmy", "nearest_dist_yygs",
  "Cond", "DO", "pH", "TN", "TP", "Tur",
  "PI", "SI", "TI", "NO_WSJG", "NO_ZLRC", "PROB_BCSY",
  "NO_DSC", "NO_RZCL", "NO_PIG", "NO_SHEET", "NO_SCP",
  "PRODUCT_HXYY", "WWPT"
)

df <- data[, c(target, features)]


# ==============================================================================
# 2.2 CALCULATE SAMPLE WEIGHTS
# ==============================================================================

# Retain the original sample-weight calculation.
weights <- 1 / (rank(df[[target]]) / nrow(df))
weights <- weights / mean(weights)


# ==============================================================================
# 2.3 DEFINE HELPER FUNCTIONS
# ==============================================================================

# Create repeated K-fold indices.
make_folds <- function(y, k = 10, repeats = 3, seed = 42) {
  fs <- list()
  set.seed(seed)
  
  for (r in seq_len(repeats)) {
    f <- createFolds(y, k = k, returnTrain = FALSE)
    
    for (i in seq_along(f)) {
      fs[[length(fs) + 1]] <- f[[i]]
    }
  }
  
  fs
}

# Evaluate a given feature subset using repeated cross-validation.
# Return RMSE and R2 values for the optimal mtry value.
cv_rf_metrics <- function(
    df,
    y_name,
    feats,
    folds,
    case_weights,
    num.trees = 600,
    min.node.size = 5,
    seed = 42) {
  
  stopifnot(length(feats) >= 1)
  
  p <- length(feats)
  
  mtry_grid <- unique(
    pmax(
      1,
      c(
        floor(sqrt(p)),
        floor(log2(p)),
        ceiling(p / 3),
        p
      )
    )
  )
  
  mtry_grid <- mtry_grid[mtry_grid <= p]
  
  best <- list(
    rmse = Inf,
    r2 = NA,
    mtry = NA
  )
  
  for (m in mtry_grid) {
    preds <- numeric(0)
    truth <- numeric(0)
    
    for (te in folds) {
      tr <- setdiff(seq_len(nrow(df)), te)
      
      dtr <- df[tr, c(y_name, feats), drop = FALSE]
      dte <- df[te, c(y_name, feats), drop = FALSE]
      wtr <- case_weights[tr]
      
      set.seed(seed)
      
      fit <- ranger(
        formula = as.formula(paste(y_name, "~ .")),
        data = dtr,
        num.trees = num.trees,
        mtry = m,
        min.node.size = min.node.size,
        case.weights = wtr,
        respect.unordered.factors = "order",
        seed = seed
      )
      
      pr <- predict(fit, data = dte)$predictions
      
      preds <- c(preds, pr)
      truth <- c(truth, dte[[y_name]])
    }
    
    rmse <- sqrt(mean((preds - truth)^2))
    
    r2 <- 1 -
      sum((preds - truth)^2) /
      sum((truth - mean(truth))^2)
    
    if (rmse < best$rmse) {
      best <- list(
        rmse = rmse,
        r2 = r2,
        mtry = m
      )
    }
  }
  
  best
}

# Apply backward stepwise feature selection.
backward_stepwise_rf <- function(
    df,
    y_name,
    candidates,
    folds,
    case_weights,
    tol_rel = 0.005,
    min_features = 1,
    num.trees = 600,
    min.node.size = 5,
    seed = 42) {
  
  selected <- candidates
  
  base <- cv_rf_metrics(
    df,
    y_name,
    selected,
    folds,
    case_weights,
    num.trees = num.trees,
    min.node.size = min.node.size,
    seed = seed
  )
  
  best_rmse <- base$rmse
  
  trace <- data.frame(
    step = 0,
    action = "init",
    feature = "",
    p = length(selected),
    mtry = base$mtry,
    rmse = best_rmse,
    r2 = base$r2,
    stringsAsFactors = FALSE
  )
  
  step <- 0
  
  repeat {
    if (length(selected) <= min_features) {
      break
    }
    
    # Attempt to remove each feature individually.
    best_drop <- NULL
    
    best_res <- list(
      rmse = Inf,
      r2 = NA,
      mtry = NA
    )
    
    for (v in selected) {
      feats <- setdiff(selected, v)
      
      res <- cv_rf_metrics(
        df,
        y_name,
        feats,
        folds,
        case_weights,
        num.trees = num.trees,
        min.node.size = min.node.size,
        seed = seed
      )
      
      if (res$rmse < best_res$rmse) {
        best_res <- res
        best_drop <- v
      }
    }
    
    # Retain the original relative-improvement threshold.
    if (best_res$rmse < best_rmse * (1 - tol_rel)) {
      selected <- setdiff(selected, best_drop)
      best_rmse <- best_res$rmse
      step <- step + 1
      
      trace <- rbind(
        trace,
        data.frame(
          step = step,
          action = "drop",
          feature = best_drop,
          p = length(selected),
          mtry = best_res$mtry,
          rmse = best_res$rmse,
          r2 = best_res$r2,
          stringsAsFactors = FALSE
        )
      )
    } else {
      break
    }
  }
  
  list(
    selected = selected,
    best_rmse = best_rmse,
    trace = trace
  )
}


# ==============================================================================
# 2.4 RUN BACKWARD STEPWISE FEATURE SELECTION
# ==============================================================================

set.seed(42)

folds <- make_folds(
  df[[target]],
  k = 10,
  repeats = 3,
  seed = 42
)

bwd <- backward_stepwise_rf(
  df = df,
  y_name = target,
  candidates = features,
  folds = folds,
  case_weights = weights,
  tol_rel = 0.005,
  min_features = 1,
  num.trees = 600,
  min.node.size = 5,
  seed = 42
)

best_features <- bwd$selected

cat(
  "=== Features retained after backward stepwise selection (",
  length(best_features),
  ") ===\n",
  sep = ""
)

print(best_features)


# ==============================================================================
# 2.5 OPTIONAL MULTICOLLINEARITY CHECK
# ==============================================================================

# Retain the original correlation-pruning logic.
final_features <- best_features

if (length(best_features) >= 2) {
  corr_matrix <- cor(
    scale(df[, best_features]),
    use = "pairwise.complete.obs"
  )
  
  high_corr <- findCorrelation(
    corr_matrix,
    cutoff = 0.8
  )
  
  if (length(high_corr) > 0) {
    final_features <- best_features[-high_corr]
  }
}

cat(
  "=== Final features used for model development (",
  length(final_features),
  ") ===\n",
  sep = ""
)

print(final_features)


# ==============================================================================
# 2.6 EXPORT FEATURE-SELECTION RESULTS
# ==============================================================================

# 1. Performance trajectory plot
tiff(
  file.path(STEP2_OUT_DIR, "backward_performance_plot.tiff"),
  width = 1200,
  height = 1000,
  res = 330
)

plot(
  bwd$trace$p,
  bwd$trace$rmse,
  type = "b",
  pch = 19,
  xlab = "Number of features (p)",
  ylab = "CV RMSE",
  main = "Backward Stepwise Performance (10-fold x 3 repeats)"
)

grid()

text(
  bwd$trace$p,
  bwd$trace$rmse,
  labels = ifelse(
    bwd$trace$action == "drop",
    paste0("-", bwd$trace$feature),
    "init"
  ),
  pos = 3,
  cex = 0.7
)

dev.off()

# 2. Correlation heatmap for the final feature subset
if (length(final_features) >= 2) {
  corr_matrix_final <- cor(
    scale(df[, final_features]),
    use = "pairwise.complete.obs"
  )
  
  tiff(
    file.path(STEP2_OUT_DIR, "correlation_heatmap_backward.tiff"),
    width = 2000,
    height = 1800,
    res = 330
  )
  
  corrplot(
    corr_matrix_final,
    method = "color",
    tl.cex = 0.8
  )
  
  dev.off()
}

# 3. Train and save the final model based on the selected feature subset.
final_fit <- ranger(
  formula = as.formula(
    paste(target, "~", paste(final_features, collapse = " + "))
  ),
  data = df[, c(target, final_features), drop = FALSE],
  num.trees = 1000,
  mtry = max(1, floor(sqrt(length(final_features)))),
  min.node.size = 5,
  importance = "permutation",
  case.weights = weights,
  respect.unordered.factors = "order",
  seed = 42
)

saveRDS(
  final_fit,
  file.path(STEP2_OUT_DIR, "best_rf_model_ERY_backward.rds")
)

vi <- sort(
  final_fit$variable.importance,
  decreasing = TRUE
)

print(head(vi, 20))

# ==============================================================================
# STEP 3. RANDOM FOREST HYPERPARAMETER ANALYSIS
# ==============================================================================


# ==============================================================================
# 3.1 LOAD REQUIRED PACKAGES AND DATA
# ==============================================================================

library(caret)
library(ranger)
library(writexl)
library(openxlsx)
library(Metrics)

pollution_data <- openxlsx::read.xlsx(ERY_XLSX)

# Retain the feature subset used in the original ERY hyperparameter analysis.
selected_vars <- c(
  "PROB_BCSY", "TI", "TP", "temp", "pre", "DO", "gdp",
  "PRODUCT_HXYY", "Cond", "WWPT", "NO_PIG", "pH", "PI",
  "nearest_dist_yygs", "NO_DSC", "NO_WSJG", "NO_SHEET",
  "TN", "pop", "Tur", "nearest_dist_hospital"
)

# Defensive check
stopifnot(
  all(selected_vars %in% names(pollution_data))
)


# ==============================================================================
# 3.2 SPLIT THE DATA INTO TRAINING AND TEST SETS
# ==============================================================================

set.seed(42)

train_index <- caret::createDataPartition(
  pollution_data$con,
  p = 0.8,
  list = FALSE
)

train_data <- pollution_data[train_index, ]
test_data <- pollution_data[-train_index, ]


# ==============================================================================
# 3.3 DEFINE THE HYPERPARAMETER SPACE
# ==============================================================================

n_estimators <- c(50, 100, 200)
max_depths <- c(3, 5, 7, 9)
min_node_sizes <- c(2, 4, 8)

p <- length(selected_vars)
mtry_values <- c(floor(sqrt(p)), floor(log2(p)))

# Alternative expanded parameter ranges retained for reference:
# n_estimators <- c(50, 100, 200, 300, 500)
# max_depths <- c(1, 2, 3, 5, 7, 9, 11)
# min_node_sizes <- c(2, 4, 8, 16)
# p <- length(selected_vars)
# mtry_values <- c(floor(sqrt(p)), floor(log2(p)), floor(p / 3), floor(p / 4))


# ==============================================================================
# 3.4 DEFINE CROSS-VALIDATION CONTROL
# ==============================================================================

# Apply 10-fold cross-validation and explicitly disable parallel computing.
train_control <- trainControl(
  method = "cv",
  number = 10,
  verboseIter = FALSE,
  allowParallel = FALSE
)


# ==============================================================================
# 3.5 RUN GRID SEARCH USING THE TRAINING SET ONLY
# ==============================================================================

results <- data.frame()
best_cv_rmse <- Inf
best_model <- NULL
best_params <- list()

set.seed(42)

for (ntree in n_estimators) {
  for (maxdepth in max_depths) {
    tunegrid <- expand.grid(
      mtry = mtry_values,
      min.node.size = min_node_sizes,
      splitrule = "variance"
    )
    
    fit <- caret::train(
      x = train_data[, selected_vars, drop = FALSE],
      y = train_data$con,
      method = "ranger",
      trControl = train_control,
      tuneGrid = tunegrid,
      num.trees = ntree,
      max.depth = maxdepth,
      importance = "impurity",
      metric = "RMSE"
    )
    
    # Identify the optimal row within the cross-validation results.
    best_row_idx <- which.min(fit$results$RMSE)
    best_row <- fit$results[best_row_idx, , drop = FALSE]
    cv_rmse <- best_row$RMSE
    
    # Select the optimal model according to cross-validation RMSE.
    if (cv_rmse < best_cv_rmse) {
      best_cv_rmse <- cv_rmse
      best_model <- fit
      
      best_params <- c(
        fit$bestTune,
        list(
          num.trees = ntree,
          max.depth = maxdepth
        )
      )
    }
    
    # Record cross-validation performance for each parameter combination.
    results <- rbind(
      results,
      data.frame(
        n_estimators = ntree,
        max_depth = maxdepth,
        min_node_size = best_row$min.node.size,
        mtry = best_row$mtry,
        RMSE_CV = best_row$RMSE,
        Rsquared_CV = best_row$Rsquared,
        MAE_CV = best_row$MAE
      )
    )
  }
}


# ==============================================================================
# 3.6 EVALUATE THE OPTIMAL MODEL ON THE TEST SET ONCE
# ==============================================================================

# The independent test set is not used for model selection.
pred_test <- predict(
  best_model,
  test_data[, selected_vars, drop = FALSE]
)

r2_test <- caret::R2(
  pred_test,
  test_data$con
)

rmse_test <- Metrics::rmse(
  test_data$con,
  pred_test
)

mae_test <- Metrics::mae(
  test_data$con,
  pred_test
)

print(
  list(
    best_params = best_params,
    cv_rmse_best = best_cv_rmse,
    r2_test = r2_test,
    rmse_test = rmse_test,
    mae_test = mae_test
  )
)


# ==============================================================================
# 3.7 EXPORT HYPERPARAMETER-ANALYSIS RESULTS
# ==============================================================================

writexl::write_xlsx(
  results,
  file.path(
    STEP3_OUT_DIR,
    "rf_gridsearch_results_ERY.xlsx"
  )
)

saveRDS(
  best_model,
  file.path(
    STEP3_OUT_DIR,
    "best_rf_model_ERY.rds"
  )
)


# ==============================================================================
# STEP 4. SPATIAL PREDICTION OF ANNUAL SURFACE-WATER ERY CONCENTRATIONS
# ==============================================================================


# ==============================================================================
# 4.1 LOAD REQUIRED PACKAGES AND THE TRAINED MODEL
# ==============================================================================

library(terra)
library(sf)
library(FNN)
library(dplyr)

# Load the finalized model used for spatial prediction.
# To reproduce the original prediction results exactly, place the same finalized
# model file used in the original analysis at FINAL_MODEL_FILE.
best_rf_model <- readRDS(FINAL_MODEL_FILE)


# ==============================================================================
# 4.2 DEFINE COMMON PARAMETERS
# ==============================================================================

years <- 2010:2022
months <- 1:12

albers_crs <- paste0(
  "+proj=aea +lat_1=15 +lat_2=65 +lat_0=30 +lon_0=95 ",
  "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
)

# The GDP raster has been projected to EPSG:4326.
target_crs <- "EPSG:4326"

# Read the water-system vector layer and transform it to the prediction CRS.
water <- vect(WATER_FILE) |>
  project(target_crs)

summary_df <- data.frame(
  year = integer(),
  max_month = integer(),
  max_month_mean = double()
)


# ==============================================================================
# 4.3 RUN ANNUAL AND MONTHLY SPATIAL PREDICTIONS
# ==============================================================================

for (yr in years) {
  cat("Processing year: ", yr, "\n", sep = "")
  
  # Store the 12 monthly prediction rasters within the water-system extent.
  con_rasters <- list()
  
  # ---------------------------------------------------------------------------
  # 4.3.1 Load annual GDP data
  # ---------------------------------------------------------------------------
  
  gdp_raster <- rast(
    file.path(
      GDP_DIR,
      paste0("gdp_", yr, ".tif")
    )
  ) |>
    project(target_crs)
  
  gdp_df <- as.data.frame(
    gdp_raster,
    xy = TRUE,
    na.rm = TRUE
  )
  
  colnames(gdp_df) <- c(
    "lon",
    "lat",
    "gdp"
  )
  
  # ---------------------------------------------------------------------------
  # 4.3.2 Calculate distances to the nearest medical institutions
  # ---------------------------------------------------------------------------
  
  poi_file_nlmy <- file.path(
    POI_NLMY_DIR,
    paste0(yr, ".shp")
  )
  
  poi_sf_nlmy <- st_read(
    poi_file_nlmy,
    quiet = TRUE
  ) %>%
    st_cast("POINT") %>%
    st_transform(albers_crs)
  
  poi_file_hospital <- file.path(
    POI_HOSPITAL_DIR,
    paste0(yr, ".shp")
  )
  
  poi_sf_hospital <- st_read(
    poi_file_hospital,
    quiet = TRUE
  ) %>%
    st_cast("POINT") %>%
    st_transform(albers_crs)
  
  # Transform GDP raster points from WGS84 to the Albers projection.
  grid_points_sf <- st_as_sf(
    gdp_df,
    coords = c("lon", "lat"),
    crs = 4326
  ) %>%
    st_transform(albers_crs)
  
  # Calculate nearest-neighbour distances.
  grid_mat <- st_coordinates(grid_points_sf)
  poi_mat_nlmy <- st_coordinates(poi_sf_nlmy)
  poi_mat_hospital <- st_coordinates(poi_sf_hospital)
  
  nn_result_nlmy <- get.knnx(
    poi_mat_nlmy,
    grid_mat,
    k = 1
  )
  
  gdp_df$nearest_dist_nlmy <- nn_result_nlmy$nn.dist[, 1]
  
  nn_result_hospital <- get.knnx(
    poi_mat_hospital,
    grid_mat,
    k = 1
  )
  
  gdp_df$nearest_dist_hospital <- nn_result_hospital$nn.dist[, 1]
  
  # Transform raster points back to WGS84.
  grid_sf <- st_as_sf(
    gdp_df,
    coords = c("lon", "lat"),
    crs = 4326
  )
  
  # ---------------------------------------------------------------------------
  # 4.3.3 Join province-level and city-level predictors
  # ---------------------------------------------------------------------------
  
  province_sf <- st_read(
    file.path(
      BOUNDARY_DIR,
      paste0(yr, "_SHEN.shp")
    ),
    quiet = TRUE
  ) |>
    st_transform(st_crs(grid_sf))
  
  grid_sf <- st_join(
    grid_sf,
    province_sf[, c(
      "PROB_BC",
      "PROCUCT",
      "NO_SHEE",
      "NO_DSC",
      "TI",
      "NO_PIG"
    )]
  )
  
  city_sf <- st_read(
    file.path(
      BOUNDARY_DIR,
      paste0(yr, "_CITY.shp")
    ),
    quiet = TRUE
  ) |>
    st_transform(st_crs(grid_sf))
  
  grid_sf <- st_join(
    grid_sf,
    city_sf[, c("WWPT")]
  )
  
  # ---------------------------------------------------------------------------
  # 4.3.4 Run monthly predictions
  # ---------------------------------------------------------------------------
  
  for (m in months) {
    cat("  Processing month: ", m, "\n", sep = "")
    
    # Load precipitation data.
    pre_nc <- rast(
      file.path(
        PRECIPITATION_DIR,
        paste0("pre_", yr, ".nc")
      )
    )
    
    pre_layer <- pre_nc[[m]] |>
      project(target_crs)
    
    pre_values <- extract(
      pre_layer,
      st_coordinates(grid_sf)
    )
    
    grid_sf$pre <- pre_values[, 1]
    
    # Load temperature data.
    temp_nc <- rast(
      file.path(
        TEMPERATURE_DIR,
        paste0("tmp_", yr, ".nc")
      )
    )
    
    temp_layer <- temp_nc[[m]] |>
      project(target_crs)
    
    temp_values <- extract(
      temp_layer,
      st_coordinates(grid_sf)
    )
    
    grid_sf$temp <- temp_values[, 1]
    
    # Extract the nearest water-quality observation.
    extract_nearest_value <- function(grid_sf, wq_file, var_name) {
      wq_sf <- st_read(
        wq_file,
        quiet = TRUE
      ) |>
        st_transform(st_crs(grid_sf))
      
      wq_df <- wq_sf |>
        st_drop_geometry()
      
      nn_idx <- get.knnx(
        st_coordinates(wq_sf),
        st_coordinates(grid_sf),
        k = 1
      )$nn.index
      
      grid_sf[[var_name]] <- wq_df[[var_name]][nn_idx]
      
      return(grid_sf)
    }
    
    # Load monthly water-quality variables.
    grid_sf <- extract_nearest_value(
      grid_sf,
      file.path(
        WATER_QUALITY_DIR,
        "TN_by_month",
        paste0("wq_", yr, "_", sprintf("%02d", m), ".shp")
      ),
      "TN"
    )
    
    grid_sf <- extract_nearest_value(
      grid_sf,
      file.path(
        WATER_QUALITY_DIR,
        "DO_by_month",
        paste0("wq_", yr, "_", sprintf("%02d", m), ".shp")
      ),
      "DO"
    )
    
    grid_sf <- extract_nearest_value(
      grid_sf,
      file.path(
        WATER_QUALITY_DIR,
        "pH_by_month",
        paste0("wq_", yr, "_", sprintf("%02d", m), ".shp")
      ),
      "pH"
    )
    
    grid_sf <- extract_nearest_value(
      grid_sf,
      file.path(
        WATER_QUALITY_DIR,
        "Cond_by_month",
        paste0("wq_", yr, "_", sprintf("%02d", m), ".shp")
      ),
      "Cond"
    )
    
    grid_sf <- extract_nearest_value(
      grid_sf,
      file.path(
        WATER_QUALITY_DIR,
        "Tur_by_month",
        paste0("wq_", yr, "_", sprintf("%02d", m), ".shp")
      ),
      "Tur"
    )
    
    # Rename predictor variables to match the model input fields.
    predict_df <- st_drop_geometry(grid_sf) |>
      rename(
        PROB_BCSY = PROB_BC,
        PRODUCT_HXYY = PROCUCT,
        NO_SHEET = NO_SHEE
      )
    
    # Predict ERY concentrations.
    predict_df$con_pred <- predict(
      best_rf_model,
      newdata = predict_df
    )
    
    grid_sf$con_pred <- predict_df$con_pred
    
    # Convert national predictions to a raster.
    grid_vect <- vect(grid_sf)
    template_raster <- rast(gdp_raster)
    
    con_r_nat <- rasterize(
      grid_vect,
      template_raster,
      field = "con_pred",
      fun = "first"
    )
    
    # Retain predictions within the water-system extent only.
    con_r_crop <- crop(
      con_r_nat,
      water
    )
    
    con_r_water <- mask(
      con_r_crop,
      water
    )
    
    # Store the monthly water-system prediction raster.
    con_rasters[[m]] <- con_r_water
  }
  
  # ---------------------------------------------------------------------------
  # 4.3.5 Identify the month with the highest mean ERY concentration
  # ---------------------------------------------------------------------------
  
  # Combine the 12 monthly water-system rasters.
  con_stack <- rast(con_rasters)
  
  # Calculate monthly spatial mean concentrations within the water-system extent.
  month_means <- as.numeric(
    global(
      con_stack,
      fun = mean,
      na.rm = TRUE
    )[, 1]
  )
  
  # Replace NA values with -Inf to prevent which.max from returning NA.
  month_means[is.na(month_means)] <- -Inf
  
  # Identify the month with the highest spatial mean concentration.
  max_m_idx <- which.max(month_means)
  max_m <- months[max_m_idx]
  max_mean <- month_means[max_m_idx]
  
  # Extract the prediction raster for the selected month.
  con_max_month_r <- con_stack[[max_m_idx]]
  
  # ---------------------------------------------------------------------------
  # 4.3.6 Export the annual GeoTIFF
  # ---------------------------------------------------------------------------
  
  out_file <- file.path(
    STEP4_OUT_DIR,
    sprintf(
      "ery_pred_%d_maxMonth_m%02d_water.tif",
      yr,
      max_m
    )
  )
  
  writeRaster(
    con_max_month_r,
    out_file,
    overwrite = TRUE,
    datatype = "FLT4S",
    NAflag = -9999
  )
  
  summary_df <- rbind(
    summary_df,
    data.frame(
      year = yr,
      max_month = max_m,
      max_month_mean = max_mean
    )
  )
  
  cat(
    "Completed: ",
    yr,
    "; month with the highest mean concentration within the water-system extent = ",
    max_m,
    "; spatial mean concentration = ",
    round(max_mean, 6),
    "\n",
    sep = ""
  )
}


# ==============================================================================
# 4.4 EXPORT THE ANNUAL SUMMARY TABLE
# ==============================================================================

write.csv(
  summary_df,
  file.path(
    STEP4_OUT_DIR,
    "ery_pred_maxMonth_summary_water.csv"
  ),
  row.names = FALSE
)
