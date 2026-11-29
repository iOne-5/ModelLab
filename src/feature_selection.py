# Imports 
import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, KFold

# ===========================FEATURE SELECTION===========================

# SUBSET SELECTION 
def forward_stepwise_selection(X: pd.DataFrame, y: pd.Series, tol: float=0.0001):

    # number of rows 
    n = len(y)

    remaining = list(X.columns)
    selected = [] # null model 

    current_score = float('inf')

    while remaining:
        scores_with_candidates = []
        for candidate in remaining:
            features = selected + [candidate]
            
            # Train the LinearRegression model
            model = LinearRegression().fit(X[features], y)
            # RSS score
            y_pred = model.predict(X[features])
            rss = np.sum((y - y_pred) ** 2)
            k = len(features) + 1

            # AIC score
            score = n * np.log(rss / n) + 2 * k
            # Add scores with features to list
            scores_with_candidates.append((score, candidate))
        
        # Pick the candidate with lowest AIC score
        best_new_score, best_candidate = min(scores_with_candidates, key = lambda x: x[0])

        # Early stop if adding feature no longer improves the score 
        if best_new_score + tol < current_score:
            remaining.remove(best_candidate)
            selected.append(best_candidate)
            current_score = best_new_score
        else:
            break
    
    return selected, current_score




def forward_stepwise_cv(X: pd.DataFrame, y: pd.Series, kf: KFold):
    remaining = list(X.columns)
    selected = []
    
    best_models = []  # Stores (num_features, features_list, cv_mse)

    # Outer loop: grow model size k = 1, 2, ..., p
    while remaining:
        rss_with_candidates = []
        
        # Inner loop: all candidates have size len(selected) + 1 -> compare using RSS
        for candidate in remaining:
            features = selected + [candidate]

            # Train LinearRegression model
            model = LinearRegression().fit(X[features], y)

            y_pred = model.predict(X[features])
            rss = np.sum((y - y_pred) ** 2)
            rss_with_candidates.append((rss, candidate))
        
        # Pick best model M_k for this feature count
        _, best_candidate = min(rss_with_candidates, key=lambda x: x[0])
        remaining.remove(best_candidate)
        selected.append(best_candidate)
        
        # Evaluate M_k using K-fold CV (neg_mean_squared_error -> negate to get positive MSE)
        cv_scores = cross_val_score(
            LinearRegression(), X[selected], y, cv=kf, scoring='neg_mean_squared_error'
        )
        cv_mse = -np.mean(cv_scores)
        best_models.append((len(selected), list(selected), cv_mse))
    
    # Pick the model size k with the lowest CV MSE
    best_k, best_features, best_cv_mse = min(best_models, key=lambda x: x[2])
    
    return best_features, best_cv_mse, best_models


def backward_stepwise_cv(X: pd.DataFrame, y: pd.Series, kf: KFold):
    selected = list(X.columns) # full model 
    best_models = []

    # Evaluate the full model M_p (all features) before dropping anything
    full_cv_scores = cross_val_score(
        LinearRegression(), X[selected], y, cv=kf, scoring='neg_mean_squared_error'
    )
    best_models.append((len(selected), list(selected), -np.mean(full_cv_scores)))

    while len(selected) > 1:
        rss_without_candidates = []
        for candidate in selected:
            features = [feature for feature in selected if feature != candidate]

            # Train LinearRegression model
            model = LinearRegression().fit(X[features], y) # -> p-1, p-2, ..., 1

            y_pred = model.predict(X[features])
            rss = np.sum((y - y_pred) ** 2)
            rss_without_candidates.append((rss, candidate))   

        # Pick the model with lowest rss
        _, worst_candidate = min(rss_without_candidates, key = lambda x: x[0])

        # Drop the feature whose removal yields the lowest RSS for size k-1 (best model M_k)
        selected.remove(worst_candidate)   

        # Evaluate M_k using K-fold CV (neg_mean_squared_error -> negate to get positive MSE)
        cv_scores = cross_val_score(
            LinearRegression(), X[selected], y, cv=kf, scoring='neg_mean_squared_error'
        )

        cv_mse = -np.mean(cv_scores)
        best_models.append((len(selected), list(selected), cv_mse))
    
    # Pick the model size k with the lowest CV MSE
    best_k, best_features, best_cv_mse = min(best_models, key=lambda x: x[2])
    
    return best_features, best_cv_mse, best_models

# =======================================================================


# SHRINKAGE METHODS: lasso regression (l1 regularization)

# |used absolute value.|  

# l2 regularization: ridge reg
# w**2 -> slow convergence. In limit coef will shink to 0. 

# reg shrinks coef toward 0. 
# faster covergence of important feat towards 0. 


# TASK0 -> FEATURE SELECTION (based on formula, use given methods, forward / backward / lasso) -> TRAIN MODEL (LINEAR REGRESSION)
# REPORT EVALUATION -> GET COEFFICIENTS
