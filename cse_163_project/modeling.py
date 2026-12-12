# Sahana Ganesan
# CSE 163 AB - Autumn 2026
# Lifestyle Factors and Cognitive Performance
# This file uses machine learning to predict cognitive scores
# and compares model performance across age groups.

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold, cross_validate
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

from eda import clean_data


def load_data():
    """
    Loads and merges the four NHANES datasets and returns
    the cleaned data used for predictive modeling.
    """
    cognitive = pd.read_sas("CFQ_H.xpt")
    sleep = pd.read_sas("SLQ_H.xpt")
    activity = pd.read_sas("PAQ_H.xpt")
    demographics = pd.read_sas("DEMO_H.xpt")

    # match the four datasets using the participant ID.
    merged = cognitive.merge(sleep, on="SEQN", how="inner")
    merged = merged.merge(activity, on="SEQN", how="inner")
    merged = merged.merge(demographics, on="SEQN", how="inner")

    data = clean_data(merged).copy()

    # Keep yes/no responses and encode them as 1/0 for modeling.
    data = data[data["PAQ650"].isin([1, 2])].copy()
    data["PAQ650"] = data["PAQ650"].map({1: 1, 2: 0})
    data["CFDDS"] = data["CFDDS"].round()

    return data


def evaluate_model(actual, predicted):
    """
    Returns a dictionary of MAE, RMSE, and R-squared using the
    actual and predicted cognitive scores.
    """
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted)
    }


def train_models(X_train, X_test, y_train, y_test):
    """
    Fits three models using X_train and y_train and evaluates them
    using X_test and y_test. Returns the models and a results DataFrame.
    """
    # The baseline predicts the training set mean for every participant.
    models = {
        "Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
    }

    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        results[name] = evaluate_model(y_test, predictions)

    results = pd.DataFrame(results).T

    print("\nModel performance:")
    print(results.round(3))

    return models, results


def plot_model_performance(results):
    """
    Saves a bar chart comparing MAE for each model in the results
    DataFrame.
    """
    plt.figure()
    plt.bar(results.index, results["MAE"])
    plt.ylabel("Mean absolute error (points)")
    plt.title("Prediction Error by Model")
    plt.tight_layout()
    plt.savefig("model_performance.png")
    plt.close()


def analyze_importance(model, X_test, y_test, name):
    """
    Uses the test features and scores to measure permutation importance
    for the given model. Prints the results and saves a plot using name.
    """
    # shuffle each predictor to measure how much the R-squared changes.
    importance = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=42,
        scoring="r2"
    )

    labels = ["Age", "Sleep Duration", "Physical Activity"]

    scores = pd.Series(
        importance.importances_mean,
        index=labels
    ).sort_values(ascending=False)

    print("\nFeature importance:", name)
    print(scores.round(4))

    plt.figure()
    scores.sort_values().plot(kind="barh")
    plt.xlabel("Decrease in R-squared")
    plt.title("Feature Importance: " + name)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(filename + "_importance.png")
    plt.close()


def compare_age_groups(models, X_test, y_test):
    """
    Compares MAE across age groups using the given models and test
    data. Saves a plot and returns a DataFrame of group errors.
    """
    results = X_test.copy()
    results["Actual"] = y_test

    # Group participants by age, with 70 and 80 starting new groups.
    results["Age Group"] = pd.cut(
        results["RIDAGEYR"],
        bins=[60, 70, 80, float("inf")],
        labels=["60-69", "70-79", "80+"],
        right=False
    )

    print("\nTest participants by age group:")
    print(results["Age Group"].value_counts().sort_index())

    errors = {}

    # Use the same test participants for each model comparison.
    for name, model in models.items():
        predictions = model.predict(X_test)
        results["Error"] = (
            results["Actual"] - predictions
        ).abs()

        errors[name] = results.groupby(
            "Age Group", observed=True
        )["Error"].mean()
    group_errors = pd.DataFrame(errors)
    group_errors.plot(kind="bar")

    print("\nMean absolute error by age group:")
    print(group_errors.round(3))

    plt.xlabel("Age group")
    plt.ylabel("Mean absolute error (points)")
    plt.title("Model Performance Across Age Groups")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("age_group_performance.png")
    plt.close()

    return group_errors


def compare_cross_validation(X, y):
    """
    compares models using five-fold cross-validation on features X
    and scores y. Saves a plot and returns mean scores and deviations.
    """
    folds = KFold(
        n_splits=5, shuffle=True, random_state=42
    )

    models = {
        "Baseline": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=42
        )
    }

    results = {}

    for name, model in models.items():
        scores = cross_validate(
            model, X, y, cv=folds,
            scoring=["neg_mean_absolute_error", "r2"]
        )

        # Scikit-learn returns negative MAE, so reverse the sign.
        mae = -scores["test_neg_mean_absolute_error"]

        results[name] = {
            "Mean MAE": mae.mean(),
            "MAE Std": mae.std(),
            "Mean R2": scores["test_r2"].mean(),
            "R2 Std": scores["test_r2"].std()
        }

    results = pd.DataFrame(results).T

    print("\nFive-fold cross-validation results:")
    print(results.round(3))

    plt.figure()
    plt.bar(
        results.index,
        results["Mean MAE"],
        yerr=results["MAE Std"],
        capsize=5
    )
    plt.ylabel("Mean absolute error (points)")
    plt.title("Five-Fold Cross-Validation Performance")
    plt.tight_layout()
    plt.savefig("cross_validation.png")
    plt.close()

    return results


def compare_feature_subsets(X, y):
    """
    Compares linear regression using different subsets of features X
    to predict scores y. Saves a plot and returns a results DataFrame.
    """
    subsets = {
        "Age Only": ["RIDAGEYR"],
        "Sleep Only": ["SLD010H"],
        "Activity Only": ["PAQ650"],
        "Age + Sleep": ["RIDAGEYR", "SLD010H"],
        "Age + Activity": ["RIDAGEYR", "PAQ650"],
        "Sleep + Activity": ["SLD010H", "PAQ650"],
        "All Features": ["RIDAGEYR", "SLD010H", "PAQ650"]
    }

    folds = KFold(
        n_splits=5, shuffle=True, random_state=42
    )

    results = {}

    # Use the same folds for each subset so comparisons are consistent.
    for name, features in subsets.items():
        scores = cross_validate(
            LinearRegression(),
            X[features],
            y,
            cv=folds,
            scoring=["neg_mean_absolute_error", "r2"]
        )

        results[name] = {
            "Mean MAE": -scores[
                "test_neg_mean_absolute_error"
            ].mean(),
            "Mean R2": scores["test_r2"].mean()
        }

    results = pd.DataFrame(results).T

    print("\nFeature subset comparison:")
    print(results.round(3))

    plt.figure(figsize=(8, 5))
    results["Mean R2"].sort_values().plot(kind="barh")
    plt.xlabel("Mean cross-validation R-squared")
    plt.title("Predictive Performance by Feature Subset")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    plt.savefig("feature_subsets.png")
    plt.close()

    return results


def analyze_residuals(models, X_test, y_test):
    """
    Uses the fitted linear regression model and test data to examine
    residuals. Saves two plots and returns mean residuals by age group.
    """
    predictions = models["Linear Regression"].predict(X_test)
    # Positive residuals indicate that the model underestimated the score.
    residuals = y_test - predictions

    print("\nResidual analysis:")
    print("Mean residual:", round(residuals.mean(), 3))
    print("Residual std:", round(residuals.std(), 3))

    plt.figure(figsize=(8, 5))
    plt.scatter(predictions, residuals, alpha=0.4)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted cognitive score")
    plt.ylabel("Residual (actual - predicted)")
    plt.title("Linear Regression Residual Analysis")
    plt.tight_layout()
    plt.savefig("residual_analysis.png")
    plt.close()

    results = X_test.copy()
    results["Residual"] = residuals

    results["Age Group"] = pd.cut(
        results["RIDAGEYR"],
        bins=[60, 70, 80, float("inf")],
        labels=["60-69", "70-79", "80+"],
        right=False
    )

    group_bias = results.groupby(
        "Age Group", observed=True
    )["Residual"].mean()

    print("\nMean residual by age group:")
    print(group_bias.round(3))

    plt.figure()
    group_bias.plot(kind="bar")
    plt.axhline(0, color="black", linestyle="--")
    plt.ylabel("Mean residual (points)")
    plt.title("Prediction Bias Across Age Groups")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("age_group_bias.png")
    plt.close()

    return group_bias


def main():
    """
    Loads the data, trains and evaluates predictive models,
    and analyzes feature importance and age group differences.
    """
    data = load_data()

    print("Number of participants:", len(data))

    features = ["RIDAGEYR", "SLD010H", "PAQ650"]

    X = data[features]
    y = data["CFDDS"]

    # Keep 20% of the data separate for final model evaluation.
    # Use a fixed random state to reproduce the results in my report.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training participants:", len(X_train))
    print("Testing participants:", len(X_test))

    models, results = train_models(
        X_train, X_test, y_train, y_test
    )

    plot_model_performance(results)

    for name in ["Linear Regression", "Random Forest"]:
        analyze_importance(
            models[name], X_test, y_test, name
        )

    compare_age_groups(models, X_test, y_test)
    # Run cross-validation on training data, not the held-out test set.
    compare_cross_validation(X_train, y_train)
    compare_feature_subsets(X_train, y_train)
    analyze_residuals(models, X_test, y_test)
    print("\nAll modeling graphs saved successfully.")


if __name__ == "__main__":
    main()
