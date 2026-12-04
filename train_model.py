
"""
=========================================================
EDUPREDICT AI
PHASE 3: MACHINE LEARNING TRAINING ENGINE
=========================================================

Models:
1. Random Forest Classifier - Model A
2. Logistic Regression - Model A
3. Random Forest Classifier - Model B
4. Logistic Regression - Model B
5. Random Forest Regressor - Model B

Outputs:
- Trained Joblib pipelines
- Classification metrics
- Regression metrics
- Confusion matrices
- Test predictions
- Model metadata

No final examination target leakage.
=========================================================
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.pipeline import Pipeline

from preprocessing import (
    load_dataset,
    generate_risk_labels,
    build_preprocessor,
    prepare_training_data,
    MODEL_A_FEATURES,
    MODEL_B_FEATURES,
    RISK_CLASSES,
    TARGET_COLUMN
)


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset"

MODELS_DIR = BASE_DIR / "models"

MODELS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42


# =====================================================
# 2. CREATE MODEL PIPELINE
# =====================================================

def create_classifier(
    model_type,
    feature_columns
):

    preprocessor = build_preprocessor(
        feature_columns
    )

    if model_type == "random_forest":

        classifier = RandomForestClassifier(
            n_estimators=350,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    elif model_type == "logistic_regression":

        classifier = LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=RANDOM_STATE
        )

    else:

        raise ValueError(
            f"Unknown classifier: {model_type}"
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    return pipeline


# =====================================================
# 3. CREATE REGRESSION PIPELINE
# =====================================================

def create_regressor():

    preprocessor = build_preprocessor(
        MODEL_B_FEATURES
    )

    regressor = RandomForestRegressor(
        n_estimators=350,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ]
    )

    return pipeline


# =====================================================
# 4. CLASSIFICATION EVALUATION
# =====================================================

def evaluate_classifier(
    model,
    X_test,
    y_test,
    model_name
):

    predictions = model.predict(X_test)

    metrics = {

        "model": model_name,

        "accuracy": float(
            accuracy_score(
                y_test,
                predictions
            )
        ),

        "precision_macro": float(
            precision_score(
                y_test,
                predictions,
                labels=RISK_CLASSES,
                average="macro",
                zero_division=0
            )
        ),

        "recall_macro": float(
            recall_score(
                y_test,
                predictions,
                labels=RISK_CLASSES,
                average="macro",
                zero_division=0
            )
        ),

        "f1_macro": float(
            f1_score(
                y_test,
                predictions,
                labels=RISK_CLASSES,
                average="macro",
                zero_division=0
            )
        )
    }

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=RISK_CLASSES
    )

    report = classification_report(
        y_test,
        predictions,
        labels=RISK_CLASSES,
        output_dict=True,
        zero_division=0
    )

    print("\n" + "=" * 60)

    print(f"MODEL EVALUATION: {model_name}")

    print("=" * 60)

    print(
        f"Accuracy:  {metrics['accuracy']:.4f}"
    )

    print(
        f"Precision: {metrics['precision_macro']:.4f}"
    )

    print(
        f"Recall:    {metrics['recall_macro']:.4f}"
    )

    print(
        f"F1 Score:  {metrics['f1_macro']:.4f}"
    )

    print("\nConfusion Matrix:")

    print(
        pd.DataFrame(
            matrix,
            index=RISK_CLASSES,
            columns=RISK_CLASSES
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=RISK_CLASSES,
            zero_division=0
        )
    )

    return {
        "metrics": metrics,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "predictions": predictions.tolist()
    }


# =====================================================
# 5. REGRESSION EVALUATION
# =====================================================

def evaluate_regressor(
    model,
    X_test,
    y_test
):

    predictions = model.predict(X_test)

    predictions = np.clip(
        predictions,
        0,
        100
    )

    metrics = {

        "mae": float(
            mean_absolute_error(
                y_test,
                predictions
            )
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    y_test,
                    predictions
                )
            )
        ),

        "r2_score": float(
            r2_score(
                y_test,
                predictions
            )
        )
    }

    print("\n" + "=" * 60)

    print("REGRESSION MODEL EVALUATION")

    print("=" * 60)

    print(
        f"MAE:  {metrics['mae']:.4f}"
    )

    print(
        f"RMSE: {metrics['rmse']:.4f}"
    )

    print(
        f"R2:   {metrics['r2_score']:.4f}"
    )

    return {
        "metrics": metrics,
        "predictions": predictions.tolist()
    }


# =====================================================
# 6. SAVE CLASSIFICATION METRICS
# =====================================================

def save_classification_results(results):

    records = [
        result["metrics"]
        for result in results
    ]

    metrics_df = pd.DataFrame(records)

    metrics_df.to_csv(
        MODELS_DIR / "classification_metrics.csv",
        index=False
    )

    metrics_json = {
        result["metrics"]["model"]: {
            "metrics": result["metrics"],
            "confusion_matrix": result["confusion_matrix"],
            "classification_report": result[
                "classification_report"
            ]
        }
        for result in results
    }

    with open(
        MODELS_DIR / "classification_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics_json,
            file,
            indent=4
        )

    print("\nClassification results saved.")


# =====================================================
# 7. SAVE REGRESSION METRICS
# =====================================================

def save_regression_results(result):

    with open(
        MODELS_DIR / "regression_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result["metrics"],
            file,
            indent=4
        )

    print("Regression results saved.")


# =====================================================
# 8. SAVE TEST PREDICTIONS
# =====================================================

def save_test_predictions(
    df,
    test_idx,
    actual_risk,
    predicted_risk,
    actual_marks,
    predicted_marks
):

    output = pd.DataFrame({

        "student_id": (
            df.iloc[test_idx]["student_id"].values
        ),

        "student_name": (
            df.iloc[test_idx]["student_name"].values
        ),

        "course": (
            df.iloc[test_idx]["course"].values
        ),

        "attendance": (
            df.iloc[test_idx][
                "attendance_pct_estimated"
            ].values
        ),

        "actual_marks": actual_marks.values,

        "predicted_marks": np.round(
            predicted_marks,
            2
        ),

        "actual_risk": actual_risk.values,

        "predicted_risk": predicted_risk
    })

    output.to_csv(
        MODELS_DIR / "test_predictions.csv",
        index=False
    )

    print("Test predictions saved.")


# =====================================================
# 9. MAIN TRAINING FUNCTION
# =====================================================

def main():

    print("\n")

    print("=" * 65)

    print("EDUPREDICT AI - MACHINE LEARNING TRAINING")

    print("=" * 65)

    # -------------------------------------------------
    # Load dataset
    # -------------------------------------------------

    print("\n[1/7] Loading dataset...")

    df = load_dataset()

    print("Dataset loaded:", df.shape)

    # -------------------------------------------------
    # Prepare split and targets
    # -------------------------------------------------

    print("\n[2/7] Preparing training and testing data...")

    prepared = prepare_training_data()

    train_idx = prepared["train_idx"]

    test_idx = prepared["test_idx"]

    y_class = prepared["y_class"]

    y_regression = prepared["y_regression"]

    X_train_A = df.iloc[train_idx][
        MODEL_A_FEATURES
    ]

    X_test_A = df.iloc[test_idx][
        MODEL_A_FEATURES
    ]

    X_train_B = df.iloc[train_idx][
        MODEL_B_FEATURES
    ]

    X_test_B = df.iloc[test_idx][
        MODEL_B_FEATURES
    ]

    y_train_class = y_class.iloc[train_idx]

    y_test_class = y_class.iloc[test_idx]

    y_train_marks = y_regression.iloc[train_idx]

    y_test_marks = y_regression.iloc[test_idx]

    # -------------------------------------------------
    # Train classification models
    # -------------------------------------------------

    print("\n[3/7] Training classification models...")

    model_configurations = [

        (
            "Random Forest Model A",
            "random_forest",
            MODEL_A_FEATURES,
            X_train_A,
            X_test_A
        ),

        (
            "Logistic Regression Model A",
            "logistic_regression",
            MODEL_A_FEATURES,
            X_train_A,
            X_test_A
        ),

        (
            "Random Forest Model B",
            "random_forest",
            MODEL_B_FEATURES,
            X_train_B,
            X_test_B
        ),

        (
            "Logistic Regression Model B",
            "logistic_regression",
            MODEL_B_FEATURES,
            X_train_B,
            X_test_B
        )
    ]

    classification_results = []

    trained_models = {}

    for (
        model_name,
        model_type,
        features,
        X_train,
        X_test
    ) in model_configurations:

        print("\nTraining:", model_name)

        model = create_classifier(
            model_type,
            features
        )

        model.fit(
            X_train,
            y_train_class
        )

        result = evaluate_classifier(
            model,
            X_test,
            y_test_class,
            model_name
        )

        result["model_name"] = model_name

        result["feature_columns"] = features

        classification_results.append(result)

        trained_models[model_name] = model

        safe_name = model_name.lower().replace(
            " ",
            "_"
        )

        joblib.dump(
            model,
            MODELS_DIR / f"{safe_name}.joblib"
        )

    # -------------------------------------------------
    # Compare classification models
    # -------------------------------------------------

    print("\n[4/7] Comparing classification models...")

    comparison = pd.DataFrame([
        result["metrics"]
        for result in classification_results
    ])

    comparison = comparison.sort_values(
        by="f1_macro",
        ascending=False
    )

    print("\nMODEL COMPARISON:")

    print(
        comparison.to_string(index=False)
    )

    best_model_name = comparison.iloc[0]["model"]

    best_model = trained_models[best_model_name]

    print("\nBest model by macro F1:", best_model_name)

    joblib.dump(
        best_model,
        MODELS_DIR / "best_classifier.joblib"
    )

    # -------------------------------------------------
    # Save classification metrics
    # -------------------------------------------------

    save_classification_results(
        classification_results
    )

    # -------------------------------------------------
    # Train regression model
    # -------------------------------------------------

    print("\n[5/7] Training marks regression model...")

    regressor = create_regressor()

    regressor.fit(
        X_train_B,
        y_train_marks
    )

    regression_result = evaluate_regressor(
        regressor,
        X_test_B,
        y_test_marks
    )

    joblib.dump(
        regressor,
        MODELS_DIR / "marks_regressor.joblib"
    )

    save_regression_results(
        regression_result
    )

    # -------------------------------------------------
    # Save best model metadata
    # -------------------------------------------------

    print("\n[6/7] Saving model metadata...")

    best_features = next(
        result["feature_columns"]
        for result in classification_results
        if result["model_name"] == best_model_name
    )

    metadata = {

        "project": "EduPredict AI",

        "best_classifier": best_model_name,

        "classification_target": "risk_level",

        "regression_target": TARGET_COLUMN,

        "risk_classes": RISK_CLASSES,

        "risk_thresholds": {
            "high_risk": "0-49",
            "medium_risk": "50-74",
            "low_risk": "75-100"
        },

        "classification_features": best_features,

        "regression_features": MODEL_B_FEATURES,

        "training_observations": int(len(train_idx)),

        "testing_observations": int(len(test_idx)),

        "split_method": "StratifiedGroupKFold",

        "random_state": RANDOM_STATE,

        "target_leakage_prevention": True,

        "synthetic_features_present": True
    }

    with open(
        MODELS_DIR / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # -------------------------------------------------
    # Save test predictions
    # -------------------------------------------------

    best_risk_predictions = best_model.predict(
        X_test_B[best_features]
    )

    predicted_marks = regression_result["predictions"]

    save_test_predictions(
        df=df,
        test_idx=test_idx,
        actual_risk=y_test_class,
        predicted_risk=best_risk_predictions,
        actual_marks=y_test_marks,
        predicted_marks=predicted_marks
    )

    # -------------------------------------------------
    # Completion
    # -------------------------------------------------

    print("\n[7/7] Training completed.")

    print("\n" + "=" * 65)

    print("EDUPREDICT AI - MODEL TRAINING COMPLETED")

    print("=" * 65)

    print("\nSaved models directory:")

    print(MODELS_DIR)

    print("\nGenerated files:")

    for file in sorted(MODELS_DIR.iterdir()):

        print(" -", file.name)

    print("\nBest classifier:", best_model_name)

    print("\nRegression MAE:", regression_result["metrics"]["mae"])

    print("\nAll models trained and saved successfully.")


# =====================================================
# 10. EXECUTION ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()
