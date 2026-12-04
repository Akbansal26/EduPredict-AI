
"""
=========================================================
EDUPREDICT AI - PHASE 4
SHAP EXPLAINABILITY ENGINE
=========================================================

Explains the saved best classification pipeline.

Outputs:
reports/shap/
    global_feature_importance.png
    shap_summary.png
    shap_beeswarm_<class>.png
    individual_waterfall.png
    global_importance.csv
    individual_explanation.csv
    explanation.json
    shap_run_metadata.json

SHAP values explain predicted class probabilities.
=========================================================
"""

from pathlib import Path
import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# =====================================================
# 1. PATHS AND SETTINGS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "shap"

MODEL_PATH = MODELS_DIR / "best_classifier.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
BACKGROUND_SAMPLES = 100
EXPLANATION_SAMPLES = 250


# =====================================================
# 2. LOAD METADATA
# =====================================================

def load_metadata():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata missing: {METADATA_PATH}"
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    features = metadata.get("classification_features")

    if not features:
        raise ValueError(
            "classification_features missing from metadata."
        )

    return metadata


# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model missing: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "named_steps"):
        raise TypeError(
            "Saved model is not an sklearn Pipeline."
        )

    required_steps = {"preprocessor", "classifier"}

    if not required_steps.issubset(model.named_steps):
        raise ValueError(
            "Pipeline must contain preprocessor and classifier."
        )

    return model


# =====================================================
# 4. LOAD COMPATIBLE DATASET
# =====================================================

def load_dataset(feature_columns):

    candidates = []

    for path in DATA_DIR.rglob("*.csv"):

        try:
            frame = pd.read_csv(path)

            if (
                not frame.empty
                and all(
                    col in frame.columns
                    for col in feature_columns
                )
            ):
                candidates.append(
                    (len(frame), path, frame)
                )

        except Exception as error:
            warnings.warn(
                f"Skipping {path.name}: {error}"
            )

    if not candidates:
        raise FileNotFoundError(
            "No CSV dataset contains all classifier features."
        )

    # Prefer the largest compatible dataset.
    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    _, selected_path, df = candidates[0]

    print("\nSelected dataset:", selected_path)

    return df


# =====================================================
# 5. PREPARE INPUT FEATURES
# =====================================================

def prepare_features(df, feature_columns):

    missing = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    X = df[feature_columns].copy()

    return X


# =====================================================
# 6. CONVERT SPARSE ARRAYS
# =====================================================

def to_dense(matrix):

    if hasattr(matrix, "toarray"):
        return matrix.toarray()

    return np.asarray(matrix)


# =====================================================
# 7. NORMALIZE SHAP OUTPUT
# =====================================================

def normalize_shap_values(explanation, expected_classes):

    values = explanation.values

    # Compatibility with older list-based SHAP output.
    if isinstance(values, list):
        values = np.stack(values, axis=-1)

    values = np.asarray(values)

    if values.ndim == 2:
        values = values[:, :, np.newaxis]

    if values.ndim != 3:
        raise ValueError(
            f"Unexpected SHAP dimensions: {values.shape}"
        )

    if values.shape[2] != expected_classes:
        raise ValueError(
            "SHAP class count does not match classifier classes."
        )

    base_values = np.asarray(
        explanation.base_values
    )

    if base_values.ndim == 1:
        base_values = np.repeat(
            base_values[:, np.newaxis],
            expected_classes,
            axis=1
        )

    if base_values.ndim == 0:
        base_values = np.full(
            (values.shape[0], expected_classes),
            float(base_values)
        )

    if base_values.shape != (
        values.shape[0],
        expected_classes
    ):
        raise ValueError(
            f"Unexpected SHAP base values shape: "
            f"{base_values.shape}"
        )

    return values, base_values


# =====================================================
# 8. CALCULATE SHAP VALUES
# =====================================================

def calculate_shap_values(
    model,
    X_background,
    X_explain
):

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Apply the already-fitted preprocessing pipeline.
    background_transformed = to_dense(
        preprocessor.transform(X_background)
    )

    explain_transformed = to_dense(
        preprocessor.transform(X_explain)
    )

    # Obtain encoded feature names.
    try:
        feature_names = list(
            preprocessor.get_feature_names_out()
        )
    except Exception:
        feature_names = [
            f"feature_{i}"
            for i in range(
                explain_transformed.shape[1]
            )
        ]

    if len(feature_names) != explain_transformed.shape[1]:
        raise ValueError(
            "Transformed feature names and feature dimensions differ."
        )

    # TreeExplainer explains class probabilities.
    explainer = shap.TreeExplainer(
        classifier,
        data=background_transformed,
        feature_perturbation="interventional",
        model_output="probability",
        feature_names=feature_names
    )

    explanation = explainer(
        explain_transformed
    )

    values, base_values = normalize_shap_values(
        explanation,
        len(classifier.classes_)
    )

    return (
        values,
        base_values,
        explain_transformed,
        feature_names
    )


# =====================================================
# 9. FIND HIGH-RISK CLASS
# =====================================================

def find_high_risk_index(classes):

    for index, class_name in enumerate(classes):

        if str(class_name).strip().lower() == "high risk":
            return index

    raise ValueError(
        "High Risk class not found in classifier classes: "
        f"{list(classes)}"
    )


# =====================================================
# 10. GLOBAL FEATURE IMPORTANCE
# =====================================================

def generate_global_importance(
    shap_values,
    feature_names,
    classes
):

    # Mean absolute contribution across all samples/classes.
    overall_importance = np.mean(
        np.abs(shap_values),
        axis=(0, 2)
    )

    # High Risk-specific contribution.
    high_index = find_high_risk_index(classes)

    high_risk_importance = np.mean(
        np.abs(shap_values[:, :, high_index]),
        axis=0
    )

    importance_df = pd.DataFrame({

        "feature": feature_names,

        "overall_mean_absolute_shap": overall_importance,

        "high_risk_mean_absolute_shap": high_risk_importance

    })

    importance_df = importance_df.sort_values(
        "high_risk_mean_absolute_shap",
        ascending=False
    )

    importance_df.to_csv(
        REPORT_DIR / "global_importance.csv",
        index=False
    )

    top_features = importance_df.head(15).sort_values(
        "high_risk_mean_absolute_shap"
    )

    plt.figure(figsize=(11, 7))

    plt.barh(
        top_features["feature"],
        top_features["high_risk_mean_absolute_shap"]
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.ylabel("Academic Features")

    plt.title(
        "Global Feature Importance - High Risk"
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "global_feature_importance.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

    return importance_df


# =====================================================
# 11. GLOBAL SUMMARY AND BEESWARM
# =====================================================

def generate_class_summary(
    shap_values,
    transformed_data,
    feature_names,
    classes
):

    high_index = find_high_risk_index(classes)

    # High Risk summary plot.
    plt.figure(figsize=(11, 7))

    shap.summary_plot(
        shap_values[:, :, high_index],
        transformed_data,
        feature_names=feature_names,
        show=False,
        plot_type="dot",
        max_display=15
    )

    plt.title(
        "SHAP Summary - High Risk Classification"
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "shap_summary.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

    # Generate separate beeswarm plots.
    for class_index, class_name in enumerate(classes):

        safe_name = (
            str(class_name)
            .lower()
            .replace(" ", "_")
        )

        plt.figure(figsize=(11, 7))

        shap.summary_plot(
            shap_values[:, :, class_index],
            transformed_data,
            feature_names=feature_names,
            show=False,
            max_display=15
        )

        plt.title(
            f"SHAP Contributions - {class_name}"
        )

        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / f"shap_beeswarm_{safe_name}.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close()


# =====================================================
# 12. INDIVIDUAL STUDENT EXPLANATION
# =====================================================

def generate_individual_report(
    model,
    df,
    original_row_index,
    sample_position,
    shap_values,
    base_values,
    transformed_data,
    feature_names
):

    classifier = model.named_steps["classifier"]

    classes = classifier.classes_

    selected_row = df.iloc[[original_row_index]]

    # Predict with the original trained pipeline.
    predicted_class = model.predict(
        selected_row[
            model.feature_names_in_
        ]
    )[0]

    probabilities = model.predict_proba(
        selected_row[
            model.feature_names_in_
        ]
    )[0]

    class_index = list(classes).index(
        predicted_class
    )

    row_values = shap_values[
        sample_position,
        :,
        class_index
    ]

    base_value = float(
        base_values[
            sample_position,
            class_index
        ]
    )

    row_data = transformed_data[
        sample_position
    ]

    contribution_df = pd.DataFrame({

        "feature": feature_names,

        "feature_value": row_data,

        "shap_contribution": row_values

    })

    contribution_df["absolute_contribution"] = (
        contribution_df["shap_contribution"].abs()
    )

    contribution_df = contribution_df.sort_values(
        "absolute_contribution",
        ascending=False
    )

    contribution_df.to_csv(
        REPORT_DIR / "individual_explanation.csv",
        index=False
    )

    # Probability additivity check.
    explained_probability = (
        base_value + np.sum(row_values)
    )

    actual_probability = float(
        probabilities[class_index]
    )

    additivity_error = abs(
        explained_probability - actual_probability
    )

    # Individual waterfall.
    individual_explanation = shap.Explanation(

        values=row_values,

        base_values=base_value,

        data=row_data,

        feature_names=feature_names

    )

    plt.figure(figsize=(11, 7))

    shap.plots.waterfall(
        individual_explanation,
        max_display=15,
        show=False
    )

    plt.title(
        f"Student Risk Explanation - {predicted_class}"
    )

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "individual_waterfall.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

    student_id = (
        str(df.iloc[original_row_index]["student_id"])
        if "student_id" in df.columns
        else None
    )

    report = {

        "student_id": student_id,

        "predicted_risk": str(predicted_class),

        "prediction_probabilities": {

            str(name): float(probability)

            for name, probability in zip(
                classes,
                probabilities
            )

        },

        "base_probability": base_value,

        "explained_probability": float(
            explained_probability
        ),

        "actual_model_probability": actual_probability,

        "additivity_error": float(
            additivity_error
        ),

        "top_contributing_features": (
            contribution_df.head(10).to_dict(
                orient="records"
            )
        )

    }

    with open(
        REPORT_DIR / "explanation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            default=str
        )

    print("\nINDIVIDUAL STUDENT EXPLANATION")
    print("=" * 55)

    print("Student ID:", student_id)
    print("Predicted risk:", predicted_class)

    print(
        "Prediction confidence:",
        f"{np.max(probabilities) * 100:.2f}%"
    )

    print(
        "SHAP probability:",
        f"{explained_probability:.6f}"
    )

    print(
        "Actual model probability:",
        f"{actual_probability:.6f}"
    )

    print(
        "Additivity error:",
        f"{additivity_error:.8f}"
    )

    print("\nTop contributing features:")

    print(
        contribution_df[
            ["feature", "shap_contribution"]
        ].head(10).to_string(index=False)
    )

    return report


# =====================================================
# 13. MAIN EXECUTION
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description="EduPredict AI SHAP Explainability"
    )

    parser.add_argument(
        "--student-id",
        type=str,
        default=None,
        help="Student ID to explain."
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("EDUPREDICT AI - SHAP EXPLAINABILITY")
    print("=" * 60)

    # Load model and metadata.
    metadata = load_metadata()
    model = load_model()

    feature_columns = metadata[
        "classification_features"
    ]

    classes = model.named_steps[
        "classifier"
    ].classes_

    # Load dataset.
    df = load_dataset(feature_columns)

    X = prepare_features(
        df,
        feature_columns
    )

    # Identify requested original row.
    if args.student_id is not None:

        if "student_id" not in df.columns:
            raise ValueError(
                "Dataset has no student_id column."
            )

        matches = np.flatnonzero(
            df["student_id"].astype(str).values
            == str(args.student_id)
        )

        if len(matches) == 0:
            raise ValueError(
                f"Student ID {args.student_id} not found."
            )

        if len(matches) > 1:
            warnings.warn(
                "Duplicate student IDs found. "
                "Explaining the first matching record."
            )

        original_row_index = int(matches[0])

    else:

        original_row_index = 0

    # Deterministic background sample.
    rng = np.random.default_rng(
        RANDOM_STATE
    )

    background_count = min(
        BACKGROUND_SAMPLES,
        len(X)
    )

    background_indices = rng.choice(
        len(X),
        size=background_count,
        replace=False
    )

    X_background = X.iloc[
        background_indices
    ]

    # Deterministic explanation sample.
    explanation_count = min(
        EXPLANATION_SAMPLES,
        len(X)
    )

    explanation_indices = rng.choice(
        len(X),
        size=explanation_count,
        replace=False
    )

    # Ensure selected student is included.
    explanation_indices = np.unique(
        np.append(
            explanation_indices,
            original_row_index
        )
    )

    X_explain = X.iloc[
        explanation_indices
    ]

    sample_position = int(
        np.flatnonzero(
            explanation_indices == original_row_index
        )[0]
    )

    print("\nDataset rows:", len(df))
    print("Background samples:", len(X_background))
    print("Explanation samples:", len(X_explain))

    print("\nCalculating SHAP values...")

    (
        shap_values,
        base_values,
        transformed_data,
        feature_names
    ) = calculate_shap_values(
        model,
        X_background,
        X_explain
    )

    print(
        "SHAP output shape:",
        shap_values.shape
    )

    # Global explanations.
    print("\nGenerating global feature importance...")

    importance_df = generate_global_importance(
        shap_values,
        feature_names,
        classes
    )

    print("\nTop global features:")

    print(
        importance_df.head(10).to_string(
            index=False
        )
    )

    print("\nGenerating summary and beeswarm plots...")

    generate_class_summary(
        shap_values,
        transformed_data,
        feature_names,
        classes
    )

    # Individual explanation.
    print("\nGenerating individual explanation...")

    report = generate_individual_report(
        model=model,
        df=df,
        original_row_index=original_row_index,
        sample_position=sample_position,
        shap_values=shap_values,
        base_values=base_values,
        transformed_data=transformed_data,
        feature_names=feature_names
    )

    # Run metadata.
    run_metadata = {

        "project": "EduPredict AI",

        "model": metadata.get("best_classifier"),

        "shap_version": shap.__version__,

        "dataset_rows": int(len(df)),

        "background_samples": int(len(X_background)),

        "explained_samples": int(len(X_explain)),

        "classes": [
            str(value) for value in classes
        ],

        "feature_count": int(len(feature_names)),

        "method": "TreeExplainer",

        "model_output": "probability",

        "selected_student_id": report["student_id"],

        "additivity_error": report["additivity_error"]

    }

    with open(
        REPORT_DIR / "shap_run_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            run_metadata,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("SHAP EXPLAINABILITY COMPLETED")
    print("=" * 60)

    print("\nOutput directory:", REPORT_DIR)

    for path in sorted(REPORT_DIR.iterdir()):
        print(" -", path.name)


if __name__ == "__main__":
    main()
