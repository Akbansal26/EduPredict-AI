
"""
=========================================================
EDUPREDICT AI
PHASE 3: DATA PREPROCESSING
=========================================================

Responsibilities:
1. Select model input features.
2. Generate academic risk labels.
3. Separate numeric and categorical features.
4. Handle missing values.
5. Encode categorical variables.
6. Prevent possible student overlap between train/test.
7. Build reusable Scikit-learn pipelines.

Target variables:
- Risk classification
- Final examination marks regression

G3 and final_marks are never input features.
=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "student_data.csv"


# =====================================================
# 2. TARGET CONFIGURATION
# =====================================================

RISK_CLASSES = [
    "High Risk",
    "Medium Risk",
    "Low Risk"
]

TARGET_COLUMN = "final_marks"


# =====================================================
# 3. MODEL FEATURE CONFIGURATION
# =====================================================

# Model A:
# Public academic and demographic attributes,
# plus estimated attendance and study hours.

BASE_NUMERIC_FEATURES = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "absences",
    "G1",
    "G2",
    "attendance_pct_estimated",
    "study_hours_daily_estimated"
]

BASE_CATEGORICAL_FEATURES = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
    "course"
]

# Model B:
# Adds generated academic features.
#
# These features are synthetic and partly derived
# from previous examination grades.

HYBRID_NUMERIC_FEATURES = [
    "assignment_score_synthetic",
    "internal_marks_synthetic",
    "participation_score_synthetic",
    "sleep_hours_synthetic",
    "previous_backlogs"
]

MODEL_A_FEATURES = (
    BASE_NUMERIC_FEATURES
    + BASE_CATEGORICAL_FEATURES
)

MODEL_B_FEATURES = (
    MODEL_A_FEATURES
    + HYBRID_NUMERIC_FEATURES
)


# =====================================================
# 4. REQUIRED DATA VALIDATION
# =====================================================

def load_dataset(path=DATA_PATH):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    required_columns = (
        MODEL_B_FEATURES
        + [TARGET_COLUMN, "student_id"]
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df[TARGET_COLUMN].isnull().any():
        raise ValueError(
            "Target contains missing values."
        )

    if not df[TARGET_COLUMN].between(0, 100).all():
        raise ValueError(
            "Final marks must be between 0 and 100."
        )

    return df


# =====================================================
# 5. ACADEMIC RISK LABEL GENERATION
# =====================================================

def generate_risk_labels(marks):

    marks = pd.Series(marks)

    labels = np.select(
        [
            marks >= 75,
            marks >= 50
        ],
        [
            "Low Risk",
            "Medium Risk"
        ],
        default="High Risk"
    )

    return pd.Series(
        labels,
        index=marks.index,
        name="risk_level"
    )


# =====================================================
# 6. FEATURE TYPE DETECTION
# =====================================================

def get_feature_types(feature_columns):

    numeric_columns = [
        col for col in feature_columns
        if col in (
            BASE_NUMERIC_FEATURES
            + HYBRID_NUMERIC_FEATURES
        )
    ]

    categorical_columns = [
        col for col in feature_columns
        if col in BASE_CATEGORICAL_FEATURES
    ]

    if (
        len(numeric_columns)
        + len(categorical_columns)
        != len(feature_columns)
    ):
        raise ValueError(
            "Unknown feature found in configuration."
        )

    return numeric_columns, categorical_columns


# =====================================================
# 7. BUILD PREPROCESSING PIPELINE
# =====================================================

def build_preprocessor(feature_columns):

    numeric_columns, categorical_columns = (
        get_feature_types(feature_columns)
    )

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    return preprocessor


# =====================================================
# 8. GROUP IDENTIFICATION
# =====================================================

def create_group_ids(df):

    """
    Create conservative grouping keys from shared
    demographic attributes.

    The original dataset does not provide a verified
    common person ID across both courses.

    Identical demographic profiles are grouped together
    to reduce possible overlap between training/testing.

    This may also group different people with identical
    profiles. It is a conservative proxy, not a verified
    student identity.
    """

    identity_columns = [
        "school",
        "sex",
        "age",
        "address",
        "famsize",
        "Pstatus",
        "Medu",
        "Fedu",
        "Mjob",
        "Fjob",
        "reason",
        "guardian"
    ]

    identity_data = (
        df[identity_columns]
        .astype("string")
        .fillna("MISSING")
    )

    groups = pd.util.hash_pandas_object(
        identity_data,
        index=False
    )

    return groups.to_numpy()


# =====================================================
# 9. GROUP-AWARE STRATIFIED SPLIT
# =====================================================

def create_group_train_test_split(
    X,
    y,
    groups,
    n_splits=5,
    random_state=42
):

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    best_split = None
    best_score = float("inf")

    all_classes = set(RISK_CLASSES)

    for train_idx, test_idx in splitter.split(
        X,
        y,
        groups
    ):

        train_classes = set(y.iloc[train_idx])
        test_classes = set(y.iloc[test_idx])

        # Every class must exist in both sets.
        if train_classes != all_classes:
            continue

        if test_classes != all_classes:
            continue

        test_distribution = (
            y.iloc[test_idx]
            .value_counts(normalize=True)
            .reindex(RISK_CLASSES, fill_value=0)
        )

        overall_distribution = (
            y.value_counts(normalize=True)
            .reindex(RISK_CLASSES, fill_value=0)
        )

        distribution_difference = np.abs(
            test_distribution.to_numpy()
            - overall_distribution.to_numpy()
        ).sum()

        size_difference = abs(
            len(test_idx) / len(X) - 0.20
        )

        score = (
            distribution_difference
            + size_difference
        )

        if score < best_score:

            best_score = score

            best_split = (
                train_idx,
                test_idx
            )

    if best_split is None:
        raise ValueError(
            "Unable to create a group-aware split "
            "containing all three risk classes. "
            "Inspect the number of unique demographic "
            "groups and class distribution."
        )

    train_idx, test_idx = best_split

    # Verify that no groups overlap.
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])

    if train_groups.intersection(test_groups):
        raise RuntimeError(
            "Group leakage detected."
        )

    return train_idx, test_idx


# =====================================================
# 10. PREPARE TRAINING DATA
# =====================================================

def prepare_training_data():

    df = load_dataset()

    y_class = generate_risk_labels(
        df[TARGET_COLUMN]
    )

    y_regression = df[TARGET_COLUMN].copy()

    groups = create_group_ids(df)

    train_idx, test_idx = create_group_train_test_split(
        df[MODEL_B_FEATURES],
        y_class,
        groups
    )

    print("\nPREPROCESSING SUMMARY")
    print("=" * 45)

    print("Total observations:", len(df))

    print("Training observations:", len(train_idx))

    print("Testing observations:", len(test_idx))

    print(
        "Training groups:",
        len(set(groups[train_idx]))
    )

    print(
        "Testing groups:",
        len(set(groups[test_idx]))
    )

    print("\nRisk distribution:")

    print(
        y_class.value_counts()
    )

    print("\nTrain risk distribution:")

    print(
        y_class.iloc[train_idx].value_counts()
    )

    print("\nTest risk distribution:")

    print(
        y_class.iloc[test_idx].value_counts()
    )

    print("\nGroup overlap: NONE")

    print("=" * 45)

    return {
        "data": df,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "y_class": y_class,
        "y_regression": y_regression,
        "groups": groups
    }


# =====================================================
# 11. QUICK TEST
# =====================================================

if __name__ == "__main__":

    prepared = prepare_training_data()

    print("\nPreprocessing module executed successfully.")

    print(
        "Model A features:",
        len(MODEL_A_FEATURES)
    )

    print(
        "Model B features:",
        len(MODEL_B_FEATURES)
    )
