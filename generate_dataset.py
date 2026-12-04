
"""
=========================================================
EDUPREDICT AI
PHASE 2: HYBRID DATASET GENERATOR
=========================================================

Public source:
UCI Student Performance Dataset
Dataset ID: 320

Original records:
Mathematics: 395
Portuguese: 649
Combined course observations: 1044

Synthetic features:
- Student IDs and demonstration names
- Estimated attendance
- Assignment scores
- Internal marks
- Class participation
- Sleep hours

Important:
Synthetic features are not real observations.
The final examination grade is the prediction target.
=========================================================
"""

from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, BadZipFile

import requests
import pandas as pd
import numpy as np


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset"
RAW_DIR = DATA_DIR / "raw"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/320/"
    "student+performance.zip"
)

RANDOM_SEED = 42

SCHOOL_DAYS_ASSUMED = 180

rng = np.random.default_rng(RANDOM_SEED)


# =====================================================
# 2. DEMONSTRATION NAMES
# =====================================================

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Arjun",
    "Reyansh", "Ishaan", "Kabir", "Rohan",
    "Ananya", "Diya", "Aadhya", "Myra",
    "Sara", "Ira", "Kiara", "Rahul",
    "Karan", "Neha", "Priya", "Aman",
    "Sanya", "Riya", "Dev", "Krishna",
    "Meera"
]

LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Singh",
    "Dubey", "Mishra", "Patel", "Kumar",
    "Joshi", "Mehta", "Reddy", "Yadav",
    "Malhotra", "Agarwal", "Jain"
]


def generate_names(size):

    first = rng.choice(FIRST_NAMES, size=size)
    last = rng.choice(LAST_NAMES, size=size)

    return [
        f"{first[i]} {last[i]}"
        for i in range(size)
    ]


# =====================================================
# 3. DOWNLOAD UCI DATASET
# =====================================================

def download_dataset():

    print("\n[1/5] Downloading UCI dataset...")

    zip_path = RAW_DIR / "student_performance.zip"

    try:

        response = requests.get(
            DATASET_URL,
            timeout=60,
            headers={
                "User-Agent": "Mozilla/5.0 EduPredictAI/1.0"
            }
        )

        response.raise_for_status()

        if not response.content.startswith(b"PK"):
            raise ValueError(
                "Downloaded content is not a valid ZIP file."
            )

        zip_path.write_bytes(response.content)

        # Verify archive integrity.
        with ZipFile(zip_path, "r") as archive:

            bad_file = archive.testzip()

            if bad_file is not None:
                raise BadZipFile(
                    f"Corrupted archive member: {bad_file}"
                )

        print("Dataset downloaded successfully!")
        print(f"Saved at: {zip_path}")

        return zip_path

    except requests.RequestException as error:

        raise RuntimeError(
            "Unable to download the UCI dataset. "
            "Check your internet connection.\n"
            f"Details: {error}"
        )

    except (BadZipFile, ValueError) as error:

        raise RuntimeError(
            f"Invalid dataset archive: {error}"
        )


# =====================================================
# 4. READ CSV FILES FROM ZIP ARCHIVE
# =====================================================

def find_csv_in_archive(archive, filename):

    """
    Find a CSV inside the archive.

    Supports:
    1. CSV files directly inside ZIP.
    2. CSV files inside a nested student.zip.
    """

    matching_files = [
        name for name in archive.namelist()
        if name.replace("\\", "/").lower().endswith(
            filename.lower()
        )
    ]

    if matching_files:

        with archive.open(matching_files[0]) as file:

            return pd.read_csv(
                file,
                sep=";",
                encoding="utf-8"
            )

    # Search nested ZIP files.
    nested_zips = [
        name for name in archive.namelist()
        if name.lower().endswith(".zip")
    ]

    for nested_name in nested_zips:

        nested_content = archive.read(nested_name)

        with ZipFile(BytesIO(nested_content), "r") as nested:

            nested_matches = [
                name for name in nested.namelist()
                if name.replace("\\", "/").lower().endswith(
                    filename.lower()
                )
            ]

            if nested_matches:

                with nested.open(nested_matches[0]) as file:

                    return pd.read_csv(
                        file,
                        sep=";",
                        encoding="utf-8"
                    )

    raise FileNotFoundError(
        f"{filename} was not found in the downloaded archive."
    )


# =====================================================
# 5. LOAD PUBLIC STUDENT RECORDS
# =====================================================

def load_public_data(zip_path):

    print("\n[2/5] Extracting original student records...")

    frames = []

    with ZipFile(zip_path, "r") as archive:

        datasets = [
            ("student-mat.csv", "Mathematics"),
            ("student-por.csv", "Portuguese")
        ]

        for filename, course in datasets:

            df = find_csv_in_archive(
                archive,
                filename
            )

            df["course"] = course

            frames.append(df)

            print(
                f"{course}: {len(df)} records loaded"
            )

    data = pd.concat(
        frames,
        ignore_index=True
    )

    print(
        f"\nCombined course observations: {len(data)}"
    )

    if len(frames[0]) != 395:
        raise ValueError(
            "Unexpected Mathematics record count."
        )

    if len(frames[1]) != 649:
        raise ValueError(
            "Unexpected Portuguese record count."
        )

    if len(data) != 1044:
        raise ValueError(
            "Expected 1044 course observations."
        )

    return data


# =====================================================
# 6. GENERATE HYBRID ACADEMIC FEATURES
# =====================================================

def create_hybrid_features(df):

    print("\n[3/5] Generating hybrid academic features...")

    data = df.copy()

    # -------------------------------------------------
    # Synthetic observation IDs
    # -------------------------------------------------

    data.insert(
        0,
        "student_id",
        [
            f"STU{i:04d}"
            for i in range(1, len(data) + 1)
        ]
    )

    # These are fictional demonstration names.
    data.insert(
        1,
        "student_name",
        generate_names(len(data))
    )

    # -------------------------------------------------
    # Previous examination marks
    # Original grades are on a 0-20 scale.
    # Convert to a 0-100 scale.
    # -------------------------------------------------

    data["previous_exam_1_marks"] = (
        data["G1"] * 5
    ).round(2)

    data["previous_exam_2_marks"] = (
        data["G2"] * 5
    ).round(2)

    data["previous_marks"] = (
        data["G2"] * 5
    ).round(2)

    # -------------------------------------------------
    # Estimated attendance
    # Assumption: 180 instructional days.
    # -------------------------------------------------

    data["attendance_pct_estimated"] = (
        100 * (
            1 - data["absences"] / SCHOOL_DAYS_ASSUMED
        )
    ).clip(0, 100).round(2)

    # -------------------------------------------------
    # Estimated daily study hours
    # Original studytime is a weekly category.
    # -------------------------------------------------

    study_mapping = {
        1: 1.0,
        2: 3.5,
        3: 7.5,
        4: 12.0
    }

    data["study_hours_daily_estimated"] = (
        data["studytime"]
        .map(study_mapping)
        .div(7)
        .round(2)
    )

    # -------------------------------------------------
    # Synthetic assignment score
    # Derived from G1 and G2 with noise.
    # -------------------------------------------------

    assignment = (
        0.45 * data["G1"] * 5
        + 0.55 * data["G2"] * 5
        + rng.normal(0, 8, len(data))
    )

    data["assignment_score_synthetic"] = (
        np.clip(
            assignment,
            0,
            100
        ).round(2)
    )

    # -------------------------------------------------
    # Synthetic internal marks
    # -------------------------------------------------

    internal = (
        0.35 * data["G1"] * 5
        + 0.65 * data["G2"] * 5
        + rng.normal(0, 6, len(data))
    )

    data["internal_marks_synthetic"] = (
        np.clip(
            internal,
            0,
            100
        ).round(2)
    )

    # -------------------------------------------------
    # Synthetic participation score (1-5)
    # -------------------------------------------------

    participation = (
        2.5
        + 0.45 * (
            data["activities"] == "yes"
        ).astype(int)
        + 0.20 * (
            data["famsup"] == "yes"
        ).astype(int)
        + rng.normal(0, 0.8, len(data))
    )

    data["participation_score_synthetic"] = (
        np.clip(
            np.round(participation),
            1,
            5
        ).astype(int)
    )

    # -------------------------------------------------
    # Synthetic sleep duration
    # -------------------------------------------------

    data["sleep_hours_synthetic"] = (
        rng.normal(
            7.2,
            1.0,
            len(data)
        )
        .clip(4, 10)
        .round(1)
    )

    # -------------------------------------------------
    # Previous academic backlogs
    # -------------------------------------------------

    data["previous_backlogs"] = (
        data["failures"].astype(int)
    )

    # -------------------------------------------------
    # Prediction target
    # G3 is the original final examination grade.
    # -------------------------------------------------

    data["final_marks"] = (
        data["G3"] * 5
    ).round(2)

    # -------------------------------------------------
    # Data provenance labels
    # -------------------------------------------------

    data["attendance_source"] = "Synthetic estimate"

    data["study_hours_source"] = "Estimated from category"

    data["assignment_source"] = "Synthetic"

    data["internal_marks_source"] = "Synthetic"

    data["participation_source"] = "Synthetic"

    data["sleep_source"] = "Synthetic"

    print("Hybrid features generated successfully!")

    return data


# =====================================================
# 7. DATA CLEANING AND VALIDATION
# =====================================================

def clean_dataset(data):

    print("\n[4/5] Cleaning and validating dataset...")

    data = data.copy()

    # Standardize missing-value representations.
    data.replace(
        ["", "NA", "N/A", "null", "?"],
        np.nan,
        inplace=True
    )

    # IDs identify course observations, not verified
    # unique real-world individuals.
    data.drop_duplicates(
        subset=["student_id"],
        inplace=True
    )

    # Final marks must be present and valid.
    data.dropna(
        subset=["final_marks"],
        inplace=True
    )

    data = data[
        data["final_marks"].between(0, 100)
    ]

    # Validate attendance.
    data = data[
        data["attendance_pct_estimated"].between(0, 100)
    ]

    # Validate generated scores.
    data = data[
        data["assignment_score_synthetic"].between(0, 100)
    ]

    data = data[
        data["internal_marks_synthetic"].between(0, 100)
    ]

    data = data[
        data["participation_score_synthetic"].between(1, 5)
    ]

    data.reset_index(
        drop=True,
        inplace=True
    )

    if data.empty:
        raise ValueError(
            "No valid records remain after cleaning."
        )

    print("Cleaning completed successfully!")

    print("Valid observations:", len(data))

    print(
        "Missing values:",
        data.isnull().sum().sum()
    )

    return data


# =====================================================
# 8. SAVE GENERATED DATASETS
# =====================================================

def save_datasets(data):

    print("\n[5/5] Saving generated datasets...")

    full_path = DATA_DIR / "student_data.csv"

    sample_path = DATA_DIR / "sample_students.csv"

    # Save complete dataset.
    data.to_csv(
        full_path,
        index=False,
        encoding="utf-8"
    )

    # Save 25 demonstration observations.
    sample = data.sample(
        n=min(25, len(data)),
        random_state=RANDOM_SEED
    )

    sample.to_csv(
        sample_path,
        index=False,
        encoding="utf-8"
    )

    print("\n======================================")
    print("DATASET GENERATION COMPLETED")
    print("======================================")

    print("Total observations:", len(data))

    print("Total columns:", len(data.columns))

    print("\nFull dataset:")
    print(full_path)

    print("\nSample dataset:")
    print(sample_path)

    print("\nFirst five records:")

    preview_columns = [
        "student_id",
        "student_name",
        "course",
        "attendance_pct_estimated",
        "previous_marks",
        "assignment_score_synthetic",
        "final_marks"
    ]

    print(
        data[preview_columns].head().to_string(index=False)
    )

    # -------------------------------------------------
    # Academic risk distribution
    # -------------------------------------------------

    risk = pd.cut(
        data["final_marks"],
        bins=[-1, 49, 74, 100],
        labels=[
            "High Risk",
            "Medium Risk",
            "Low Risk"
        ]
    )

    print("\nAcademic risk distribution:")

    print(
        risk.value_counts().to_string()
    )

    print("\n======================================")


# =====================================================
# 9. MAIN EXECUTION
# =====================================================

def main():

    print("\n")
    print("=" * 55)
    print(" EDUPREDICT AI - HYBRID DATASET GENERATOR")
    print("=" * 55)

    try:

        # Download public dataset.
        zip_path = download_dataset()

        # Load original course observations.
        original_data = load_public_data(zip_path)

        # Generate synthetic academic features.
        hybrid_data = create_hybrid_features(
            original_data
        )

        # Clean the combined dataset.
        cleaned_data = clean_dataset(
            hybrid_data
        )

        # Save CSV files.
        save_datasets(cleaned_data)

    except Exception as error:

        print("\nDATASET GENERATION FAILED")

        print(f"Reason: {error}")

        raise SystemExit(1)


if __name__ == "__main__":
    main()
