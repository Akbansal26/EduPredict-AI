
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "student_data.csv"
SAMPLE_PATH = BASE_DIR / "dataset" / "sample_students.csv"

REQUIRED_COLUMNS = [
    "student_id",
    "student_name",
    "course",
    "G1",
    "G2",
    "G3",
    "previous_exam_1_marks",
    "previous_exam_2_marks",
    "previous_marks",
    "attendance_pct_estimated",
    "study_hours_daily_estimated",
    "assignment_score_synthetic",
    "internal_marks_synthetic",
    "participation_score_synthetic",
    "sleep_hours_synthetic",
    "previous_backlogs",
    "final_marks"
]


def check(condition, message):

    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def main():

    print("\n")
    print("=" * 50)
    print("EDUPREDICT AI - DATASET VALIDATION")
    print("=" * 50)

    # Check files exist.
    check(
        DATA_PATH.exists(),
        "Full dataset exists"
    )

    check(
        SAMPLE_PATH.exists(),
        "Sample dataset exists"
    )

    # Load CSV files.
    df = pd.read_csv(DATA_PATH)

    sample = pd.read_csv(SAMPLE_PATH)

    print("\nDataset dimensions:", df.shape)

    # Check record count.
    check(
        len(df) == 1044,
        "1044 course observations found"
    )

    # Check sample count.
    check(
        len(sample) == 25,
        "25 sample observations found"
    )

    # Check columns.
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    check(
        len(missing_columns) == 0,
        "All required columns exist"
    )

    # Check observation IDs.
    check(
        df["student_id"].is_unique,
        "Observation IDs are unique"
    )

    # Check course distribution.
    course_counts = df["course"].value_counts()

    check(
        course_counts.get("Mathematics", 0) == 395,
        "395 Mathematics observations found"
    )

    check(
        course_counts.get("Portuguese", 0) == 649,
        "649 Portuguese observations found"
    )

    # Check target range.
    check(
        df["final_marks"].between(0, 100).all(),
        "Final marks are within 0-100"
    )

    # Check previous examination marks.
    check(
        df["previous_marks"].between(0, 100).all(),
        "Previous marks are within 0-100"
    )

    # Check attendance.
    check(
        df["attendance_pct_estimated"].between(
            0, 100
        ).all(),
        "Attendance is within 0-100"
    )

    # Check assignment scores.
    check(
        df["assignment_score_synthetic"].between(
            0, 100
        ).all(),
        "Assignment scores are valid"
    )

    # Check internal marks.
    check(
        df["internal_marks_synthetic"].between(
            0, 100
        ).all(),
        "Internal marks are valid"
    )

    # Check participation.
    check(
        df["participation_score_synthetic"].between(
            1, 5
        ).all(),
        "Participation scores are within 1-5"
    )

    # Check sleep duration.
    check(
        df["sleep_hours_synthetic"].between(
            4, 10
        ).all(),
        "Sleep duration is within 4-10 hours"
    )

    # Check target conversion.
    check(
        (
            df["final_marks"] == df["G3"] * 5
        ).all(),
        "Final marks correctly converted from G3"
    )

    # Check synthetic source labels.
    check(
        (
            df["assignment_source"] == "Synthetic"
        ).all(),
        "Assignment data correctly labelled synthetic"
    )

    check(
        (
            df["internal_marks_source"] == "Synthetic"
        ).all(),
        "Internal marks correctly labelled synthetic"
    )

    # Check missing values.
    missing_values = df.isnull().sum().sum()

    print("\nTotal missing values:", missing_values)

    # Display target distribution.
    risk = pd.cut(
        df["final_marks"],
        bins=[-1, 49, 74, 100],
        labels=[
            "High Risk",
            "Medium Risk",
            "Low Risk"
        ]
    )

    print("\nRisk distribution:")

    print(risk.value_counts())

    print("\nMissing values by column:")

    missing = df.isnull().sum()

    print(
        missing[missing > 0]
        if missing_values > 0
        else "No missing values found."
    )

    print("\n")
    print("=" * 50)
    print("ALL DATASET VALIDATION CHECKS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    main()
