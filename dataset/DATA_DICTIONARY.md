
# EduPredict AI - Dataset Documentation

## 1. Dataset Source

UCI Student Performance Dataset

Dataset ID: 320

Source:
https://archive.ics.uci.edu/dataset/320/student+performance

Original research:
Cortez, P. (2008). Student Performance.
UCI Machine Learning Repository.

## 2. Dataset Composition

The hybrid dataset combines:

- Mathematics: 395 course observations
- Portuguese: 649 course observations
- Total: 1044 course observations

Note: These are course observations, not necessarily 1044 unique individuals.

## 3. Original Public Features

| Feature | Description |
|---|---|
| G1 | First examination marks (0-20) |
| G2 | Second examination marks (0-20) |
| G3 | Final examination marks (0-20) |
| absences | Number of absences |
| studytime | Weekly study-time category |
| failures | Previous academic failures |
| age | Student age |
| sex | Gender |
| school | School identifier |
| internet | Internet access |
| activities | Extracurricular activities |
| famsup | Family educational support |

## 4. Synthetic and Derived Features

| Feature | Description |
|---|---|
| student_id | Generated observation ID |
| student_name | Fictional demonstration name |
| previous_exam_1_marks | G1 converted to 100-point scale |
| previous_exam_2_marks | G2 converted to 100-point scale |
| previous_marks | G2 converted to 100-point scale |
| attendance_pct_estimated | Estimated attendance |
| study_hours_daily_estimated | Estimated daily study hours |
| assignment_score_synthetic | Generated assignment score |
| internal_marks_synthetic | Generated internal marks |
| participation_score_synthetic | Generated participation score |
| sleep_hours_synthetic | Generated sleep duration |
| previous_backlogs | Original failures count |

## 5. Prediction Target

Feature: final_marks

Calculation:

final_marks = G3 * 5

Range: 0-100.

This is the target variable for academic performance prediction.

## 6. Risk Classification

| Final Marks | Risk |
|---|---|
| 0-49 | High Risk |
| 50-74 | Medium Risk |
| 75-100 | Low Risk |

These thresholds are demonstration assumptions.

## 7. Synthetic Data Assumptions

1. Attendance assumes 180 instructional days.
2. Assignment marks are generated using previous examination marks.
3. Internal marks are generated using previous examination marks.
4. Participation is synthetically generated.
5. Sleep duration is synthetically generated.
6. Student names and IDs are fictional.

## 8. Important Limitations

- Synthetic features are not actual student observations.
- Attendance is an estimate, not verified attendance.
- The same individual may occur in both course datasets.
- Model performance must not be presented as real-world institutional accuracy.
- The dataset represents Portuguese secondary-school students.
- Predictions are intended for educational demonstration.

## 9. Data Leakage Prevention

G3 and final_marks must never be used as model input features.

G1 and G2 are permitted because they represent earlier examination results.

Synthetic assignment and internal marks are derived from G1 and G2, not G3.
