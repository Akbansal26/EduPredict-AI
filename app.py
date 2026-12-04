
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "shap"

DATA_PATH = DATA_DIR / "student_data.csv"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
CLASSIFIER_PATH = MODEL_DIR / "random_forest_model_b.joblib"
REGRESSOR_PATH = MODEL_DIR / "marks_regressor.joblib"
METRICS_PATH = MODEL_DIR / "classification_results.json"
REGRESSION_METRICS_PATH = MODEL_DIR / "regression_metrics.json"

st.set_page_config(
    page_title="EduPredict AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)
# =====================================================
# EDUPREDICT AI - PREMIUM DARK UI THEME
# =====================================================


# =====================================================
# EDUPREDICT AI - PREMIUM SAAS DESIGN SYSTEM
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
    --bg: #080D1B;
    --panel: #111D31;
    --panel-light: #182A43;
    --border: #263B57;
    --blue: #3B82F6;
    --cyan: #06B6D4;
    --text: #F1F5F9;
    --muted: #94A3B8;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 5% 0%, rgba(37,99,235,.16), transparent 35%),
        radial-gradient(ellipse at 100% 90%, rgba(6,182,212,.10), transparent 35%),
        var(--bg);
    color: var(--text);
}

/* MAIN CONTENT */

.main .block-container {
    max-width: 1500px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

/* HEADER */

header[data-testid="stHeader"] {
    background: rgba(8,13,27,.85);
    backdrop-filter: blur(12px);
}

h1 {
    color: #F8FAFC !important;
    font-size: 2.25rem !important;
    font-weight: 800 !important;
    letter-spacing: -1.2px;
}

h2, h3 {
    color: #E2E8F0 !important;
    font-weight: 750 !important;
    letter-spacing: -.4px;
}

p, label {
    color: #B8C7DB;
}

[data-testid="stCaptionContainer"] {
    color: #94A3B8;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111D31, #080D1B);
    border-right: 1px solid var(--border);
    min-width: 290px;
    max-width: 290px;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

[data-testid="stSidebar"] h1 {
    font-size: 1.65rem !important;
    white-space: nowrap;
    letter-spacing: -1px;
}

[data-testid="stSidebar"] p {
    color: var(--muted);
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #E2E8F0;
}

/* SIDEBAR NAVIGATION */

[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    border-radius: 9px;
    padding: 9px 12px;
    transition: all .2s ease;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(59,130,246,.14);
}

/* METRIC CARDS */

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #192B45, #101C30);
    border: 1px solid #304966;
    border-radius: 17px;
    padding: 21px;
    box-shadow: 0 8px 25px rgba(0,0,0,.20);
    transition: transform .2s ease, border-color .2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: #3B82F6;
}

[data-testid="stMetricLabel"] {
    color: #A9BCD5 !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #60A5FA !important;
    font-weight: 800;
}

/* CONTAINERS */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(17,29,49,.72);
    border-color: #304966 !important;
    border-radius: 16px !important;
}

/* INPUT FIELDS */

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"] > div {
    background: #17263C !important;
    border: 1px solid #304966 !important;
    border-radius: 10px !important;
}

input, textarea {
    color: #F8FAFC !important;
}

div[data-baseweb="select"] * {
    color: #F1F5F9;
}

/* BUTTONS */

div.stButton > button,
div.stFormSubmitButton > button,
[data-testid="stDownloadButton"] button {
    background: linear-gradient(105deg, #2563EB, #0891B2);
    color: white !important;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    min-height: 44px;
    transition: all .2s ease;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover,
[data-testid="stDownloadButton"] button:hover {
    background: linear-gradient(105deg, #1D4ED8, #0E7490);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(37,99,235,.28);
}

/* FORMS */

div[data-testid="stForm"] {
    background: linear-gradient(145deg, #14243A, #101B2D);
    border: 1px solid #304966;
    border-radius: 18px;
    padding: 24px;
}

/* DATA TABLES */

[data-testid="stDataFrame"] {
    border: 1px solid #304966;
    border-radius: 13px;
    overflow: hidden;
}

/* CHARTS */

[data-testid="stPlotlyChart"] {
    background: transparent;
    border: none;
    border-radius: 14px;
    padding: 0;
    overflow: visible !important;
}

[data-testid="stPlotlyChart"] iframe {
    border-radius: 14px;
}

.js-plotly-plot {
    border-radius: 14px;
}

/* ALERTS */

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* IMAGES */

[data-testid="stImage"] img {
    border-radius: 13px;
    border: 1px solid #304966;
}

/* DIVIDERS */

hr {
    border-color: #263B57;
    margin-top: 22px;
    margin-bottom: 22px;
}

/* SCROLLBAR */

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #080D1B;
}

::-webkit-scrollbar-thumb {
    background: #304966;
    border-radius: 10px;
}

/* HIDE DEFAULT ELEMENTS */

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

/* RESPONSIVE */

@media (max-width: 768px) {
    .main .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    h1 {
        font-size: 1.7rem !important;
    }
}

</style>
""", unsafe_allow_html=True)




# -------------------------------------------------
# LOAD PROJECT ASSETS
# -------------------------------------------------

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_classifier():
    return joblib.load(CLASSIFIER_PATH)


@st.cache_resource
def load_regressor():
    if REGRESSOR_PATH.exists():
        return joblib.load(REGRESSOR_PATH)
    return None


@st.cache_data
def load_json(path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


try:
    df = load_dataset()
    metadata = load_metadata()
    classifier = load_classifier()
    regressor = load_regressor()
    classification_results = load_json(METRICS_PATH)
    regression_results = load_json(REGRESSION_METRICS_PATH)

except Exception as error:
    st.error(f"Could not load project files: {error}")
    st.stop()


# -------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------

def get_risk_color(risk):
    colors = {
        "High Risk": "#EF4444",
        "Medium Risk": "#F59E0B",
        "Low Risk": "#10B981"
    }
    return colors.get(risk, "#64748B")


def format_percent(value):
    return f"{value * 100:.2f}%"


def find_model_metrics():
    for name, details in classification_results.items():
        if name == metadata.get("best_classifier"):
            return details.get("metrics", {})
    return {}


def get_feature_defaults(feature):
    if feature in df.columns:
        series = df[feature].dropna()
        if not series.empty:
            return series
    return pd.Series(dtype="object")


# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

st.sidebar.title("🎓 EduPredict AI")
st.sidebar.caption("Student Performance & Risk Prediction")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Predict Risk",
        "Student Records",
        "Model Performance",
        "Explainable AI"
    ]
)

st.sidebar.divider()
st.sidebar.success("ML Models Loaded")
st.sidebar.caption("Random Forest Model B")


# -------------------------------------------------
# OVERVIEW
# -------------------------------------------------


if page == "Overview":

    st.title("🎓 EduPredict AI")
    st.caption(
        "Academic Intelligence Platform | Student Performance Analytics"
    )

    # ------------------------------------------
    # DATASET METRICS
    # ------------------------------------------

    total_records = len(df)
    total_features = len(df.columns)

    train_count = metadata.get("training_observations", 0)
    test_count = metadata.get("testing_observations", 0)

    st.markdown("### 📊 Platform Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Observations", f"{total_records:,}")
    c2.metric("Dataset Features", total_features)
    c3.metric("Training Records", f"{train_count:,}")
    c4.metric("Testing Records", f"{test_count:,}")

    st.divider()

    # ------------------------------------------
    # ACADEMIC PERFORMANCE KPIs
    # ------------------------------------------

    st.markdown("### 🎯 Academic Performance Indicators")

    grade_columns = [
        col for col in ["G1", "G2", "G3"]
        if col in df.columns
    ]

    if grade_columns:

        grade_metrics = st.columns(len(grade_columns))

        for i, col in enumerate(grade_columns):

            avg = pd.to_numeric(
                df[col], errors="coerce"
            ).mean()

            grade_metrics[i].metric(
                f"Average {col} Marks",
                f"{avg:.2f}/20" if pd.notna(avg) else "N/A"
            )

    else:
        st.info("Academic grade columns are unavailable.")

    st.divider()

    # ------------------------------------------
    # CHARTS
    # ------------------------------------------

    left, right = st.columns(2)

    with left:

        st.markdown("### 📚 Course Distribution")

        if "course" in df.columns:

            course_data = (
                df["course"]
                .value_counts()
                .rename_axis("Course")
                .reset_index(name="Observations")
            )

            fig = px.pie(
                course_data,
                names="Course",
                values="Observations",
                hole=0.62,
                color_discrete_sequence=[
                    "#3B82F6",
                    "#06B6D4",
                    "#8B5CF6"
                ]
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=350,
                margin=dict(l=10, r=10, t=20, b=10),
                legend_title="Course"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("Course information unavailable.")

    with right:

        st.markdown("### 📈 Grade Distribution")

        if "G3" in df.columns:

            grade_data = pd.to_numeric(
                df["G3"], errors="coerce"
            ).dropna()

            fig = px.histogram(
                x=grade_data,
                nbins=20,
                labels={
                    "x": "Final Grade",
                    "y": "Number of Observations"
                },
                color_discrete_sequence=["#06B6D4"]
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=350,
                margin=dict(l=10, r=10, t=20, b=10),
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("Final grade information unavailable.")

    st.divider()

    # ------------------------------------------
    # GRADE PROGRESSION
    # ------------------------------------------

    st.markdown("### 📊 Academic Grade Progression")

    if len(grade_columns) >= 2:

        grade_averages = pd.DataFrame({
            "Examination": grade_columns,
            "Average Marks": [
                pd.to_numeric(
                    df[col], errors="coerce"
                ).mean()
                for col in grade_columns
            ]
        }).dropna()

        fig = px.bar(
            grade_averages,
            x="Examination",
            y="Average Marks",
            text_auto=".2f",
            color="Examination",
            color_discrete_sequence=[
                "#3B82F6",
                "#06B6D4",
                "#8B5CF6"
            ],
            title="Average Academic Marks Across Examinations"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(range=[0, 20]),
            height=380,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ------------------------------------------
    # ATTENDANCE AND ABSENCES
    # ------------------------------------------

    left, right = st.columns(2)

    with left:

        st.markdown("### 🕒 Attendance Insights")

        if "attendance_pct_estimated" in df.columns:

            attendance = pd.to_numeric(
                df["attendance_pct_estimated"],
                errors="coerce"
            ).dropna()

            if not attendance.empty:

                st.metric(
                    "Average Estimated Attendance",
                    f"{attendance.mean():.2f}%"
                )

                fig = px.histogram(
                    x=attendance,
                    nbins=18,
                    labels={
                        "x": "Estimated Attendance (%)",
                        "y": "Observations"
                    },
                    color_discrete_sequence=["#8B5CF6"]
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        else:
            st.info("Attendance data unavailable.")

    with right:

        st.markdown("### 📉 Absence Analysis")

        if "absences" in df.columns:

            absences = pd.to_numeric(
                df["absences"],
                errors="coerce"
            ).dropna()

            if not absences.empty:

                st.metric(
                    "Average Absences",
                    f"{absences.mean():.2f}"
                )

                fig = px.histogram(
                    x=absences,
                    nbins=18,
                    labels={
                        "x": "Absences",
                        "y": "Observations"
                    },
                    color_discrete_sequence=["#F59E0B"]
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        else:
            st.info("Absence data unavailable.")

    st.divider()

    # ------------------------------------------
    # RECENT RECORDS
    # ------------------------------------------

    st.markdown("### 📋 Recent Academic Records")

    recent_columns = [
        col for col in [
            "student_id",
            "student_name",
            "course",
            "G1",
            "G2",
            "G3",
            "absences"
        ]
        if col in df.columns
    ]

    st.dataframe(
        df[recent_columns].head(10),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Data source: UCI Student Performance dataset. "
        "The dataset contains course observations, not necessarily "
        "unique individuals. Attendance and other synthetic features "
        "are estimates and should not be treated as verified records."
    )

# -------------------------------------------------
# PREDICT RISK
# -------------------------------------------------



elif page == "Predict Risk":

    st.title("🎯 AI Student Risk Assessment")
    st.caption(
        "Intelligent academic forecasting | Risk classification | Performance prediction"
    )

    # =================================================
    # PREDICTION PAGE STYLING
    # =================================================

    st.markdown("""
    <style>
    .pr-hero {
        background: linear-gradient(115deg, #172D4B, #10243B, #123044);
        border: 1px solid #315477;
        border-radius: 18px;
        padding: 24px;
        margin: 10px 0 22px 0;
    }
    .pr-hero-title {
        color: #F8FAFC;
        font-size: 23px;
        font-weight: 800;
        margin-bottom: 7px;
    }
    .pr-hero-sub {
        color: #A9BCD5;
        font-size: 14px;
    }
    .pr-result {
        background: linear-gradient(120deg, #172D49, #101C30);
        border: 1px solid #34516F;
        border-radius: 18px;
        padding: 25px;
        margin: 12px 0 20px 0;
    }
    .pr-result-label {
        color: #A9BCD5;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.2px;
    }
    .pr-result-value {
        font-size: 32px;
        font-weight: 900;
        margin-top: 8px;
    }
    .pr-result-meta {
        color: #94A3B8;
        font-size: 13px;
        margin-top: 9px;
    }
    .pr-section-note {
        color: #94A3B8;
        font-size: 13px;
        margin-bottom: 14px;
    }
    </style>
    """, unsafe_allow_html=True)

    features = metadata["classification_features"]

    # =================================================
    # HERO
    # =================================================

    st.markdown("""
    <div class="pr-hero">
        <div class="pr-hero-title">
            ✨ Student Intelligence & Risk Prediction
        </div>
        <div class="pr-hero-sub">
            Enter student information to generate an AI-powered
            academic risk assessment and estimated final marks.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # =================================================
    # FEATURE GROUPING
    # =================================================

    def categorize_feature(feature):

        name = feature.lower()

        family_keywords = [
            "medu", "fedu", "famsize", "pstatus",
            "guardian", "famrel", "schoolsup",
            "famsup", "paid", "activities"
        ]

        lifestyle_keywords = [
            "studytime", "traveltime", "absences",
            "attendance", "sleep", "study_hours",
            "goout", "dalc", "walc", "health",
            "freetime"
        ]

        academic_keywords = [
            "g1", "g2", "failures", "school",
            "course", "reason", "higher",
            "internet", "nursery"
        ]

        personal_keywords = [
            "age", "sex", "address", "romantic"
        ]

        if any(word in name for word in family_keywords):
            return "Family & Support"

        if any(word in name for word in lifestyle_keywords):
            return "Lifestyle & Attendance"

        if any(word in name for word in academic_keywords):
            return "Academic Background"

        if any(word in name for word in personal_keywords):
            return "Personal Information"

        return "Other Information"

    group_order = [
        "Academic Background",
        "Personal Information",
        "Family & Support",
        "Lifestyle & Attendance",
        "Other Information"
    ]

    grouped_features = {
        group: [] for group in group_order
    }

    for feature in features:
        grouped_features[
            categorize_feature(feature)
        ].append(feature)

    group_icons = {
        "Academic Background": "📚",
        "Personal Information": "👤",
        "Family & Support": "🏠",
        "Lifestyle & Attendance": "🕒",
        "Other Information": "⚙️"
    }

    # =================================================
    # INPUT FORM
    # =================================================

    st.markdown("### 👨‍🎓 Student Profile")

    with st.form("student_prediction_form"):

        st.markdown("#### Student Identification")
        st.caption(
            "Enter the student's identity before generating the assessment."
        )

        identity_col1, identity_col2 = st.columns(2)

        with identity_col1:
            student_name = st.text_input(
                "Student Name",
                value="New Student",
                placeholder="Enter student name"
            )

        with identity_col2:
            student_id = st.text_input(
                "Student ID",
                value="NEW001",
                placeholder="Enter student ID"
            )

        st.divider()

        st.markdown("### 🧾 Academic & Personal Information")
        st.caption(
            "Default values are initialized using dataset statistics. "
            "Adjust them to represent the student being assessed."
        )

        input_values = {}

        # Feature groups are displayed in tabs.
        tabs = st.tabs([
            f"{group_icons[group]} {group}"
            for group in group_order
        ])

        for tab, group in zip(tabs, group_order):

            with tab:

                group_features = grouped_features[group]

                if not group_features:
                    st.info("No features assigned to this category.")
                    continue

                st.markdown(
                    f"**{group_icons[group]} {group}**"
                )

                st.markdown(
                    '<div class="pr-section-note">'
                    'Complete the available fields below.'
                    '</div>',
                    unsafe_allow_html=True
                )

                columns = st.columns(2)

                for index, feature in enumerate(group_features):

                    with columns[index % 2]:

                        series = get_feature_defaults(feature)
                        label = feature.replace("_", " ").title()

                        if series.empty:
                            st.warning(
                                f"No dataset values found for {label}."
                            )
                            input_values[feature] = 0
                            continue

                        if (
                            pd.api.types.is_numeric_dtype(series)
                            and not pd.api.types.is_bool_dtype(series)
                        ):

                            median = float(series.median())
                            minimum = float(series.min())
                            maximum = float(series.max())

                            if minimum == maximum:

                                input_values[feature] = median

                                st.number_input(
                                    label,
                                    value=median,
                                    disabled=True,
                                    key=f"input_{feature}"
                                )

                            elif pd.api.types.is_integer_dtype(series):

                                input_values[feature] = st.number_input(
                                    label,
                                    min_value=int(minimum),
                                    max_value=int(maximum),
                                    value=int(round(median)),
                                    step=1,
                                    key=f"input_{feature}"
                                )

                            else:

                                input_values[feature] = st.number_input(
                                    label,
                                    min_value=minimum,
                                    max_value=maximum,
                                    value=median,
                                    step=0.1,
                                    key=f"input_{feature}"
                                )

                        else:

                            choices = sorted(
                                series.dropna().astype(str).unique().tolist()
                            )

                            if not choices:
                                input_values[feature] = ""
                            else:
                                input_values[feature] = st.selectbox(
                                    label,
                                    choices,
                                    key=f"input_{feature}"
                                )

        st.divider()

        st.markdown("### 🚀 Ready to Analyze?")

        st.caption(
            "The trained classification and regression models "
            "will process the submitted student information."
        )

        submitted = st.form_submit_button(
            "✨ Generate AI Risk Assessment",
            use_container_width=True
        )

    # =================================================
    # PREDICTION ENGINE
    # =================================================

    if submitted:

        try:

            if not student_name.strip() or not student_id.strip():
                st.error(
                    "Please enter both Student Name and Student ID."
                )
                st.stop()

            input_df = pd.DataFrame(
                [input_values],
                columns=features
            )

            prediction = classifier.predict(input_df)[0]

            probabilities = None

            if hasattr(classifier, "predict_proba"):

                probabilities = classifier.predict_proba(
                    input_df
                )[0]

            # =================================================
            # PREDICTION RESULT
            # =================================================

            st.divider()

            st.markdown("## 🧠 AI Assessment Result")

            color = get_risk_color(str(prediction))

            st.markdown(
                f"""
                <div class="pr-result"
                     style="border-left: 6px solid {color};">
                    <div class="pr-result-label">
                        AI PREDICTED ACADEMIC RISK
                    </div>
                    <div class="pr-result-value"
                         style="color:{color};">
                        {prediction}
                    </div>
                    <div class="pr-result-meta">
                        Student: {student_name}
                        &nbsp; | &nbsp;
                        Student ID: {student_id}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # =================================================
            # CLASS PROBABILITIES
            # =================================================

            probability_data = None

            if probabilities is not None:

                st.markdown("### 🎯 Risk Probability Analysis")

                probability_data = pd.DataFrame({
                    "Risk Category": classifier.classes_,
                    "Probability": probabilities
                })

                probability_data["Probability"] = (
                    probability_data["Probability"] * 100
                )

                risk_colors = {
                    "High Risk": "#EF4444",
                    "Medium Risk": "#F59E0B",
                    "Low Risk": "#10B981"
                }

                probability_columns = st.columns(
                    len(probability_data)
                )

                for index, row in probability_data.iterrows():

                    category = str(row["Risk Category"])
                    probability = float(row["Probability"])

                    category_color = risk_colors.get(
                        category,
                        "#60A5FA"
                    )

                    with probability_columns[index]:

                        st.markdown(
                            f"""
                            <div class="pr-result"
                                 style="padding:18px; min-height:125px;">
                                <div class="pr-result-label">
                                    {category.upper()}
                                </div>
                                <div class="pr-result-value"
                                     style="font-size:27px; color:{category_color};">
                                    {probability:.2f}%
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.progress(
                            max(0.0, min(1.0, probability / 100))
                        )

                st.markdown("#### 📊 Risk Category Comparison")

                fig = px.bar(
                    probability_data,
                    x="Risk Category",
                    y="Probability",
                    color="Risk Category",
                    color_discrete_map=risk_colors,
                    text_auto=".2f",
                    template="plotly_dark"
                )

                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(
                        color="#E2E8F0",
                        family="Inter"
                    ),
                    yaxis_title="Prediction Probability (%)",
                    xaxis_title="Risk Category",
                    yaxis=dict(range=[0, 110]),
                    showlegend=False,
                    height=390,
                    margin=dict(l=20, r=20, t=35, b=20)
                )

                fig.update_traces(
                    textposition="outside",
                    marker_line_width=0
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =================================================
            # REGRESSION PREDICTION
            # =================================================

            predicted_marks = None

            if regressor is not None:

                st.markdown("### 🎓 Academic Marks Forecast")

                regression_features = metadata.get(
                    "regression_features",
                    []
                )

                if (
                    regression_features
                    and hasattr(regressor, "n_features_in_")
                    and len(regression_features)
                    == regressor.n_features_in_
                ):

                    regression_input = input_df.reindex(
                        columns=regression_features
                    )

                    predicted_marks = float(
                        regressor.predict(regression_input)[0]
                    )

                    predicted_marks = float(
                        np.clip(predicted_marks, 0, 100)
                    )

                    mark_col1, mark_col2 = st.columns(2)

                    with mark_col1:

                        st.markdown(
                            f"""
                            <div class="pr-result">
                                <div class="pr-result-label">
                                    ESTIMATED FINAL MARKS
                                </div>
                                <div class="pr-result-value">
                                    {predicted_marks:.2f}/100
                                </div>
                                <div class="pr-result-meta">
                                    Regression model estimate
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    with mark_col2:

                        st.markdown("#### Marks Progress")

                        st.progress(
                            predicted_marks / 100
                        )

                        st.metric(
                            "Estimated Score",
                            f"{predicted_marks:.2f}%"
                        )

                else:

                    st.info(
                        "Regression model input configuration "
                        "does not match the available metadata."
                    )

            # =================================================
            # DOWNLOADABLE REPORT
            # =================================================

            st.divider()

            st.markdown("### 📄 Student Prediction Report")

            report_data = {
                "Student Name": student_name,
                "Student ID": student_id,
                "Predicted Risk": str(prediction)
            }

            if probability_data is not None:

                for _, row in probability_data.iterrows():

                    report_data[
                        f"{row['Risk Category']} Probability (%)"
                    ] = round(
                        float(row["Probability"]), 2
                    )

            if predicted_marks is not None:

                report_data[
                    "Estimated Final Marks"
                ] = round(predicted_marks, 2)

            report_df = pd.DataFrame([report_data])

            st.dataframe(
                report_df,
                hide_index=True,
                use_container_width=True
            )

            st.download_button(
                "⬇️ Download Student Prediction Report",
                data=report_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name=f"{student_id}_prediction_report.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.caption(
                "Educational demonstration only. Predictions are "
                "estimates and should not be treated as definitive "
                "judgements about a student's future."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")



# -------------------------------------------------
# STUDENT RECORDS
# -------------------------------------------------


elif page == "Student Records":

    st.title("📚 Student Intelligence Center")
    st.caption(
        "Explore academic records, analyze student performance "
        "and identify important academic patterns."
    )

    st.markdown("""
    <style>
    .record-card {
        background: linear-gradient(135deg,#192D49,#101C30);
        border: 1px solid #34516F;
        border-radius: 15px;
        padding: 20px;
        margin-bottom: 12px;
    }
    .record-label {
        color: #A9BCD5;
        font-size: 12px;
        font-weight: 600;
    }
    .record-value {
        color: #F8FAFC;
        font-size: 25px;
        font-weight: 800;
        margin-top: 8px;
    }
    </style>
    """, unsafe_allow_html=True)

    # =================================================
    # DATA OVERVIEW
    # =================================================

    st.markdown("## 📊 Dataset Overview")

    total_records = len(df)
    total_columns = len(df.columns)

    student_id_count = (
        df["student_id"].nunique()
        if "student_id" in df.columns
        else total_records
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Total Records", f"{total_records:,}")
    metric2.metric("Unique IDs", f"{student_id_count:,}")
    metric3.metric("Total Features", total_columns)
    metric4.metric(
        "Missing Values",
        f"{int(df.isnull().sum().sum()):,}"
    )

    st.divider()

    # =================================================
    # SEARCH AND FILTERS
    # =================================================

    st.markdown("## 🔎 Search & Advanced Filters")

    filter1, filter2 = st.columns(2)

    with filter1:
        search = st.text_input(
            "Search Student ID or Name",
            placeholder="Enter student ID or name..."
        )

    with filter2:
        available_risks = (
            sorted(df["risk_level"].dropna().unique().tolist())
            if "risk_level" in df.columns
            else []
        )

        if available_risks:
            selected_risk = st.selectbox(
                "Academic Risk Category",
                ["All Categories"] + available_risks
            )
        else:
            selected_risk = "All Categories"
            st.selectbox(
                "Academic Risk Category",
                ["Unavailable in dataset"],
                disabled=True
            )

    filtered_df = df.copy()

    search_columns = [
        column for column in ["student_id", "student_name"]
        if column in filtered_df.columns
    ]

    if search and search_columns:

        mask = pd.Series(
            False,
            index=filtered_df.index
        )

        for column in search_columns:
            mask |= (
                filtered_df[column]
                .astype(str)
                .str.contains(
                    search,
                    case=False,
                    na=False,
                    regex=False
                )
            )

        filtered_df = filtered_df[mask]

    if (
        "risk_level" in filtered_df.columns
        and selected_risk != "All Categories"
    ):
        filtered_df = filtered_df[
            filtered_df["risk_level"] == selected_risk
        ]

    # Additional academic filters
    academic_columns = [
        column for column in [
            "G1",
            "G2",
            "absences",
            "studytime",
            "failures"
        ]
        if column in filtered_df.columns
        and pd.api.types.is_numeric_dtype(filtered_df[column])
        and filtered_df[column].nunique() > 1
    ]

    if academic_columns:

        with st.expander("⚙️ Additional Academic Filters"):

            selected_feature = st.selectbox(
                "Filter by academic feature",
                ["None"] + academic_columns
            )

            if selected_feature != "None":

                minimum = float(
                    filtered_df[selected_feature].min()
                )

                maximum = float(
                    filtered_df[selected_feature].max()
                )

                selected_range = st.slider(
                    f"Select {selected_feature} range",
                    min_value=minimum,
                    max_value=maximum,
                    value=(minimum, maximum)
                )

                filtered_df = filtered_df[
                    filtered_df[selected_feature].between(
                        selected_range[0],
                        selected_range[1]
                    )
                ]

    st.divider()

    # =================================================
    # FILTERED RESULTS
    # =================================================

    st.markdown("## 📋 Student Records")

    st.write(
        f"Showing **{len(filtered_df):,}** records "
        f"out of **{total_records:,}** total records."
    )

    if not filtered_df.empty:

        display_columns = [
            column for column in [
                "student_id",
                "student_name",
                "course",
                "G1",
                "G2",
                "absences",
                "failures",
                "risk_level"
            ]
            if column in filtered_df.columns
        ]

        if not display_columns:
            display_columns = filtered_df.columns.tolist()

        st.dataframe(
            filtered_df[display_columns],
            hide_index=True,
            use_container_width=True,
            height=360
        )

        # =================================================
        # STUDENT PROFILE
        # =================================================

        st.divider()

        st.markdown("## 👤 Individual Student Profile")

        if "student_id" in filtered_df.columns:

            student_ids = (
                filtered_df["student_id"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            if student_ids:

                selected_student = st.selectbox(
                    "Select a student to inspect",
                    student_ids
                )

                profile_matches = filtered_df[
                    filtered_df["student_id"].astype(str)
                    == selected_student
                ]

                if not profile_matches.empty:

                    profile = profile_matches.iloc[0]

                    student_name = profile.get(
                        "student_name",
                        "Not available"
                    )

                    st.markdown(
                        f"### 🎓 {student_name}"
                    )

                    profile1, profile2, profile3 = st.columns(3)

                    profile1.metric(
                        "Student ID",
                        selected_student
                    )

                    if "G1" in profile.index:
                        profile2.metric(
                            "First Exam",
                            f"{profile['G1']}"
                        )

                    if "G2" in profile.index:
                        profile3.metric(
                            "Second Exam",
                            f"{profile['G2']}"
                        )

                    profile_columns = [
                        column for column in [
                            "age",
                            "sex",
                            "course",
                            "studytime",
                            "absences",
                            "failures",
                            "attendance_pct_estimated",
                            "study_hours_daily_estimated",
                            "previous_backlogs"
                        ]
                        if column in profile.index
                    ]

                    if profile_columns:

                        profile_data = pd.DataFrame({
                            "Feature": profile_columns,
                            "Value": [
                                profile[column]
                                for column in profile_columns
                            ]
                        })

                        st.dataframe(
                            profile_data,
                            hide_index=True,
                            use_container_width=True
                        )

                    # Academic performance chart
                    marks_columns = [
                        column for column in ["G1", "G2"]
                        if column in profile.index
                    ]

                    if marks_columns:

                        marks_data = pd.DataFrame({
                            "Examination": marks_columns,
                            "Marks": [
                                profile[column]
                                for column in marks_columns
                            ]
                        })

                        fig = px.bar(
                            marks_data,
                            x="Examination",
                            y="Marks",
                            title="Student Examination Performance",
                            text_auto=True,
                            template="plotly_dark"
                        )

                        fig.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#E2E8F0"),
                            yaxis=dict(range=[0, 20])
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

        else:
            st.info(
                "Student ID column is unavailable. "
                "Individual profile selection cannot be enabled."
            )

    else:
        st.warning(
            "No student records match the selected search "
            "and filter conditions."
        )

    # =================================================
    # DATA DOWNLOAD
    # =================================================

    st.divider()

    st.markdown("## 📥 Export Student Data")

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download Filtered Student Records",
        data=csv_data,
        file_name="edupredict_student_records.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.caption(
        "EduPredict AI | Student Records & Academic Analytics"
    )



# -------------------------------------------------
# MODEL PERFORMANCE
# -------------------------------------------------

elif page == "Model Performance":

    st.title("📊 Model Performance")
    st.caption("Evaluation dashboard | Classification and Regression")

    # -----------------------------
    # Helper: Normalize percentages
    # -----------------------------
    def metric_ratio(value):
        try:
            value = float(value)
            if pd.isna(value):
                return 0.0
            return value / 100 if abs(value) > 1 else value
        except (TypeError, ValueError):
            return 0.0

    def safe_number(value):
        try:
            value = float(value)
            return value if pd.notna(value) else 0.0
        except (TypeError, ValueError):
            return 0.0

    # -----------------------------
    # CLASSIFICATION PERFORMANCE
    # -----------------------------
    st.subheader("🎯 Classification Performance")

    model_metrics = find_model_metrics() or {}

    accuracy = metric_ratio(model_metrics.get("accuracy", 0))
    precision = metric_ratio(model_metrics.get("precision_macro", 0))
    recall = metric_ratio(model_metrics.get("recall_macro", 0))
    f1 = metric_ratio(model_metrics.get("f1_macro", 0))

    if model_metrics:

        k1, k2, k3, k4 = st.columns(4)

        k1.metric("Accuracy", f"{accuracy:.2%}")
        k2.metric("Precision", f"{precision:.2%}")
        k3.metric("Recall", f"{recall:.2%}")
        k4.metric("F1 Score", f"{f1:.2%}")

        st.caption(
            "These metrics represent the saved evaluation report. "
            "They should not be interpreted as guaranteed real-world performance."
        )

    else:
        st.warning("Classification metrics could not be located.")

    st.divider()

    # -----------------------------
    # MODEL COMPARISON
    # -----------------------------
    st.subheader("📈 Classification Model Comparison")

    comparison = []

    if isinstance(classification_results, dict):

        for name, details in classification_results.items():

            if not isinstance(details, dict):
                continue

            metrics = details.get("metrics", {})

            if not isinstance(metrics, dict):
                continue

            comparison.append({
                "Model": str(name),
                "Accuracy": metric_ratio(metrics.get("accuracy", 0)),
                "Precision": metric_ratio(metrics.get("precision_macro", 0)),
                "Recall": metric_ratio(metrics.get("recall_macro", 0)),
                "F1 Score": metric_ratio(metrics.get("f1_macro", 0))
            })

    if comparison:

        comparison_df = pd.DataFrame(comparison)

        comparison_df = comparison_df.sort_values(
            by="Accuracy",
            ascending=False
        ).reset_index(drop=True)

        best_model = comparison_df.iloc[0]

        st.markdown("#### 🏆 Best Performing Model")

        st.success(
            f"{best_model['Model']} achieved the highest recorded accuracy "
            f"of {best_model['Accuracy']:.2%} among the models listed."
        )

        # Comparison table
        st.markdown("#### Detailed Metrics")

        st.dataframe(
            comparison_df.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1 Score": "{:.2%}"
            }),
            hide_index=True,
            use_container_width=True
        )

        # Interactive comparison chart
        st.markdown("#### Metric Comparison")

        chart_df = comparison_df.melt(
            id_vars="Model",
            value_vars=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            chart_df,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            text_auto=".1%",
            title="Classification Metrics Across Models",
            labels={
                "Score": "Performance Score",
                "Model": "Machine Learning Model"
            }
        )

        fig.update_layout(
            yaxis=dict(
                tickformat=".0%",
                range=[0, 1.05],
                title="Score"
            ),
            xaxis_title="Model",
            legend_title="Evaluation Metric",
            height=450,
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.info("No model comparison data is available.")

    st.divider()

    # -----------------------------
    # REGRESSION PERFORMANCE
    # -----------------------------
    st.subheader("📉 Regression Performance")

    if isinstance(regression_results, dict) and regression_results:

        mae = safe_number(regression_results.get("mae", 0))
        rmse = safe_number(regression_results.get("rmse", 0))
        r2_score = safe_number(regression_results.get("r2_score", 0))

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Mean Absolute Error",
            f"{mae:.3f}"
        )

        r2.metric(
            "Root Mean Squared Error",
            f"{rmse:.3f}"
        )

        r3.metric(
            "R² Score",
            f"{r2_score:.3f}"
        )

        st.markdown("#### Understanding Regression Metrics")

        info1, info2, info3 = st.columns(3)

        with info1:
            st.markdown("**MAE**")
            st.caption(
                "Average absolute difference between predicted and actual marks. "
                "Lower is better."
            )

        with info2:
            st.markdown("**RMSE**")
            st.caption(
                "Measures prediction error while penalizing larger errors more heavily. "
                "Lower is better."
            )

        with info3:
            st.markdown("**R² Score**")
            st.caption(
                "Indicates how much variation in the target is explained by the model. "
                "Closer to 1 is generally better."
            )

    else:
        st.info("Regression evaluation metrics are not available.")

    st.divider()

    # -----------------------------
    # EVALUATION SUMMARY
    # -----------------------------
    st.subheader("📋 Evaluation Summary")

    summary_col1, summary_col2 = st.columns(2)

    with summary_col1:
        st.markdown("**Classification**")
        st.write(
            "Predicts student risk categories: High Risk, Medium Risk "
            "and Low Risk."
        )

    with summary_col2:
        st.markdown("**Regression**")
        st.write(
            "Estimates students' final academic marks using the trained "
            "regression model."
        )

    st.caption(
        "Note: Reported results are based on the saved test evaluation. "
        "The dataset contains course observations and synthetic/estimated "
        "features, so results should be treated as an educational demonstration."
    )


# -------------------------------------------------
# EXPLAINABLE AI
# -------------------------------------------------

elif page == "Explainable AI":

    st.title("🧠 Explainable AI Intelligence Center")
    st.caption("SHAP-powered model transparency and student risk analysis")

    # =================================================
    # CUSTOM STYLING
    # =================================================

    st.markdown("""
    <style>
    .ai-card {
        background: linear-gradient(135deg, #172943, #101C30);
        border: 1px solid #304966;
        border-radius: 15px;
        padding: 20px;
        margin-bottom: 12px;
    }
    .ai-label {
        color: #94A3B8;
        font-size: 13px;
        margin-bottom: 7px;
    }
    .ai-value {
        color: #F1F5F9;
        font-size: 23px;
        font-weight: 800;
    }
    </style>
    """, unsafe_allow_html=True)

    # =================================================
    # GLOBAL FEATURE IMPORTANCE
    # =================================================

    st.subheader("🌍 Global Feature Intelligence")

    st.write(
        "Explore which features have the greatest influence "
        "on model predictions across the evaluated observations."
    )

    importance_image = REPORT_DIR / "global_feature_importance.png"
    importance_csv = REPORT_DIR / "global_importance.csv"

    if importance_image.exists():

        with st.container(border=True):
            st.markdown("#### Global Feature Importance")
            st.image(
                str(importance_image),
                use_container_width=True
            )

    else:
        st.info("Global feature importance image not found.")

    if importance_csv.exists():

        try:
            importance_df = pd.read_csv(importance_csv)

            if not importance_df.empty:

                st.markdown("#### 📊 Feature Importance Data")

                st.dataframe(
                    importance_df,
                    hide_index=True,
                    use_container_width=True
                )

                st.download_button(
                    "⬇️ Download Feature Importance CSV",
                    data=importance_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="global_feature_importance.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.warning(f"Could not read feature importance data: {e}")

    else:
        st.info("Global feature importance CSV not found.")

    st.divider()

    # =================================================
    # SHAP RISK ANALYSIS
    # =================================================

    st.subheader("📈 SHAP Risk Analysis")

    st.write(
        "Examine how features contribute to the model's "
        "High Risk, Medium Risk and Low Risk predictions."
    )

    plot_options = {
        "High Risk": "shap_beeswarm_high_risk.png",
        "Medium Risk": "shap_beeswarm_medium_risk.png",
        "Low Risk": "shap_beeswarm_low_risk.png",
        "Overall Summary": "shap_summary.png"
    }

    selected_plot = st.selectbox(
        "Select SHAP visualization",
        list(plot_options.keys())
    )

    selected_image = REPORT_DIR / plot_options[selected_plot]

    if selected_image.exists():

        with st.container(border=True):
            st.markdown(f"#### 🔍 {selected_plot} Explanation")

            st.image(
                str(selected_image),
                use_container_width=True
            )

    else:
        st.warning(
            f"The visualization for {selected_plot} was not found."
        )

    st.caption(
        "SHAP values describe how features influence a particular "
        "model output relative to its baseline. Interpretation depends "
        "on the class and output being explained."
    )

    st.divider()

    # =================================================
    # INDIVIDUAL STUDENT EXPLANATION
    # =================================================

    st.subheader("🎯 Individual Student Intelligence")

    st.write(
        "Inspect the saved explanation for an individual student "
        "and understand the model's prediction."
    )

    explanation_path = REPORT_DIR / "explanation.json"

    if explanation_path.exists():

        try:
            with open(
                explanation_path,
                "r",
                encoding="utf-8"
            ) as file:
                explanation = json.load(file)

            student_id = explanation.get("student_id", "N/A")
            predicted_risk = explanation.get("predicted_risk", "N/A")

            # Student summary
            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Student Identification",
                    str(student_id)
                )

            with col2:
                st.metric(
                    "Predicted Risk Category",
                    str(predicted_risk)
                )

            # Waterfall visualization
            waterfall_image = REPORT_DIR / "individual_waterfall.png"

            st.markdown("#### 🧩 Individual SHAP Waterfall Analysis")

            if waterfall_image.exists():

                with st.container(border=True):
                    st.image(
                        str(waterfall_image),
                        use_container_width=True
                    )

            else:
                st.info("Individual waterfall image not found.")

            # =================================================
            # FEATURE CONTRIBUTIONS
            # =================================================

            st.markdown("#### 📌 Feature Contribution Analysis")

            contributions = explanation.get(
                "top_contributing_features",
                []
            )

            if contributions:

                contribution_df = pd.DataFrame(contributions)

                # Detect SHAP column
                shap_column = next(
                    (
                        col for col in [
                            "shap_contribution",
                            "shap_value",
                            "contribution"
                        ]
                        if col in contribution_df.columns
                    ),
                    None
                )

                # Detect feature name column
                feature_column = next(
                    (
                        col for col in [
                            "feature",
                            "feature_name",
                            "name"
                        ]
                        if col in contribution_df.columns
                    ),
                    None
                )

                if shap_column:

                    contribution_df[shap_column] = pd.to_numeric(
                        contribution_df[shap_column],
                        errors="coerce"
                    )

                    valid_df = contribution_df.dropna(
                        subset=[shap_column]
                    ).copy()

                    positive_df = valid_df[
                        valid_df[shap_column] > 0
                    ]

                    negative_df = valid_df[
                        valid_df[shap_column] < 0
                    ]

                    # Contribution overview
                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Features Analyzed",
                        len(valid_df)
                    )

                    c2.metric(
                        "Positive Contributions",
                        len(positive_df)
                    )

                    c3.metric(
                        "Negative Contributions",
                        len(negative_df)
                    )

                    st.caption(
                        "Positive and negative values indicate direction "
                        "relative to the specific model output explained. "
                        "They should not automatically be interpreted as "
                        "increasing or reducing overall student risk."
                    )

                    # Contribution chart
                    if not valid_df.empty and feature_column:

                        st.markdown("#### 📊 SHAP Contribution Chart")

                        chart_df = valid_df.copy()

                        chart_df[feature_column] = (
                            chart_df[feature_column].astype(str)
                        )

                        chart_df = chart_df.sort_values(
                            shap_column,
                            key=lambda x: x.abs(),
                            ascending=True
                        )

                        fig = px.bar(
                            chart_df,
                            x=shap_column,
                            y=feature_column,
                            orientation="h",
                            color=shap_column,
                            color_continuous_scale="RdBu",
                            title="Feature Contributions to the Explained Output",
                            labels={
                                shap_column: "SHAP Contribution",
                                feature_column: "Feature"
                            }
                        )

                        fig.update_layout(
                            height=500,
                            template="plotly_dark",
                            coloraxis_showscale=False,
                            yaxis_title="Feature",
                            xaxis_title="SHAP Value"
                        )

                        fig.add_vline(
                            x=0,
                            line_dash="dash",
                            line_color="white"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    # Positive contributions
                    st.markdown("#### 🔴 Positive SHAP Contributions")

                    if not positive_df.empty:

                        st.dataframe(
                            positive_df.sort_values(
                                shap_column,
                                ascending=False
                            ),
                            hide_index=True,
                            use_container_width=True
                        )

                    else:
                        st.info("No positive contributions available.")

                    # Negative contributions
                    st.markdown("#### 🔵 Negative SHAP Contributions")

                    if not negative_df.empty:

                        st.dataframe(
                            negative_df.sort_values(
                                shap_column,
                                ascending=True
                            ),
                            hide_index=True,
                            use_container_width=True
                        )

                    else:
                        st.info("No negative contributions available.")

                else:
                    st.info(
                        "SHAP contribution column was not identified. "
                        "Displaying the original contribution data."
                    )

                # Complete table
                st.markdown("#### Complete Feature Contribution Table")

                st.dataframe(
                    contribution_df,
                    hide_index=True,
                    use_container_width=True
                )

                st.download_button(
                    "⬇️ Download Student Explanation CSV",
                    data=contribution_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name=f"{student_id}_shap_explanation.csv",
                    mime="text/csv"
                )

            else:
                st.info("No individual feature contributions available.")

        except Exception as e:
            st.error(f"Could not load individual explanation: {e}")

    else:
        st.info("Individual explanation report not found.")

    st.divider()

    # =================================================
    # FOOTER
    # =================================================

    st.caption(
        "EduPredict AI | Explainable Machine Learning | "
        "SHAP-Based Academic Risk Analysis"
    )
# -------------------------------------------------
# FOOTER
# -------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("EduPredict AI | Academic Risk Analytics")
st.sidebar.caption("For educational demonstration only.")
