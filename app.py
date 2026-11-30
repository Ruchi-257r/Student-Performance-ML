
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance Intelligence",
    page_icon="🎓",
    layout="wide"
)

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
    color: #172b4d;
}
h1, h2, h3, h4, p, label {
    color: #172b4d;
}
[data-testid="stSidebar"] {
    background-color: #10243b;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #dce5ef;
}
[data-testid="stMetricLabel"] {
    color: #52647a !important;
}
[data-testid="stMetricValue"] {
    color: #10243b !important;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATA AND MODEL
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv("data/processed/student_cleaned.csv")

@st.cache_resource
def load_model():
    return joblib.load("models/best_model.pkl")

try:
    df = load_data()
    model = load_model()
    model_results = pd.read_csv("models/model_comparison.csv")

except FileNotFoundError:
    st.error(
        "Project files not found. Run analysis.py and train_model.py first."
    )
    st.stop()

FEATURES = [
    "school", "sex", "age", "address", "famsize",
    "Pstatus", "Medu", "Fedu", "Mjob", "Fjob",
    "reason", "guardian", "traveltime", "studytime",
    "failures", "schoolsup", "famsup", "paid",
    "activities", "nursery", "higher", "internet",
    "romantic", "famrel", "freetime", "goout",
    "Dalc", "Walc", "health", "absences"
]

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("STUDENT AI")
st.sidebar.caption("Performance Intelligence System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Data Explorer",
        "Academic Analysis",
        "ML Model Evaluation",
        "Student Prediction",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Python | Pandas | Scikit-learn | Streamlit")

# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.title("Student Performance Intelligence")
    st.write("Academic analytics and machine learning insights")

    st.info(
        "Dataset: UCI Student Performance - Mathematics records. "
        "395 student observations."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Students", len(df))
    c2.metric("Average Grade", f"{df['G3'].mean():.2f}/20")
    c3.metric("Highest Grade", f"{df['G3'].max():.0f}/20")
    c4.metric("Average Absences", f"{df['absences'].mean():.1f}")

    st.markdown("## Academic Performance Distribution")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            df,
            x="G3",
            nbins=20,
            title="Final Grade Distribution",
            color_discrete_sequence=["#2878b5"]
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        performance_counts = (
            df["Performance"].value_counts().reset_index()
        )
        performance_counts.columns = ["Performance", "Students"]

        fig = px.pie(
            performance_counts,
            names="Performance",
            values="Students",
            hole=0.45,
            title="Performance Categories"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("## Study Time vs Final Grade")

    fig = px.box(
        df,
        x="studytime",
        y="G3",
        color="sex",
        title="Study Time and Academic Performance"
    )
    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# DATA EXPLORER
# ==========================================

elif page == "Data Explorer":

    st.title("Student Data Explorer")

    st.write("Explore and filter the original student records.")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.multiselect(
            "Select Gender",
            df["sex"].unique(),
            default=list(df["sex"].unique())
        )

    with col2:
        schools = st.multiselect(
            "Select School",
            df["school"].unique(),
            default=list(df["school"].unique())
        )

    with col3:
        study = st.multiselect(
            "Study Time",
            sorted(df["studytime"].unique()),
            default=list(sorted(df["studytime"].unique()))
        )

    filtered = df[
        (df["sex"].isin(gender)) &
        (df["school"].isin(schools)) &
        (df["studytime"].isin(study))
    ]

    st.metric("Filtered Student Records", len(filtered))

    st.dataframe(
        filtered,
        use_container_width=True,
        height=400
    )

    st.download_button(
        "Download Filtered Dataset",
        filtered.to_csv(index=False),
        "filtered_student_data.csv",
        "text/csv"
    )

# ==========================================
# ACADEMIC ANALYSIS
# ==========================================

elif page == "Academic Analysis":

    st.title("Exploratory Data Analysis")

    st.markdown("### 1. Gender-wise Performance")

    fig = px.box(
        df,
        x="sex",
        y="G3",
        color="sex",
        title="Final Grades by Gender"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 2. Parental Education")

    parent_data = df.groupby(
        "Medu", as_index=False
    )["G3"].mean()

    fig = px.bar(
        parent_data,
        x="Medu",
        y="G3",
        title="Mother's Education vs Average Final Grade",
        labels={
            "Medu": "Mother's Education Level",
            "G3": "Average Final Grade"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 3. Absences Analysis")

    fig = px.scatter(
        df,
        x="absences",
        y="G3",
        color="Performance",
        title="School Absences vs Final Grade"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 4. Correlation Analysis")

    numerical = df.select_dtypes(include=np.number)

    fig = px.imshow(
        numerical.corr(),
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Numerical Feature Correlation"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 5. Study Time Analysis")

    study_data = df.groupby(
        "studytime", as_index=False
    )["G3"].mean()

    fig = px.bar(
        study_data,
        x="studytime",
        y="G3",
        title="Average Final Grade by Study Time"
    )

    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# MACHINE LEARNING EVALUATION
# ==========================================

elif page == "ML Model Evaluation":

    st.title("Machine Learning Model Evaluation")

    st.write("Comparison of three regression algorithms.")

    st.dataframe(
        model_results,
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        model_results,
        x="Model",
        y="RMSE",
        color="Model",
        title="Model Comparison - RMSE"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
        model_results,
        x="Model",
        y="R2_Score",
        color="Model",
        title="Model Comparison - R² Score"
    )

    st.plotly_chart(fig, use_container_width=True)

    best = model_results.sort_values("RMSE").iloc[0]

    st.success(
        f"Best model: {best['Model']} | "
        f"RMSE: {best['RMSE']} | R²: {best['R2_Score']}"
    )

    st.caption(
        "Evaluation uses a held-out test set from a random split. "
        "Results are exploratory and should not be interpreted "
        "as guaranteed real-world predictive performance."
    )

# ==========================================
# STUDENT PREDICTION
# ==========================================

elif page == "Student Prediction":

    st.title("Individual Student Performance Prediction")

    st.write(
        "Enter student details to estimate their final Mathematics grade."
    )

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            school = st.selectbox("School", ["GP", "MS"])
            sex = st.selectbox("Gender", ["F", "M"])
            age = st.slider("Age", 15, 22, 17)
            address = st.selectbox("Address", ["U", "R"])
            famsize = st.selectbox("Family Size", ["GT3", "LE3"])
            Pstatus = st.selectbox("Parent Status", ["T", "A"])
            Medu = st.selectbox("Mother Education", [0, 1, 2, 3, 4])
            Fedu = st.selectbox("Father Education", [0, 1, 2, 3, 4])
            Mjob = st.selectbox("Mother Job", [
                "teacher", "health", "services", "at_home", "other"
            ])
            Fjob = st.selectbox("Father Job", [
                "teacher", "health", "services", "at_home", "other"
            ])

        with col2:
            reason = st.selectbox("School Choice Reason", [
                "course", "home", "reputation", "other"
            ])
            guardian = st.selectbox("Guardian", [
                "mother", "father", "other"
            ])
            traveltime = st.selectbox("Travel Time", [1, 2, 3, 4])
            studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4])
            failures = st.selectbox("Past Class Failures", [0, 1, 2, 3])
            schoolsup = st.selectbox("School Support", ["yes", "no"])
            famsup = st.selectbox("Family Support", ["yes", "no"])
            paid = st.selectbox("Extra Paid Classes", ["yes", "no"])
            activities = st.selectbox("Extra Activities", ["yes", "no"])
            nursery = st.selectbox("Attended Nursery", ["yes", "no"])

        with col3:
            higher = st.selectbox("Wants Higher Education", ["yes", "no"])
            internet = st.selectbox("Internet Access", ["yes", "no"])
            romantic = st.selectbox("In a Relationship", ["yes", "no"])
            famrel = st.slider("Family Relationship (1-5)", 1, 5, 4)
            freetime = st.slider("Free Time (1-5)", 1, 5, 3)
            goout = st.slider("Going Out (1-5)", 1, 5, 3)
            Dalc = st.slider("Workday Alcohol Indicator (1-5)", 1, 5, 1)
            Walc = st.slider("Weekend Alcohol Indicator (1-5)", 1, 5, 1)
            health = st.slider("Self-reported Health (1-5)", 1, 5, 3)
            absences = st.number_input(
                "School Absences",
                min_value=0,
                max_value=100,
                value=2
            )

        submitted = st.form_submit_button(
            "Predict Final Grade",
            type="primary",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "school": school,
            "sex": sex,
            "age": age,
            "address": address,
            "famsize": famsize,
            "Pstatus": Pstatus,
            "Medu": Medu,
            "Fedu": Fedu,
            "Mjob": Mjob,
            "Fjob": Fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": traveltime,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": nursery,
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": famrel,
            "freetime": freetime,
            "goout": goout,
            "Dalc": Dalc,
            "Walc": Walc,
            "health": health,
            "absences": absences
        }])

        prediction = float(model.predict(input_data)[0])
        prediction = float(np.clip(prediction, 0, 20))

        st.markdown("---")
        st.subheader("Prediction Report")

        st.metric(
            "Estimated Final Grade",
            f"{prediction:.2f}/20"
        )

        if prediction >= 15:
            st.success("High predicted grade range")
        elif prediction >= 10:
            st.info("Moderate predicted grade range")
        else:
            st.warning("Lower predicted grade range")

        report = input_data.copy()
        report["Predicted_G3"] = round(prediction, 2)

        st.download_button(
            "Download Prediction Report",
            report.to_csv(index=False),
            "student_prediction.csv",
            "text/csv"
        )

        st.caption(
            "This is an educational estimate from historical data, "
            "not an official grade or assessment of a student."
        )

# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About Student Performance Intelligence")

    st.markdown("""
    ### Project Objective

    To analyze student academic performance using real-world
    educational data and Machine Learning.

    ### Dataset

    UCI Student Performance Dataset.

    ### Data Science Techniques

    - Data Cleaning
    - Exploratory Data Analysis
    - Statistical Analysis
    - Data Visualization
    - Feature Engineering

    ### Machine Learning

    - Linear Regression
    - Random Forest Regression
    - Gradient Boosting Regression

    ### Evaluation Metrics

    - MAE
    - RMSE
    - R² Score

    ### Technologies

    Python, Pandas, NumPy, Plotly, Scikit-learn, Streamlit and Joblib.

    ### Dataset Limitation

    The dataset contains 395 Mathematics student records.
    Predictions are estimates based on historical patterns.
    The model does not establish causation.
    """)

    st.markdown(
        "[UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)"
    )
