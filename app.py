import streamlit as st
import pandas as pd
from datetime import date
import joblib


# CONFIG
COUNTRIES_CITIES = {
    'Canada': ['Toronto'],
    'France': ['Paris'],
    'Germany': ['Berlin', 'Munich'],
    'India': ['Bangalore', 'Mumbai'],
    'Netherlands': ['Amsterdam'],
    'Poland': ['Warsaw', 'Krakow'],
    'Spain': ['Madrid'],
    'Sweden': ['Stockholm'],
    'UK': ['London'],
    'USA': ['New York', 'San Francisco'],
}

MODEL_FEATURES = [
    'Department',
    'Employment Type',
    'City',
    'Work Mode',
    'Replacement Type',
    'Position Level',
    'Recruitment Type',
    'submission_month',
    'submission_quarter',
    'submission_is_summer',
    'days_to_leaver',
    'is_replacement',
    'leaver_already_left',
    'leaver_far_future',
]

# FEATURE ENGINEERING
def feature_engineering(df):
    df = df.copy()

    df['Submission Date'] = pd.to_datetime(df['Submission Date'], errors='coerce')
    df['Estimated Start Date'] = pd.to_datetime(df['Estimated Start Date'], errors='coerce')
    df['Leaver Departure Date'] = pd.to_datetime(df['Leaver Departure Date'], errors='coerce')

    df['submission_month'] = df['Submission Date'].dt.month
    df['submission_quarter'] = df['Submission Date'].dt.quarter
    df['submission_is_summer'] = df['Submission Date'].dt.month.isin([7, 8]).astype(int)

    df['days_to_leaver'] = (
        df['Leaver Departure Date'] - df['Submission Date']
    ).dt.days

    df['is_replacement'] = (df['Employment Type'] == 'Replacement').astype(int)

    df['leaver_already_left'] = (df['days_to_leaver'] < 0).astype(int)
    df['leaver_far_future'] = (df['days_to_leaver'] > 90).astype(int)

    df['Replacement Type'] = df['Replacement Type'].fillna('None')

    return df


# LOAD MODEL
model = joblib.load("models/xgb_start_date_model.pkl")

# PAGE
st.title("START DATE RECOMMENDATION")

# SIDEBAR
st.sidebar.header("Request Details")

department = st.sidebar.selectbox(
    "Department",
    [None, 'Finance', 'HR', 'IT', 'Legal', 'Logistics', 'Marketing', 'Operations', 'Product', 'R&D', 'Sales'],
    format_func=lambda x: "— select —" if x is None else x
)

employment_type = st.sidebar.selectbox(
    "Employment Type",
    [None, "New Headcount", "Replacement"],
    format_func=lambda x: "— select —" if x is None else x
)

is_replacement = employment_type == "Replacement"

country = st.sidebar.selectbox(
    "Country",
    [None] + list(COUNTRIES_CITIES.keys()),
    format_func=lambda x: "— select —" if x is None else x
)

city_options = COUNTRIES_CITIES.get(country, [])
city = st.sidebar.selectbox(
    "City",
    [None] + city_options,
    format_func=lambda x: "— select —" if x is None else x
)

work_mode = st.sidebar.selectbox(
    "Work Mode",
    [None, "On-site", "Hybrid", "Remote"],
    format_func=lambda x: "— select —" if x is None else x
)

if is_replacement:
    replacement_type = st.sidebar.selectbox(
        "Replacement Type",
        ["Maternity leave", "Employee departure", "Temporary project"]
    )
else:
    replacement_type = "None"
    st.sidebar.selectbox(
        "Replacement Type",
        ["None"],
        disabled=True
    )

position_level = st.sidebar.selectbox(
    "Position Level",
    [None, "Intern", "Junior", "Regular", "Senior", "Expert", "Contractor"],
    format_func=lambda x: "— select —" if x is None else x
)

recruitment_type = st.sidebar.selectbox(
    "Recruitment Type",
    [None, "Internal", "External", "Internal/External"],
    format_func=lambda x: "— select —" if x is None else x
)



if is_replacement:
    leaver_date = st.sidebar.date_input(
        "Leaver Departure Date",
        value=None
    )
else:
    leaver_date = None
    st.sidebar.date_input(
        "Leaver Departure Date",
        value=None,
        disabled=True
    )


estimated_start = st.sidebar.date_input(
    "Estimated Start Date",
    value=None
)

submit = st.sidebar.button("SUBMIT")


# REQUIRED FIELDS CHECK
required_filled = all([
    department,
    employment_type,
    country,
    city,
    work_mode,
    position_level,
    recruitment_type,
    estimated_start,
])

if is_replacement:
    required_filled = required_filled and leaver_date is not None


# BUILD FEATURES (if form filled)
model_input = None
submission_date = date.today()

if required_filled:
    raw = pd.DataFrame([{
        "Submission Date": submission_date,
        "Estimated Start Date": estimated_start,
        "Leaver Departure Date": leaver_date,
        "Department": department,
        "Employment Type": employment_type,
        "City": city,
        "Work Mode": work_mode,
        "Replacement Type": replacement_type,
        "Position Level": position_level,
        "Recruitment Type": recruitment_type,
    }])

    features = feature_engineering(raw)
    model_input = features[MODEL_FEATURES]


# MODEL FEATURES TABLE (transposed, no Arrow errors)
st.subheader("Model Features")

if model_input is not None:
    transposed = model_input.T.rename(columns={0: "Value"})
    transposed["Value"] = transposed["Value"].astype(str)
    st.dataframe(transposed)
else:
    empty = pd.DataFrame(index=MODEL_FEATURES, columns=["Value"])
    st.dataframe(empty)


# PREDICTION
if submit:
    if not required_filled:
        st.warning("Please fill in all required fields before predicting.")
    else:
        pred = model.predict(model_input)[0]
        predicted_date = pd.Timestamp(submission_date) + pd.Timedelta(days=int(pred))
        estimated_date_ts = pd.Timestamp(estimated_start)

        is_realistic = estimated_date_ts >= predicted_date

        st.subheader("Result")

        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.metric("Predicted days to start", f"{pred:.0f} days")

        with col_b:
            st.metric("Predicted start date", predicted_date.strftime("%d %b %Y"))

        with col_c:
            if is_realistic:
                st.success("✅ Estimated start date: **Realistic**")
            else:
                st.error("❌ Estimated start date: **Not realistic**")