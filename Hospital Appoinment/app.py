
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from datetime import date, time, timedelta, datetime
from pandas.api.types import CategoricalDtype


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Patient Smart Appointment System",
    page_icon="🏥",
    layout="wide"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background-color: #F2F8FD;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 1rem;
    max-width: 1250px;
}


/* Main heading */

.main-title {
    color: #123B5D;
    font-size: 36px;
    font-weight: 800;
    text-align: center;
}

.subtitle {
    color: #456781;
    font-size: 17px;
    text-align: center;
    margin-bottom: 20px;
}


/* Section headings */

.section-header {
    color: white;
    padding: 12px 18px;
    border-radius: 9px 9px 0 0;
    font-size: 21px;
    font-weight: 700;
    margin-top: 12px;
    margin-bottom: 12px;
}

.patient-header {
    background: linear-gradient(90deg, #087E8B, #159EAA);
}

.medical-header {
    background: linear-gradient(90deg, #1765B5, #287FD0);
}

.appointment-header {
    background: linear-gradient(90deg, #6040A8, #7954C8);
}

.result-header {
    background: linear-gradient(90deg, #168A53, #26A65B);
}


/* Input labels */

.stTextInput label,
.stNumberInput label,
.stSelectbox label,
.stDateInput label,
.stTimeInput label {
    color: #123B5D !important;
    font-weight: 700 !important;
    font-size: 15px !important;
}


/* Input field backgrounds */

.stNumberInput input,
.stTextInput input,
.stDateInput input,
.stTimeInput input {
    background-color: #C7E2FA !important;
    color: #123B5D !important;
    border: 1.5px solid #76B8F0 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}


/* Selectbox background */

.stSelectbox div[data-baseweb="select"] > div {
    background-color: #C7E2FA !important;
    border: 1.5px solid #76B8F0 !important;
    border-radius: 8px !important;
    color: #123B5D !important;
}


/* Selected dropdown text */

.stSelectbox div[data-baseweb="select"] span {
    color: #123B5D !important;
    font-weight: 600 !important;
}


/* Dropdown menu */

div[data-baseweb="popover"] ul {
    background-color: #DCEEFF !important;
}

div[data-baseweb="popover"] li {
    color: #123B5D !important;
}

div[data-baseweb="popover"] li:hover {
    background-color: #B5D9F7 !important;
}


/* Focus effect */

.stNumberInput input:focus,
.stTextInput input:focus,
.stDateInput input:focus,
.stTimeInput input:focus {
    border: 2px solid #168CBA !important;
    box-shadow: 0 0 4px #76B8F0 !important;
}


/* Waiting days */

.waiting-box {
    background-color: #C7E2FA;
    border: 1.5px solid #76B8F0;
    border-radius: 9px;
    padding: 12px;
    text-align: center;
    color: #123B5D;
    font-weight: 700;
    font-size: 18px;
    margin-top: 10px;
}


/* Predict button */

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #078F91 !important;
    color: white !important;
    border-radius: 9px !important;
    border: none !important;
    height: 52px !important;
    font-size: 17px !important;
    font-weight: 700 !important;
    width: 100%;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #087276 !important;
    border: 1px solid #087276 !important;
}


/* Prediction cards */

.result-card {
    background-color: white;
    border-radius: 12px;
    padding: 22px;
    text-align: center;
    border: 1.5px solid #D4E4EF;
}

.yes-card {
    background-color: #DDF7EA;
    border: 1.5px solid #72D5A0;
}

.no-card {
    background-color: #FFE2E5;
    border: 1.5px solid #F29AA5;
}

.yes-title {
    color: #168B45;
    font-size: 35px;
    font-weight: 800;
}

.no-title {
    color: #DC2626;
    font-size: 35px;
    font-weight: 800;
}

.probability {
    font-size: 27px;
    font-weight: 800;
    color: #123B5D;
}


/* Footer */

.footer {
    color: #456781;
    text-align: center;
    font-size: 13px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "no_show_model.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    bundle = load_model()

    model = bundle["model"]
    scaler = bundle["scaler"]
    encoder = bundle["encoder"]
    features = bundle["features"]

    neighbourhoods = encoder.classes_.tolist()

except Exception as e:
    st.error(f"Unable to load the trained model: {e}")
    st.stop()


# ==========================================
# 4. APPLICATION HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🏥 Patient Smart Appointment System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Predict patient appointment attendance using Machine Learning</div>',
    unsafe_allow_html=True
)

st.info(
    "Educational prediction tool only. Not intended for clinical "
    "decision-making. The dataset originates from Brazil and may not "
    "represent healthcare patterns in other countries. Predictions "
    "are based on historical data and may not always be accurate."
)


# ==========================================
# 5. PATIENT INPUT FORM
# ==========================================

with st.form("prediction_form"):

    # --------------------------------------
    # PATIENT INFORMATION
    # --------------------------------------

    st.markdown(
        '<div class="section-header patient-header">'
        '👤 1. Patient Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age",
            min_value=1,
            max_value=99,
            value=30
        )

    with col2:
        gender = st.selectbox(
            "Gender",
            ["F", "M"]
        )

    with col3:
        neighbourhood = st.selectbox(
            "Neighbourhood",
            neighbourhoods
        )


    # --------------------------------------
    # MEDICAL INFORMATION
    # --------------------------------------

    st.markdown(
        '<div class="section-header medical-header">'
        '✚ 2. Medical Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        scholarship = st.selectbox(
            "Scholarship",
            [0, 1]
        )

        hypertension = st.selectbox(
            "Hypertension",
            [0, 1]
        )

    with col2:
        diabetes = st.selectbox(
            "Diabetes",
            [0, 1]
        )

        alcoholism = st.selectbox(
            "Alcoholism",
            [0, 1]
        )

    with col3:
        handicap = st.selectbox(
            "Handicap",
            [0, 1, 2, 3, 4]
        )

        sms_received = st.selectbox(
            "SMS Received",
            [0, 1]
        )


    # --------------------------------------
    # APPOINTMENT INFORMATION
    # --------------------------------------

    st.markdown(
        '<div class="section-header appointment-header">'
        '📅 3. Appointment Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    today = date.today()

    with col1:
        scheduled_date = st.date_input(
            "Scheduled Date",
            today
        )

    with col2:
        scheduled_time = st.time_input(
            "Scheduled Time",
            time(9, 0)
        )

    with col3:
        appointment_date = st.date_input(
            "Appointment Date",
            today + timedelta(days=7),
            min_value=today
        )


    # Calculate waiting days

    waiting_days = (
        appointment_date - scheduled_date
    ).days

    st.markdown(
        f'<div class="waiting-box">'
        f'📅 Waiting Days: {waiting_days}'
        f'</div>',
        unsafe_allow_html=True
    )

    st.write("")

    submit = st.form_submit_button(
        "🔍 Predict Appointment Status",
        use_container_width=True
    )


# ==========================================
# 6. MODEL PREDICTION
# ==========================================

if submit:

    if waiting_days < 0:

        st.error(
            "Appointment date cannot be earlier than scheduled date."
        )

        st.stop()


    scheduled_dt = datetime.combine(
        scheduled_date,
        scheduled_time
    )

    appointment_dt = datetime.combine(
        appointment_date,
        time.min
    )


    # --------------------------------------
    # PREPARE INPUT DATA
    # --------------------------------------

    input_data = pd.DataFrame([{

        "Age": age,
        "Gender": gender,
        "Neighbourhood": neighbourhood,

        "Scholarship": scholarship,
        "Hipertension": hypertension,
        "Diabetes": diabetes,
        "Alcoholism": alcoholism,
        "Handcap": handicap,
        "SMS_received": sms_received,

        "Appointment_Weekday": appointment_dt.weekday(),

        "Waiting_Days": waiting_days,

        "Scheduled_Weekday": scheduled_dt.weekday(),

        "Scheduled_Hour": scheduled_dt.hour

    }])


    # --------------------------------------
    # ONE-HOT ENCODING
    # --------------------------------------

    categorical_data = input_data[
        ["Gender", "Neighbourhood"]
    ].copy()

    categorical_data["Gender"] = categorical_data[
        "Gender"
    ].astype(
        CategoricalDtype(
            categories=["F", "M"]
        )
    )

    categorical_data["Neighbourhood"] = categorical_data[
        "Neighbourhood"
    ].astype(
        CategoricalDtype(
            categories=neighbourhoods
        )
    )

    dfe = pd.get_dummies(
        categorical_data,
        drop_first=True,
        dtype=int
    )

    input_data.drop(
        ["Gender", "Neighbourhood"],
        axis=1,
        inplace=True
    )

    input_data = pd.concat(
        [input_data, dfe],
        axis=1
    )


    # Numerical Gender column

    gender_map = {
        "F": 0,
        "M": 1
    }

    input_data["Gender"] = gender_map[gender]


    # Match original training columns and order

    input_data = input_data.reindex(
        columns=features,
        fill_value=0
    )


    # --------------------------------------
    # SCALING
    # --------------------------------------

    scaled_input = scaler.transform(input_data)


    # --------------------------------------
    # PREDICTION
    # --------------------------------------

    prediction = model.predict(scaled_input)[0]

    probabilities = model.predict_proba(scaled_input)[0]

    classes = list(model.classes_)

    attendance_probability = probabilities[
        classes.index(0)
    ]

    no_show_probability = probabilities[
        classes.index(1)
    ]


    # ======================================
    # 7. DISPLAY PREDICTION RESULTS
    # ======================================

    st.divider()

    st.markdown(
        '<div class="section-header result-header">'
        '📊 4. Prediction Result</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            f"""
            <div class="result-card yes-card">
                <div class="yes-title">✔ YES</div>
                <p>Predicted to Attend</p>
                <div class="probability">
                    {attendance_probability:.2%}
                </div>
                <p>Attendance Probability</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="result-card no-card">
                <div class="no-title">✖ NO</div>
                <p>Predicted to Miss</p>
                <div class="probability">
                    {no_show_probability:.2%}
                </div>
                <p>No-show Probability</p>
            </div>
            """,
            unsafe_allow_html=True
        )


    # Prediction message

    if prediction == 1:

        st.error(
            "⚠️ The model predicts that the patient may miss the appointment."
        )

    else:

        st.success(
            "✅ The model predicts that the patient may attend the appointment."
        )


    # No-show probability progress

    st.progress(
        float(no_show_probability),
        text=f"Estimated No-show Probability: {no_show_probability:.2%}"
    )


    # --------------------------------------
    # INPUT DETAILS
    # --------------------------------------

    with st.expander("ℹ️ View Patient Input Details"):

        st.dataframe(
            input_data,
            use_container_width=True
        )


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div class="footer">
        🏥 Patient Smart Appointment System
        &nbsp; | &nbsp; Machine Learning Project
        &nbsp; | &nbsp; Educational Use Only
    </div>
    """,
    unsafe_allow_html=True
)
