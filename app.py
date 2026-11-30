
import streamlit as st
import pandas as pd
import joblib
import re
import html
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_model.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "SMSSpamCollection"

st.set_page_config(
    page_title="ScamShield AI | Cyber Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CYBER UI DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 80% 0%, #102b43, transparent 40%),
        #07111f;
    color: #f2f7ff;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c192a, #091321);
    border-right: 1px solid #233b55;
}

[data-testid="stSidebar"] * {
    color: #f2f7ff;
}

.hero {
    padding: 38px;
    border-radius: 20px;
    background: linear-gradient(120deg, #102b49, #104b65, #087c88);
    border: 1px solid #286b83;
    margin-bottom: 28px;
    box-shadow: 0 12px 40px rgba(0,0,0,.25);
}

.hero h1 {
    color: white;
    font-size: 40px;
    font-weight: 800;
}

.hero p {
    color: #d0edf6;
    font-size: 15px;
}

.eyebrow {
    color: #6de9f5;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 800;
}

.metric-card {
    background: linear-gradient(145deg, #142a40, #0e1d30);
    border: 1px solid #29435c;
    border-radius: 16px;
    padding: 20px;
    min-height: 135px;
    margin-bottom: 12px;
    transition: .25s;
}

.metric-card:hover {
    transform: translateY(-4px);
    border-color: #23d5e8;
}

.metric-label {
    color: #9cb3c9;
    font-size: 12px;
    font-weight: 600;
}

.metric-value {
    color: white;
    font-size: 29px;
    font-weight: 800;
    margin: 10px 0;
}

.metric-caption {
    color: #23d5e8;
    font-size: 11px;
}

.panel {
    background: linear-gradient(145deg, #132940, #0d1c2e);
    border: 1px solid #233b55;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 16px;
}

.section-heading {
    font-size: 24px;
    font-weight: 750;
    color: white;
    margin: 20px 0 10px;
}

.status-pill {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 30px;
    background: rgba(28,205,145,.12);
    border: 1px solid rgba(28,205,145,.35);
    color: #5df0bb;
    font-size: 11px;
    font-weight: 700;
}

.stTextArea textarea {
    background: #0c1c2e !important;
    color: white !important;
    border: 1px solid #31516d !important;
    border-radius: 12px !important;
}

.stButton > button {
    background: linear-gradient(100deg, #087eae, #13b5c4);
    color: white;
    border: 1px solid #2bd4e4;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
    transition: .2s;
}

.stButton > button:hover {
    background: linear-gradient(100deg, #13b5c4, #087eae);
    color: white;
    border-color: white;
}

div[data-testid="stMetric"] {
    background: #11243a;
    border: 1px solid #29435c;
    border-radius: 12px;
    padding: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #9cb3c9;
}

div[data-testid="stMetricValue"] {
    color: white;
}

hr {
    border-color: #263e58;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. SESSION STATE
# ==========================================

if "page_navigation" not in st.session_state:
    st.session_state.page_navigation = "Overview"

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# IMPORTANT: OVERVIEW BUTTON NAVIGATION FIX

def open_scanner():
    st.session_state.page_navigation = "Threat Scanner"


# ==========================================
# 4. LOAD MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


model = load_model()

if model is None:
    st.error("Trained model not found!")
    st.write("Expected location: models/spam_model.pkl")
    st.write("Please run train_model.py first.")
    st.stop()


# ==========================================
# 5. SUSPICIOUS PHRASE DETECTION
# ==========================================

SUSPICIOUS_TERMS = [
    "click here",
    "claim your prize",
    "won a prize",
    "free prize",
    "urgent",
    "verify your account",
    "account suspended",
    "send otp",
    "share otp",
    "bank details",
    "password",
    "lottery",
    "cash prize",
    "limited time",
    "winner",
    "congratulations"
]


def find_suspicious_terms(message):
    return [
        term for term in SUSPICIOUS_TERMS
        if re.search(re.escape(term), message, re.IGNORECASE)
    ]


def highlight_message(message, terms):
    safe = html.escape(message)

    for term in sorted(terms, key=len, reverse=True):
        safe = re.sub(
            re.escape(term),
            lambda m:
                '<mark style="background:#743a45;color:white;'
                'padding:3px;border-radius:4px;">'
                + m.group(0) + '</mark>',
            safe,
            flags=re.IGNORECASE
        )

    return safe.replace("\n", "<br>")


# ==========================================
# 6. MODEL PERFORMANCE
# ==========================================

@st.cache_data
def calculate_metrics():

    if not DATASET_PATH.exists():
        return None

    data = pd.read_csv(
        DATASET_PATH,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8"
    )

    data = data.dropna().drop_duplicates()

    X = data["message"].astype(str)
    y = data["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    predictions = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions,
            pos_label="spam", zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions,
            pos_label="spam", zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions,
            pos_label="spam", zero_division=0
        ),
        "confusion": confusion_matrix(
            y_test, predictions,
            labels=["ham", "spam"]
        )
    }


# ==========================================
# 7. REUSABLE COMPONENTS
# ==========================================

def metric_card(label, value, caption):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


def page_header(title, subtitle):
    st.markdown(f"""
    <div class="eyebrow">SCAMSHIELD AI / SECURITY INTELLIGENCE</div>
    <div class="section-heading">{title}</div>
    <p style="color:#91a8c0;">{subtitle}</p>
    """, unsafe_allow_html=True)


# ==========================================
# 8. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="padding:12px 0 20px;">
        <div style="font-size:27px;font-weight:800;">
            🛡️ ScamShield
        </div>
        <div style="font-size:10px;color:#23d5e8;
        letter-spacing:2px;font-weight:700;">
            CYBER INTELLIGENCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Threat Scanner",
            "Analytics",
            "Detection History",
            "Security Centre"
        ],
        key="page_navigation"
    )

    st.markdown("---")
    st.markdown("### SYSTEM STATUS")

    st.markdown(
        '<span class="status-pill">● MODEL ONLINE</span>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Algorithm: Multinomial Naive Bayes")
    st.caption("Feature extraction: TF-IDF")
    st.caption("Interface: Streamlit")

    st.markdown("---")
    st.caption("SCAMSHIELD AI © 2026")


# ==========================================
# 9. MAIN HERO
# ==========================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">
        NEXT-GENERATION MESSAGE SECURITY
    </div>
    <h1>🛡️ ScamShield AI</h1>
    <p>Intelligent SMS Threat Detection & Security Intelligence</p>
    <p>Advanced machine learning for safer digital communication.</p>
    <br>
    <span class="status-pill">● AI ENGINE ACTIVE</span>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 10. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    page_header(
        "Security Command Centre",
        "Your central dashboard for SMS threat intelligence."
    )

    history = st.session_state.history

    total = len(history)
    spam = sum(
        x["Prediction"] == "SPAM" for x in history
    )
    ham = total - spam

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL SCANS", total, "Current session")

    with c2:
        metric_card("SPAM DETECTED", spam, "Spam-like messages")

    with c3:
        metric_card("HAM DETECTED", ham, "Legitimate-like messages")

    with c4:
        metric_card("MODEL STATUS", "ONLINE", "Classifier loaded")

    st.markdown("---")

    left, right = st.columns([1.35, 1])

    with left:

        st.markdown("""
        <div class="panel">
            <h3>🚀 Intelligent Threat Detection</h3>
            <p>Analyse SMS messages using a trained machine
            learning model and review classification scores.</p>
            <ul>
                <li>Advanced text feature extraction</li>
                <li>Spam and ham classification</li>
                <li>Suspicious phrase highlighting</li>
                <li>Visual risk-score presentation</li>
                <li>Downloadable scan reports</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        # FIXED NAVIGATION BUTTON
        st.button(
            "OPEN THREAT SCANNER →",
            use_container_width=True,
            on_click=open_scanner
        )

    with right:

        st.markdown("""
        <div class="panel">
            <h3>🧠 AI Engine</h3>
            <b>Text Processing</b>
        </div>
        """, unsafe_allow_html=True)

        st.progress(100)
        st.caption("TF-IDF Vectorization")

        st.markdown("""
        <div class="panel">
            <b>Classification Engine</b>
        </div>
        """, unsafe_allow_html=True)

        st.progress(100)
        st.caption("Multinomial Naive Bayes")

    if history:
        st.markdown("---")
        st.subheader("Recent Security Activity")

        st.dataframe(
            pd.DataFrame(history).tail(5),
            use_container_width=True,
            hide_index=True
        )

    st.info(
        "Educational note: A HAM result does not guarantee "
        "that a message is safe."
    )


# ==========================================
# 11. THREAT SCANNER
# ==========================================

elif page == "Threat Scanner":

    page_header(
        "Advanced Threat Scanner",
        "Submit an SMS message for machine learning classification."
    )

    st.markdown("""
    <div class="panel">
        <h3>📡 MESSAGE INTELLIGENCE SCANNER</h3>
        <p style="color:#91a8c0;">
        Paste a message below to inspect its classification.
        </p>
    </div>
    """, unsafe_allow_html=True)

    message = st.text_area(
        "MESSAGE CONTENT",
        placeholder="Paste your suspicious SMS message here...",
        height=160,
        key="scanner_message"
    )

    if st.button(
        "⚡ INITIATE THREAT SCAN",
        use_container_width=True
    ):

        if not message.strip():
            st.warning("Please enter a message first.")

        else:

            prediction = model.predict([message])[0]

            probabilities = model.predict_proba([message])[0]

            scores = dict(zip(model.classes_, probabilities))

            spam_score = float(scores.get("spam", 0))
            ham_score = float(scores.get("ham", 0))

            terms = find_suspicious_terms(message)

            result = {
                "message": message,
                "prediction": prediction,
                "spam": spam_score,
                "ham": ham_score,
                "terms": terms,
                "time": datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                )
            }

            st.session_state.last_result = result

            st.session_state.history.append({
                "Time": result["time"],
                "Message": message,
                "Prediction": prediction.upper(),
                "Spam Score": round(spam_score * 100, 2),
                "Flagged Phrases": ", ".join(terms)
            })

    result = st.session_state.last_result

    if result:

        st.markdown("---")
        st.subheader("🔍 SCAN RESULTS")

        if result["prediction"] == "spam":
            st.error("🚨 SPAM-LIKE MESSAGE DETECTED")
        else:
            st.success("✅ MESSAGE CLASSIFIED AS HAM")

        col1, col2 = st.columns(2)

        col1.metric(
            "SPAM MODEL SCORE",
            f'{result["spam"] * 100:.2f}%'
        )

        col2.metric(
            "HAM MODEL SCORE",
            f'{result["ham"] * 100:.2f}%'
        )

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["spam"] * 100,
                title={"text": "Spam model score"},
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#23d5e8"},
                    "bgcolor": "#132940",
                    "bordercolor": "#31516d",
                    "steps": [
                        {"range": [0, 50], "color": "#173a40"},
                        {"range": [50, 100], "color": "#512d3d"}
                    ]
                }
            )
        )

        gauge.update_layout(
            height=300,
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white"
        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

        st.subheader("🔎 TEXT INTELLIGENCE")

        if result["terms"]:

            st.warning("Suspicious phrases detected:")

            highlighted = highlight_message(
                result["message"],
                result["terms"]
            )

            st.markdown(
                f'<div class="panel" style="line-height:2;">'
                f'{highlighted}</div>',
                unsafe_allow_html=True
            )

            st.write(
                "**Flagged phrases:** "
                + ", ".join(result["terms"])
            )

        else:

            st.info(
                "No phrases from the additional keyword list matched."
            )

        st.subheader("🛡️ SECURITY RECOMMENDATION")

        if result["prediction"] == "spam":

            st.warning(
                "Be cautious. Avoid unexpected links and never "
                "share OTPs, passwords or banking information."
            )

        else:

            st.info(
                "The model did not classify this message as spam. "
                "Verify the sender before taking action."
            )

        st.caption(
            "The spam score is the model's classification score, "
            "not a verified probability of fraud."
        )


# ==========================================
# 12. ANALYTICS PAGE
# ==========================================

elif page == "Analytics":

    page_header(
        "Security Analytics",
        "Dataset distribution and machine learning performance."
    )

    if not DATASET_PATH.exists():

        st.warning("Dataset file not found.")

    else:

        data = pd.read_csv(
            DATASET_PATH,
            sep="\t",
            header=None,
            names=["label", "message"],
            encoding="utf-8"
        )

        data = data.dropna().drop_duplicates()

        counts = data["label"].value_counts()

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "TOTAL SMS RECORDS",
                f"{len(data):,}",
                "Dataset size"
            )

        with c2:
            metric_card(
                "SPAM SAMPLES",
                f'{counts.get("spam", 0):,}',
                "Spam-labelled messages"
            )

        with c3:
            metric_card(
                "HAM SAMPLES",
                f'{counts.get("ham", 0):,}',
                "Ham-labelled messages"
            )

        st.markdown("---")

        left, right = st.columns(2)

        with left:

            pie = px.pie(
                names=["Spam", "Ham"],
                values=[
                    counts.get("spam", 0),
                    counts.get("ham", 0)
                ],
                hole=0.6,
                title="SMS Dataset Distribution",
                color_discrete_sequence=[
                    "#ef5574", "#23d5e8"
                ]
            )

            pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="white"
            )

            st.plotly_chart(pie, use_container_width=True)

        with right:

            bar = px.bar(
                x=["Spam", "Ham"],
                y=[
                    counts.get("spam", 0),
                    counts.get("ham", 0)
                ],
                color=["Spam", "Ham"],
                title="Category Comparison",
                color_discrete_map={
                    "Spam": "#ef5574",
                    "Ham": "#23d5e8"
                }
            )

            bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="white",
                showlegend=False
            )

            st.plotly_chart(bar, use_container_width=True)

        st.markdown("---")
        st.subheader("🧠 Model Performance")

        with st.spinner("Evaluating model..."):
            metrics = calculate_metrics()

        if metrics:

            m1, m2, m3, m4 = st.columns(4)

            m1.metric(
                "Accuracy",
                f'{metrics["accuracy"] * 100:.2f}%'
            )

            m2.metric(
                "Precision",
                f'{metrics["precision"] * 100:.2f}%'
            )

            m3.metric(
                "Recall",
                f'{metrics["recall"] * 100:.2f}%'
            )

            m4.metric(
                "F1 Score",
                f'{metrics["f1"] * 100:.2f}%'
            )

            fig = px.imshow(
                metrics["confusion"],
                text_auto=True,
                x=["Predicted HAM", "Predicted SPAM"],
                y=["Actual HAM", "Actual SPAM"],
                color_continuous_scale="Teal",
                title="Confusion Matrix"
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Evaluation uses a 20% held-out split. "
                "For valid results, this split and preprocessing "
                "must match the model's training setup."
            )

        else:
            st.warning("Unable to calculate model metrics.")

        st.subheader("Dataset Preview")

        st.dataframe(
            data.head(10),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# 13. DETECTION HISTORY
# ==========================================

elif page == "Detection History":

    page_header(
        "Detection Activity",
        "Review and export your scanned messages."
    )

    history = st.session_state.history

    if history:

        df = pd.DataFrame(history)

        c1, c2 = st.columns(2)

        c1.metric("TOTAL SCANS", len(df))

        c2.metric(
            "SPAM DETECTED",
            int((df["Prediction"] == "SPAM").sum())
        )

        st.markdown("---")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ DOWNLOAD SECURITY REPORT",
            data=csv,
            file_name="scamshield_report.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.button("CLEAR SESSION HISTORY"):

            st.session_state.history = []
            st.session_state.last_result = None

            st.rerun()

    else:

        st.info(
            "No scans recorded yet. Visit Threat Scanner to begin."
        )


# ==========================================
# 14. SECURITY CENTRE
# ==========================================

elif page == "Security Centre":

    page_header(
        "Digital Security Centre",
        "Learn how to protect yourself from digital scams."
    )

    tips = [
        (
            "🔐 OTP Protection",
            "Never share OTPs with unknown callers or senders."
        ),
        (
            "🔗 Suspicious Links",
            "Avoid opening unexpected links."
        ),
        (
            "🏦 Banking Security",
            "Verify bank alerts through official banking channels."
        ),
        (
            "🎁 Fake Rewards",
            "Be cautious of unexpected prize and lottery claims."
        ),
        (
            "👤 Personal Information",
            "Never share passwords or financial details with unknown people."
        ),
        (
            "🚨 Fraud Reporting",
            "Preserve suspicious messages and report suspected fraud."
        )
    ]

    for title, description in tips:

        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size:18px;font-weight:750;color:white;">
                {title}
            </div>
            <p style="color:#a9bfd2;margin-top:12px;">
                {description}
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.warning(
        "ScamShield AI is an educational prototype, "
        "not a certified fraud detection service."
    )


# ==========================================
# 15. FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:20px;">
    <div style="font-size:18px;font-weight:800;color:#23d5e8;">
        🛡️ SCAMSHIELD AI
    </div>
    <div style="color:#8198ae;font-size:11px;margin-top:8px;">
        INTELLIGENT SMS SECURITY • MACHINE LEARNING • 2026
    </div>
</div>
""", unsafe_allow_html=True)
