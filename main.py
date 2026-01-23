import streamlit as st
import joblib
import pandas as pd

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Khmer Text Classification",
    page_icon="📰",
    layout="wide"
)

# -----------------------------
# Header
# -----------------------------
st.markdown(
    """
    <h1 style="text-align:center;">📰 Khmer News Classification</h1>
    <p style="text-align:center; color:gray;">
    TF-IDF + TruncatedSVD · Probability-based Prediction
    </p>
    """,
    unsafe_allow_html=True
)

BASE_PATH = "models/tfidf_models_with_truncatedSVD"

# -----------------------------
# Load resources
# -----------------------------
@st.cache_resource
def load_vectorizer():
    return joblib.load(f"{BASE_PATH}/tf_idf_vectorizer.joblib")

@st.cache_resource
def load_svd():
    return joblib.load(f"{BASE_PATH}/svd.joblib")

@st.cache_resource
def load_classes():
    df = pd.read_csv(f"{BASE_PATH}/classes.csv")
    return df["label"].tolist()

@st.cache_resource
def load_model(model_name):
    paths = {
        "Logistic Regression": f"{BASE_PATH}/logistic_regression_model.joblib",
        "Random Forest": f"{BASE_PATH}/random_forest_model.joblib",
        "XGBoost": f"{BASE_PATH}/xgboost_model.joblib"
    }
    return joblib.load(paths[model_name])

tfidf = load_vectorizer()
svd = load_svd()
CLASSES = load_classes()

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("⚙️ Model Selection")

    model_choice = st.selectbox(
        "Choose a model",
        ["Logistic Regression", "Random Forest", "XGBoost"]
    )

    st.info({
        "Logistic Regression": "Stable probability estimates, fast inference.",
        "Random Forest": "Ensemble model, handles complex patterns.",
        "XGBoost": "Boosting-based model with strong performance."
    }[model_choice])

# -----------------------------
# Main UI
# -----------------------------
input_text = st.text_area(
    "✍️ Enter Khmer news text",
    height=220,
    placeholder="បញ្ចូលអត្ថបទព័ត៌មានជាភាសាខ្មែរ..."
)

predict_btn = st.button("🚀 Predict", use_container_width=True)

# -----------------------------
# Prediction
# -----------------------------
if predict_btn:
    if input_text.strip() == "":
        st.warning("⚠️ Please enter text before predicting.")
    else:
        with st.spinner("Computing probabilities..."):
            model = load_model(model_choice)

            # TF-IDF → SVD
            X_tfidf = tfidf.transform([input_text])
            X_svd = svd.transform(X_tfidf)

            # Probability prediction
            probs = model.predict_proba(X_svd)[0]

        prob_df = pd.DataFrame({
            "Category": CLASSES,
            "Probability": probs
        }).sort_values("Probability", ascending=False)

        top_class = prob_df.iloc[0]["Category"]
        top_prob = prob_df.iloc[0]["Probability"]

        st.markdown("---")

        # Main result
        st.success(
            f"### 🧠 Predicted Category: **{top_class}**\n"
            f"Probability value: **{top_prob}**"
        )

        # Probability visualization
        st.markdown("### 📊 Probability Distribution")
        st.bar_chart(prob_df.set_index("Category"))

        # Detailed table
        with st.expander("🔍 Show probability values"):
            st.dataframe(prob_df, use_container_width=True)

# -----------------------------
# Footer
# -----------------------------
st.markdown(
    """
    <hr>
    <p style="text-align:center; color:gray; font-size:13px;">
    Khmer NLP • Probability-based Text Classification • Streamlit
    </p>
    """,
    unsafe_allow_html=True
)
