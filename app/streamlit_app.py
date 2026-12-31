
"""Streamlit app for breast cancer prediction.

Run from the project root:
    python -m streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

import config  # noqa: E402
from src.data_loader import load_wdbc  # noqa: E402
from src.predict import load_metadata, load_model, predict  # noqa: E402


GROUPS = ("Mean values", "Standard errors", "Worst values")

st.set_page_config(
    page_title="Breast Cancer Detection",
    page_icon="🩺",
    layout="wide",
)


# ---------------------------------------------------------
# Interface styling
# ---------------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background: #15191F;
        color: #E6EAF0;
    }

    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    section[data-testid="stSidebar"] {
        background: #1D232B;
        border-right: 1px solid #303943;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 1.6rem;
    }

    .brand-title {
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1.3;
        color: #F1F4F8;
        letter-spacing: -0.5px;
    }

    .brand-subtitle {
        font-size: 0.88rem;
        color: #9BA8B6;
        margin-top: 7px;
        line-height: 1.5;
    }

    .main-title {
        font-size: 2.15rem;
        font-weight: 700;
        color: #F1F4F8;
        letter-spacing: -0.7px;
        margin-bottom: 6px;
    }

    .main-subtitle {
        color: #A7B1BE;
        font-size: 0.98rem;
        line-height: 1.6;
        margin-bottom: 20px;
    }

    h2, h3 {
        color: #E6EAF0 !important;
    }

    div[data-testid="stSidebar"] h2 {
        font-size: 1.05rem !important;
        font-weight: 650 !important;
    }

    div[data-testid="stSidebar"] .stCaption {
        color: #929EAB !important;
        line-height: 1.5;
    }

    /* Input fields */
    div[data-testid="stNumberInput"] label {
        color: #C5CED8 !important;
        font-size: 0.86rem !important;
    }

    div[data-baseweb="input"] {
        background: #252D36 !important;
        border: 1px solid #39434E !important;
        border-radius: 7px !important;
    }

    div[data-baseweb="input"]:focus-within {
        border-color: #55A99D !important;
    }

    div[data-baseweb="input"] input {
        color: #F0F3F7 !important;
        background: transparent !important;
    }

    div[data-testid="stNumberInput"] button {
        color: #D5DDE6 !important;
        background: #252D36 !important;
        border: none !important;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #AEB9C5 !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #65B9AC !important;
    }

    div[data-baseweb="tab-highlight"] {
        background: #65B9AC !important;
    }

    /* Buttons */
    .stButton > button {
        background: #252D36 !important;
        color: #E5EAF0 !important;
        border: 1px solid #3B4652 !important;
        border-radius: 7px !important;
        min-height: 40px;
        font-weight: 550 !important;
        box-shadow: none !important;
    }

    .stButton > button:hover {
        background: #303B46 !important;
        border-color: #65B9AC !important;
        color: white !important;
    }

    .stButton > button[kind="primary"] {
        background: #277E75 !important;
        color: white !important;
        border: 1px solid #277E75 !important;
        border-radius: 7px !important;
        min-height: 42px;
        min-width: 125px;
        padding: 0 25px;
        font-weight: 600 !important;
    }

    .stButton > button[kind="primary"]:hover {
        background: #31958A !important;
        border-color: #31958A !important;
    }

    /* Disclaimer */
    div[data-testid="stAlert"] {
        border-radius: 7px !important;
    }

    /* Result metrics */
    div[data-testid="stMetric"] {
        background: #202832;
        border: 1px solid #35414D;
        border-radius: 8px;
        padding: 13px 16px;
    }

    div[data-testid="stMetricLabel"] {
        color: #AEBAC7 !important;
    }

    div[data-testid="stMetricValue"] {
        color: #F0F3F7 !important;
    }

    div[data-testid="stProgress"] > div > div {
        background: #55A99D !important;
    }

    hr {
        border-color: #343E49 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Model and data
# ---------------------------------------------------------

@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_metadata() -> Dict:
    return load_metadata()


@st.cache_data
def get_sample_cases() -> Dict[str, Dict[str, float]]:
    X, y = load_wdbc()
    return {
        config.LABEL_NAMES[label]: X[y == label].median().to_dict()
        for label in (config.BENIGN, config.MALIGNANT)
    }


def feature_group(name: str) -> str:
    if name.startswith("mean "):
        return GROUPS[0]
    if name.startswith("worst "):
        return GROUPS[2]
    return GROUPS[1]


def input_key(name: str) -> str:
    return f"input_{name}"


def set_values(values: Dict[str, float]) -> None:
    for name, value in values.items():
        st.session_state[input_key(name)] = float(value)


def number_format(max_value: float) -> str:
    if max_value < 1:
        return "%.5f"
    if max_value < 10:
        return "%.3f"
    return "%.2f"


# ---------------------------------------------------------
# Measurement inputs
# ---------------------------------------------------------

def render_inputs(metadata: Dict) -> Dict[str, float]:
    stats = metadata["feature_stats"]
    features = metadata["feature_names"]

    for name in features:
        st.session_state.setdefault(
            input_key(name),
            stats[name]["mean"],
        )

    values = {}
    tabs = st.tabs(list(GROUPS))

    for tab, group in zip(tabs, GROUPS):
        with tab:
            group_features = [
                name for name in features
                if feature_group(name) == group
            ]

            left, right = st.columns(2, gap="large")

            for index, name in enumerate(group_features):
                max_value = stats[name]["max"] * 1.5
                column = left if index % 2 == 0 else right

                with column:
                    values[name] = st.number_input(
                        name.capitalize(),
                        min_value=0.0,
                        max_value=max_value,
                        step=max_value / 200,
                        format=number_format(max_value),
                        key=input_key(name),
                    )

    return values


# ---------------------------------------------------------
# Prediction result
# ---------------------------------------------------------

def render_result(result: Dict) -> None:
    is_malignant = (
        result["label"] == config.LABEL_NAMES[config.MALIGNANT]
    )

    if is_malignant:
        st.error("Prediction: **Malignant**")
    else:
        st.success("Prediction: **Benign**")

    left, right = st.columns(2, gap="medium")

    left.metric("Confidence", f"{result['confidence']:.1%}")
    right.metric(
        "Malignant probability",
        f"{result['malignant_probability']:.1%}",
    )

    st.caption("Confidence level")
    st.progress(result["confidence"])

    if is_malignant and result["malignant_probability"] < 0.5:
        st.info(
            "This case was flagged because the recall-focused decision "
            f"threshold ({result['threshold']:.2f}) is below 50%. "
            "The model is uncertain and uses a more cautious threshold."
        )

    st.caption(
        "This result is for educational purposes only and is not "
        "a medical diagnosis."
    )


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

def render_sidebar(metadata: Dict) -> None:
    st.sidebar.markdown(
        """
        <div class="brand-title">Breast Cancer Detection</div>
        <div class="brand-subtitle">
            Tumour classification research application
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("---")

    samples = get_sample_cases()
    stats = metadata["feature_stats"]

    means = {
        name: values["mean"]
        for name, values in stats.items()
    }

    st.sidebar.header("Example inputs")

    st.sidebar.caption(
        "Load representative measurements into the input fields."
    )

    st.sidebar.button(
        "Typical benign case",
        on_click=set_values,
        args=(samples["Benign"],),
        use_container_width=True,
    )

    st.sidebar.button(
        "Typical malignant case",
        on_click=set_values,
        args=(samples["Malignant"],),
        use_container_width=True,
    )

    st.sidebar.button(
        "Reset to dataset averages",
        on_click=set_values,
        args=(means,),
        use_container_width=True,
    )

    st.sidebar.markdown("---")

    st.sidebar.header("About the model")

    metrics = metadata["test_metrics"]

    st.sidebar.markdown(
        f"**Model:** {metadata['model_name']}  \n"
        f"**Decision threshold:** {metadata['threshold']:.2f}  \n"
        f"**Malignant recall:** {metrics['recall']:.1%}  \n"
        f"**Test ROC-AUC:** {metrics['roc_auc']:.3f}"
    )

    st.sidebar.caption(
        "Trained using the Wisconsin Diagnostic Breast Cancer dataset. "
        "The decision threshold prioritises malignant case detection."
    )


# ---------------------------------------------------------
# Main application
# ---------------------------------------------------------

def main() -> None:
    try:
        model = get_model()
        metadata = get_metadata()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    render_sidebar(metadata)

    st.markdown(
        """
        <div class="main-title">Breast Cancer Detection</div>
        <div class="main-subtitle">
            Machine learning-based classification of breast tumour
            measurements using the Wisconsin Diagnostic Breast Cancer dataset.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "For educational purposes only. "
        "This application is not a medical diagnosis tool."
    )

    st.subheader("Tumour measurements")

    st.write(
        "Enter measurements from a fine needle aspirate (FNA) image, "
        "or select a representative example from the sidebar."
    )

    st.caption(
        "Input fields initially contain dataset-average values."
    )

    values = render_inputs(metadata)

    st.divider()

    # Compact, centred prediction button
    _, button_column, _ = st.columns([1, 1, 1])

    with button_column:
        predict_clicked = st.button(
            "Predict",
            type="primary",
            use_container_width=False,
        )

    if predict_clicked:
        result = predict(
            model,
            values,
            threshold=metadata["threshold"],
        )

        st.divider()
        st.subheader("Prediction result")
        render_result(result)


main()
