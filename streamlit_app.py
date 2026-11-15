"""Streamlit app for breast cancer prediction.

Run from the project root:

    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path
from typing import Dict

# Streamlit puts this folder on the path, not the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

import config  # noqa: E402
from src.data_loader import load_wdbc  # noqa: E402
from src.predict import load_metadata, load_model, predict  # noqa: E402

DISCLAIMER = (
    "This system is for educational purposes and not a medical "
    "diagnosis tool."
)
GROUPS = ("Mean values", "Standard errors", "Worst values")

st.set_page_config(page_title="Breast Cancer Detection", page_icon="🩺")


@st.cache_resource
def get_model():
    """Load the trained pipeline once per session."""
    return load_model()


@st.cache_data
def get_metadata() -> Dict:
    """Load the saved threshold, feature list and test metrics."""
    return load_metadata()


@st.cache_data
def get_sample_cases() -> Dict[str, Dict[str, float]]:
    """Return the median feature values of each class as example inputs."""
    X, y = load_wdbc()
    return {
        config.LABEL_NAMES[label]: X[y == label].median().to_dict()
        for label in (config.BENIGN, config.MALIGNANT)
    }


def feature_group(name: str) -> str:
    """Assign a feature to one of the three WDBC feature groups."""
    if name.startswith("mean "):
        return GROUPS[0]
    if name.startswith("worst "):
        return GROUPS[2]
    return GROUPS[1]


def input_key(name: str) -> str:
    """Return the session-state key of a feature's input widget."""
    return f"input_{name}"


def set_values(values: Dict[str, float]) -> None:
    """Write feature values into the input widgets."""
    for name, value in values.items():
        st.session_state[input_key(name)] = float(value)


def number_format(max_value: float) -> str:
    """Choose a display format suited to the scale of a feature."""
    if max_value < 1:
        return "%.5f"
    if max_value < 10:
        return "%.3f"
    return "%.2f"


def render_inputs(metadata: Dict) -> Dict[str, float]:
    """Draw one number input per feature and return the current values."""
    stats = metadata["feature_stats"]
    features = metadata["feature_names"]
    for name in features:
        st.session_state.setdefault(input_key(name), stats[name]["mean"])

    values = {}
    tabs = st.tabs(list(GROUPS))
    for tab, group in zip(tabs, GROUPS):
        with tab:
            for name in (f for f in features if feature_group(f) == group):
                max_value = stats[name]["max"] * 1.5
                values[name] = st.number_input(
                    name.capitalize(),
                    min_value=0.0,
                    max_value=max_value,
                    step=max_value / 200,
                    format=number_format(max_value),
                    key=input_key(name),
                )
    return values


def render_result(result: Dict) -> None:
    """Show the prediction, confidence score and a short explanation."""
    is_malignant = result["label"] == config.LABEL_NAMES[config.MALIGNANT]
    if is_malignant:
        st.error("Prediction: **Malignant**")
    else:
        st.success("Prediction: **Benign**")

    left, right = st.columns(2)
    left.metric("Confidence", f"{result['confidence']:.1%}")
    right.metric(
        "Malignant probability", f"{result['malignant_probability']:.1%}"
    )
    st.progress(result["confidence"])

    if is_malignant and result["malignant_probability"] < 0.5:
        st.info(
            "This case was flagged because the recall-focused decision "
            f"threshold ({result['threshold']:.2f}) is below 50%. "
            "The model is uncertain, so it errs on the side of caution."
        )


def render_sidebar(metadata: Dict) -> None:
    """Show example-input buttons and information about the model."""
    samples = get_sample_cases()
    stats = metadata["feature_stats"]
    means = {name: values["mean"] for name, values in stats.items()}

    st.sidebar.header("Example inputs")
    st.sidebar.button(
        "Typical benign case", on_click=set_values,
        args=(samples["Benign"],),
    )
    st.sidebar.button(
        "Typical malignant case", on_click=set_values,
        args=(samples["Malignant"],),
    )
    st.sidebar.button(
        "Reset to dataset averages", on_click=set_values, args=(means,),
    )

    metrics = metadata["test_metrics"]
    st.sidebar.header("About the model")
    st.sidebar.markdown(
        f"**Model:** {metadata['model_name']}  \n"
        f"**Decision threshold:** {metadata['threshold']:.2f}  \n"
        f"**Test recall (malignant):** {metrics['recall']:.1%}  \n"
        f"**Test ROC-AUC:** {metrics['roc_auc']:.3f}"
    )
    st.sidebar.caption(
        "Trained on the Wisconsin Diagnostic Breast Cancer dataset. "
        "The threshold is set to catch as many malignant cases as "
        "possible."
    )


def main() -> None:
    """Build the page."""
    st.title("Breast Cancer Detection")
    st.warning(DISCLAIMER)

    try:
        model = get_model()
        metadata = get_metadata()
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    render_sidebar(metadata)
    st.write(
        "Enter the tumour measurements from a fine needle aspirate (FNA) "
        "image, or load an example from the sidebar, then press **Predict**."
    )
    values = render_inputs(metadata)

    if st.button("Predict", type="primary"):
        result = predict(model, values, threshold=metadata["threshold"])
        render_result(result)

    st.caption(DISCLAIMER)


main()
