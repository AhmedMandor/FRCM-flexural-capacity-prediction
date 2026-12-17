"""
Flexural Capacity Prediction for FRCM-Strengthened Members
Developed by Dr. Ahmed Mandor

The sliders are built automatically from model_meta.json, which is
created by export_for_gui.py (end of the training script). The GUI
therefore always matches the features of the trained model.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# Optional: friendlier slider labels.
# Key = column name in your Excel file, value = label to display.
# Example: {"b": "Member width (b) [mm]"}
# ------------------------------------------------------------
#LABEL_OVERRIDES = {}

LABEL_OVERRIDES = {
    "b (mm)": "Member width (b) [mm]",
    "h (mm)": "Member height (h) [mm]",
    "L (mm)": "Bending length (L) [mm]",
    "MT": "Member type (MT)",
    "MC": "Member configuration (MC)",
    "fc (MPa)": "Concrete compressive strength (fc) [MPa]",
    "ft (MPa)": "Concrete tensile strength (ft) [MPa]",
    "Ast (mm2)": "Steel reinforcement area (Ast) [mm²]",
    "Asc  (mm2)": "Compressive steel reinforcement area (Asc) [mm²]",
    "d (mm)": "Effective depth (d) [mm]",
    "fs (Mpa)": "Steel yield strength (fs) [MPa]",
    "FT": "Fiber type (FT)",
    "SC": "Strengthening configuration (SC)",
    "Anch": "Anchorage (Anch)",
    "nf": "Number of FRCM layers (nf)",
    "bf (mm)": "FRCM width (bf) [mm]",
    "tf (mm)": "FRCM thickness per layer (tf) [mm]",
    "Lb (mm)": "FRCM bonded length (Lb) [mm]",
    "Ef (GPa)": "Elastic modulus of fibers (Ef) [GPa]",
    "fft (MPa)": "Tensile strength of fibers (fft) [MPa]",
    "fmc (Mpa)": "Compressive strength of mortar (fmc) [MPa]",
    "fmt (Mpa)": "Tensile strength of mortar (fmt) [MPa]",
}

# ------------------------------------------------------------
# Coded (categorical) inputs: show a drop-down with names instead
# of a slider. Key = column name in your Excel file,
# value = {code: "text shown to the user"}.
# Fill in the meaning of YOUR codes, for example:
#   "Anch": {1: "No anchorage", 2: "With anchorage"},
#   "FT":   {1: "Carbon", 2: "Glass", 3: "PBO"},
# Columns not listed here stay as sliders.
# ------------------------------------------------------------
CATEGORY_LABELS = {}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "frcm_model.pkl")
META_FILE = os.path.join(BASE_DIR, "model_meta.json")
IMAGE_FILE = next(
    (os.path.join(BASE_DIR, name)
     for name in ("Image1.webp", "Image1.png", "Image1.jpg")
     if os.path.exists(os.path.join(BASE_DIR, name))),
    os.path.join(BASE_DIR, "Image1.png"),
)

st.set_page_config(
    page_title="FRCM Flexural Capacity Prediction",
    page_icon="🏗️",
    layout="wide"
)

# ------------------------------------------------------------
# Style
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 4.5rem; max-width: 1700px;}
    .app-title {
        text-align: center; color: #7a1010; font-weight: 800;
        font-size: 1.9rem; margin-bottom: 0.2rem;
    }
    .app-sub {color: #444; font-size: 0.95rem; margin-bottom: 0.6rem;}
    .dev {text-align: right; color: #1b6e3a; font-weight: 600;}
    div.stButton > button {
        background-color: #1e6b44; color: white; font-weight: 600;
        border-radius: 8px; height: 3.2rem; width: 100%; border: none;
    }
    div.stButton > button:hover {background-color: #17553a; color: white;}
    .result-box {
        background-color: #e9f5ee; border: 1.5px solid #1e6b44;
        border-radius: 8px; padding: 0.9rem 1.2rem;
        font-size: 1.35rem; font-weight: 700; color: #14502f;
    }
        /* Section headings */
    h5 {font-size: 1.5rem !important; font-weight: 700 !important;}

    /* Input labels (sliders and drop-downs) */
    div[data-testid="stSlider"] label p,
    div[data-testid="stSelectbox"] label p {
        font-size: 1.15rem !important;
        font-weight: 600 !important;
    }

    /* Slider value above the handle and the min/max numbers */
    div[data-testid="stSliderThumbValue"],
    div[data-testid="stSliderThumbValue"] p,
    div[data-testid="stTickBarMin"],
    div[data-testid="stTickBarMax"] {
        font-size: 1.05rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ------------------------------------------------------------
# Load model and metadata
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_meta():
    with open(META_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


if not (os.path.exists(MODEL_FILE) and os.path.exists(META_FILE)):
    st.error(
        "frcm_model.pkl and model_meta.json were not found. "
        "Run export_for_gui.py at the end of the training script and "
        "upload both files to the repository."
    )
    st.stop()

model = load_model()
meta = load_meta()

features = meta["features"]
ranges = meta["ranges"]
target_name = meta.get("target", "Capacity")
model_name = meta.get("model_name", "ML")
metrics = meta.get("metrics", {})


# ------------------------------------------------------------
# Slider helpers
# ------------------------------------------------------------
def nice_step(low, high, is_int):
    span = max(high - low, 1e-9)
    raw = span / 200.0
    magnitude = 10 ** np.floor(np.log10(raw))
    step = 10 * magnitude
    for factor in (1, 2, 5, 10):
        if raw <= factor * magnitude:
            step = factor * magnitude
            break
    if is_int:
        step = max(1.0, round(step))
    return float(step)


def slider_settings(info):
    low, high = info["min"], info["max"]
    is_int = info["is_int"]

    if high <= low:
        high = low + max(abs(low) * 0.1, 1.0)

    step = nice_step(low, high, is_int)
    low = np.floor(low / step) * step
    high = np.ceil(high / step) * step
    default = float(np.clip(info["median"], low, high))
    default = round(default / step) * step

    if is_int:
        return int(low), int(high), int(default), int(step)
    return float(low), float(high), float(default), float(step)


def stretch(func, *args, **kwargs):
    """Full-width widgets that work on old and new Streamlit versions."""
    try:
        return func(*args, width="stretch", **kwargs)
    except TypeError:
        return func(*args, use_container_width=True, **kwargs)


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.markdown(
    '<div class="app-title">Flexural Capacity Prediction for '
    'FRCM-Strengthened Members »</div>',
    unsafe_allow_html=True
)

head_left, head_right = st.columns([3, 1.4])
with head_left:
    st.markdown(
        f'<div class="app-sub">This application predicts the '
        f'<b>flexural capacity</b> of reinforced concrete members '
        f'strengthened with FRCM composites using a trained '
        f'<b>{model_name}</b> machine-learning model.</div>',
        unsafe_allow_html=True
    )
with head_right:
    st.markdown(
        '<div class="dev">👤 Developed by Dr. Ahmed Mandor</div>',
        unsafe_allow_html=True
    )

# ------------------------------------------------------------
# Sliders (left) and workflow image (right)
# ------------------------------------------------------------
left, right = st.columns([1, 1], gap="large")

values = {}
outside = []

with left:
    st.markdown("##### 🔧 Input Beam/Material Properties")

    # Two input columns when there are many inputs
    # n_cols = 2 if len(features) > 12 else 1
    n_cols = 1
    input_cols = st.columns(n_cols)

    for i, col in enumerate(features):
        label = LABEL_OVERRIDES.get(col, col)

        with input_cols[i % n_cols]:

            if col in CATEGORY_LABELS:
                options = list(CATEGORY_LABELS[col].keys())
                default_code = int(round(ranges[col]["median"]))
                index = options.index(default_code) if default_code in options else 0

                values[col] = st.selectbox(
                    label,
                    options=options,
                    index=index,
                    format_func=lambda code, c=col: f"{code} - {CATEGORY_LABELS[c][code]}",
                    key=f"input_{col}"
                )

            else:
                low, high, default, step = slider_settings(ranges[col])

                values[col] = st.slider(
                    label,
                    min_value=low,
                    max_value=high,
                    value=default,
                    step=step,
                    key=f"input_{col}"
                )

                if (values[col] < ranges[col]["min"]
                        or values[col] > ranges[col]["max"]):
                    outside.append(col)

with right:
    if os.path.exists(IMAGE_FILE):
        stretch(st.image, IMAGE_FILE)
    else:
        st.info("Add Image1.png to the repository to show the workflow image here.")

# ------------------------------------------------------------
# Input summary
# ------------------------------------------------------------
st.markdown("### 📋 Input Summary")

input_df = pd.DataFrame(
    [[values[c] for c in features]],
    columns=[LABEL_OVERRIDES.get(c, c) for c in features]
)

stretch(st.dataframe, input_df, hide_index=True)

if outside:
    st.warning(
        "Some inputs are outside the range of the training database "
        "(" + ", ".join(outside) + "). Predictions may be unreliable."
    )

# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------
btn_col, res_col = st.columns([1, 2.2])

with btn_col:
    predict_clicked = st.button("Predict Flexural Capacity")

if predict_clicked:
    model_input = pd.DataFrame(
        [[values[c] for c in features]],
        columns=features
    )
    prediction = float(np.ravel(model.predict(model_input))[0])
    st.session_state["prediction"] = prediction

with res_col:
    if "prediction" in st.session_state:
        st.markdown(
            f'<div class="result-box">📊 Predicted Flexural Capacity = '
            f'{st.session_state["prediction"]:.2f} kNm</div>',
            unsafe_allow_html=True
        )

# ------------------------------------------------------------
# Model performance
# ------------------------------------------------------------
with st.expander("Model performance and validation"):

    def show(label, key, digits=3):
        if metrics.get(key) is not None:
            st.write(f"**{label}:** {metrics[key]:.{digits}f}")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Repeated 5-fold CV (×10)**")
        show("Mean R²", "Repeated_CV_R2")
        show("SD of R²", "Repeated_CV_SD")

    with c2:
        st.markdown("**Independent 20 % test set**")
        show("R²", "Test_R2")
        show("RMSE (kN.m)", "Test_RMSE")
        show("MAE (kN.m)", "Test_MAE")
        show("A20 index", "Test_A20")

    with c3:
        st.markdown("**Leave-one-study-out (LOSO)**")
        show("R²", "Overall_LOSO_R2")
        show("RMSE (kN.m)", "Overall_LOSO_RMSE")
        show("MAE (kN.m)", "Overall_LOSO_MAE")
        show("A20 index", "Overall_LOSO_A20")

    st.caption(
        f"Model: {model_name} | Database: {meta.get('n_samples', '?')} "
        f"specimens | Target: {target_name}"
    )
