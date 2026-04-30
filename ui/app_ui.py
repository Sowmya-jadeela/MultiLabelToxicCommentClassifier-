import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="Toxic Comment Classifier",
    layout="centered"
)

# ── Custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
    .main { padding: 2rem; }

    .title-block {
        text-align: center;
        padding: 2rem 0 1rem 0;
    }
    .title-block h1 {
        font-size: 2.4rem;
        font-weight: 800;
        color: #f0f0f0;
    }
    .title-block p {
        color: #aaa;
        font-size: 1rem;
    }

    .label-card {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 4px;
    }
    .label-toxic     { background: #ff4b4b22; color: #ff4b4b; border: 1px solid #ff4b4b55; }
    .label-clean     { background: #21c55d22; color: #21c55d; border: 1px solid #21c55d55; }

    .section-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #e0e0e0;
        margin: 1.5rem 0 0.5rem 0;
        border-bottom: 1px solid #333;
        padding-bottom: 6px;
    }

    .impact-bar-pos { background: #ff4b4b; height: 12px; border-radius: 6px; }
    .impact-bar-neg { background: #21c55d; height: 12px; border-radius: 6px; }

    .feature-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 6px 0;
    }
    .feature-word {
        width: 100px;
        font-weight: 600;
        color: #ccc;
        font-size: 0.9rem;
    }
    .impact-val {
        font-size: 0.8rem;
        color: #888;
        width: 70px;
        text-align: right;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────
st.markdown("""
<div class="title-block">
    <h1>Toxic Comment Classifier</h1>
    <p>Analyze text for toxic content</p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Input ─────────────────────────────────────────────────
text = st.text_area(
    "Enter a comment to analyze",
    placeholder="Type or paste any comment here...",
    height=130
)

col1, col2, col3 = st.columns([1, 1, 3])
with col1:
    predict_btn = st.button("Predict", use_container_width=True)
with col2:
    explain_btn = st.button("Explain", use_container_width=True)

st.divider()

# ── LABEL DISPLAY HELPER ──────────────────────────────────
def render_predictions(predictions: dict):
    st.markdown('<div class="section-header">Prediction Results</div>', unsafe_allow_html=True)

    detected = [k for k, v in predictions.items() if v == 1]

    if not detected:
        st.success("This comment appears clean.")
    else:
        st.error(f"Detected {len(detected)} toxic categories.")

    cols = st.columns(3)
    for i, (label, val) in enumerate(predictions.items()):
        css_class = "label-toxic" if val == 1 else "label-clean"
        badge = "Yes" if val == 1 else "No"
        with cols[i % 3]:
            st.markdown(
                f'<div class="label-card {css_class}">{label.replace("_", " ").title()}: {badge}</div>',
                unsafe_allow_html=True
            )


def render_explanation(explanation: dict):
    st.markdown('<div class="section-header">LIME Explanation</div>', unsafe_allow_html=True)

    label = explanation.get("label", "unknown")
    features = explanation.get("explanation", [])

    st.caption(f"Explaining prediction for label: {label}")

    if not features:
        st.info("No features to display.")
        return

    max_impact = max(abs(f["impact"]) for f in features) or 1.0

    for f in features:
        word   = f["feature"]
        impact = f["impact"]
        pct    = int(abs(impact) / max_impact * 100)
        color  = "impact-bar-pos" if impact > 0 else "impact-bar-neg"
        sign   = "+" if impact > 0 else ""

        st.markdown(f"""
        <div class="feature-row">
            <span class="feature-word">"{word}"</span>
            <div style="flex:1; background:#222; border-radius:6px;">
                <div class="{color}" style="width:{pct}%;"></div>
            </div>
            <span class="impact-val">{sign}{impact:.4f}</span>
        </div>
        """, unsafe_allow_html=True)

    st.caption("Red = pushes toward toxic | Green = pushes toward clean")


# ── PREDICT ───────────────────────────────────────────────
if predict_btn:
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Running prediction..."):
            try:
                resp = requests.post(f"{API_URL}/predict", json={"text": text, "return_proba": True})
                if resp.status_code == 200:
                    data = resp.json()
                    render_predictions(data["predictions"])

                    if data.get("probabilities"):
                        st.markdown('<div class="section-header">Confidence Scores</div>', unsafe_allow_html=True)
                        for label, prob in data["probabilities"].items():
                            st.progress(
                                float(prob),
                                text=f"{label.replace('_',' ').title()}: {prob:.1%}"
                            )
                else:
                    st.error(f"API Error {resp.status_code}: {resp.text}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API. Make sure backend is running.")


# ── EXPLAIN ───────────────────────────────────────────────
if explain_btn:
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Generating explanation..."):
            try:
                resp = requests.post(f"{API_URL}/explain", json={"text": text})
                if resp.status_code == 200:
                    data = resp.json()
                    render_predictions(data["predictions"])
                    render_explanation(data["explanations"])
                else:
                    st.error(f"API Error {resp.status_code}: {resp.text}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API. Make sure backend is running.")


