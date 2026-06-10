"""
app.py — English → Telugu Translator (Streamlit)
════════════════════════════════════════════════
Uses the SAME custom Transformer architecture from your
transformer_Eng_French.ipynb — adapted for Telugu with:
  • 60 training sentence pairs (vs 10)
  • Larger model (embed 256, dense 512, 8 heads)
  • Dropout regularisation
  • 300 training epochs

Workflow:
  1. python train.py       ← trains & saves model (run once)
  2. streamlit run app.py  ← launches this UI
"""

import os, pickle
import numpy as np
import streamlit as st
import tensorflow as tf

# ── page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="English → Telugu Translator",
    page_icon="🔤",
    layout="wide",
)

# ── CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Telugu:wght@400;600&family=Inter:wght@300;400;600&display=swap');

*, body { font-family: 'Inter', sans-serif; }

/* header */
.header {
    background: linear-gradient(120deg, #0D1117 0%, #161B22 70%, #1a0a00 100%);
    border-bottom: 2px solid #F4A261;
    padding: 1.4rem 2rem 1.2rem;
    margin: -1rem -1rem 2rem -1rem;
    border-radius: 0 0 14px 14px;
}
.header h1 { font-size:1.9rem; color:#E6EDF3; margin:0; font-weight:600; }
.header .te { font-family:'Noto Sans Telugu',sans-serif; color:#F4A261;
               font-size:1.1rem; margin-top:.25rem; }
.header .sub { font-size:.82rem; color:#8B949E; margin-top:.15rem; }

/* panels */
.panel-lbl { font-size:.72rem; font-weight:600; letter-spacing:1.4px;
              text-transform:uppercase; color:#8B949E; margin-bottom:.45rem; }

/* output box */
.out-box {
    background:#161B22; border:1.5px solid #30363D;
    border-radius:10px; padding:1.1rem 1.3rem;
    min-height:170px;
    font-family:'Noto Sans Telugu','Inter',sans-serif;
    font-size:1.35rem; line-height:2.1; color:#E6EDF3;
}
.out-box.active { border-color:#F4A26150; }
.placeholder { color:#3D444D; font-style:italic;
               font-family:'Inter',sans-serif; font-size:.95rem; }

/* translate button */
div.stButton > button {
    background:linear-gradient(135deg,#F4A261,#E76F2A);
    color:#0D1117; font-weight:700; font-size:1rem;
    border:none; border-radius:8px;
    padding:.6rem 2rem; width:100%;
    transition:all .2s;
}
div.stButton > button:hover {
    background:linear-gradient(135deg,#FFBA80,#F4A261);
    box-shadow:0 4px 18px rgba(244,162,97,.35);
    transform:translateY(-1px);
}

/* chips */
.chips { display:flex; gap:.6rem; flex-wrap:wrap; margin-top:.5rem; }
.chip  { background:#161B22; border:1px solid #30363D;
          border-radius:20px; padding:.18rem .7rem;
          font-size:.76rem; color:#8B949E; }
.chip b { color:#F4A261; }

/* history cards */
.hcard { background:#161B22; border:1px solid #21262D;
          border-radius:10px; padding:.85rem 1.1rem; margin-bottom:.6rem; }
.hcard .en { font-size:.85rem; color:#8B949E; margin-bottom:.3rem; }
.hcard .te { font-family:'Noto Sans Telugu',sans-serif;
              font-size:1.1rem; color:#E6EDF3; line-height:1.9; }
.hcard .meta { font-size:.7rem; color:#3D444D; margin-top:.35rem; }

/* sidebar */
section[data-testid="stSidebar"] { background:#161B22; border-right:1px solid #21262D; }
hr { border-color:#21262D; }
</style>
""", unsafe_allow_html=True)


# ── session state ────────────────────────────────────────────
for k, v in [("history", []), ("result", ""), ("trained", False)]:
    if k not in st.session_state:
        st.session_state[k] = v


# ── model loading ─────────────────────────────────────────────
MODEL_PATH = "saved_model/transformer_eng_telugu.keras"
VOCAB_PATH  = "saved_model/vocabularies.pkl"

# Custom layers must be registered for Keras to load the saved model
from model import positionalEmbedding, TransformerEncoder, TransformerDecoder

CUSTOM_OBJECTS = {
    "positionalEmbedding": positionalEmbedding,
    "TransformerEncoder" : TransformerEncoder,
    "TransformerDecoder" : TransformerDecoder,
}

@st.cache_resource(show_spinner=False)
def load_everything():
    """
    Load trained model + vocabularies from disk.
    Uses st.cache_resource — loaded once, shared across all sessions.
    Returns (transformer, source_vectorization, target_vectorization)
    or None if model hasn't been trained yet.
    """
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VOCAB_PATH)):
        return None, None, None

    transformer = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects=CUSTOM_OBJECTS,
    )

    with open(VOCAB_PATH, "rb") as f:
        vocabs = pickle.load(f)

    # Rebuild vectorizers from saved vocabularies
    from tensorflow.keras.layers import TextVectorization
    from model import SEQUENCE_LENGTH, VOCAB_SIZE

    def rebuild_vec(vocab):
        vec = TextVectorization(
            max_tokens=VOCAB_SIZE,
            output_mode="int",
            output_sequence_length=SEQUENCE_LENGTH,
        )
        vec.set_vocabulary(vocab)
        return vec

    source_vec = rebuild_vec(vocabs["source_vocab"])
    target_vec = rebuild_vec(vocabs["target_vocab"])
    return transformer, source_vec, target_vec


# ── header ────────────────────────────────────────────────────
st.markdown("""
<div class="header">
  <h1>🔤 English → Telugu Translator</h1>
  <div class="te">ఆంగ్లం నుండి తెలుగు అనువాదం</div>
  <div class="sub">
    Custom Transformer · Architecture from transformer_Eng_French.ipynb ·
    60 sentence pairs · 300 epochs · Native Telugu script
  </div>
</div>
""", unsafe_allow_html=True)


# ── sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📋 Example sentences")
    st.markdown("Click any to pre-fill the input:")
    examples = [
        "good morning",
        "how are you",
        "i am a student",
        "thank you",
        "i like coffee",
        "what is your name",
        "where are you going",
        "i am happy",
        "the sky is blue",
        "telugu is my language",
        "i am from hyderabad",
        "please help me",
        "i am hungry",
        "the weather is good",
        "call me tomorrow",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state["prefill"] = ex

    st.markdown("---")
    st.markdown("### 🧠 Model Architecture")
    st.markdown("""
    Same as `transformer_Eng_French.ipynb`:
    - `positionalEmbedding`
    - `TransformerEncoder`
    - `TransformerDecoder`

    **Improvements for Telugu:**
    | Setting | Notebook | This app |
    |---|---|---|
    | Training pairs | 10 | **60** |
    | embed_dim | 128 | **256** |
    | dense_dim | 256 | **512** |
    | num_heads | 4 | **8** |
    | Epochs | 25 | **300** |
    | Dropout | ✗ | **✓ 0.1** |
    """)

    st.markdown("---")
    st.markdown("### ⚙️ Setup")
    st.code("python train.py\nstreamlit run app.py", language="bash")


# ── load model ────────────────────────────────────────────────
transformer, source_vec, target_vec = load_everything()

if transformer is None:
    st.error("""
    **Model not trained yet.**

    Run the training script first:
    ```
    python train.py
    ```
    This takes a few minutes and saves the model to `saved_model/`.
    Then refresh this page.
    """)
    st.stop()

st.session_state.trained = True

# import translate function from model.py
from model import translate as _translate


# ── main UI ────────────────────────────────────────────────────
col_l, col_gap, col_r = st.columns([10, 1, 10])

with col_l:
    st.markdown('<div class="panel-lbl">English — Source</div>', unsafe_allow_html=True)

    prefill = st.session_state.pop("prefill", "")
    source_text = st.text_area(
        "input",
        value=prefill,
        height=200,
        placeholder="Type English text here…  or click an example in the sidebar",
        label_visibility="collapsed",
    )

    wc = len(source_text.split()) if source_text.strip() else 0
    st.markdown(f'<div class="chips"><div class="chip">Words: <b>{wc}</b></div>'
                f'<div class="chip">Chars: <b>{len(source_text)}</b></div></div>',
                unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    go = st.button("Translate →", use_container_width=True)


with col_gap:
    st.markdown("<br><br><br><br><br><br>⇄", unsafe_allow_html=True)


with col_r:
    st.markdown('<div class="panel-lbl">Telugu — తెలుగు అనువాదం</div>', unsafe_allow_html=True)

    if go:
        if source_text.strip():
            with st.spinner("Translating…"):
                result = _translate(
                    source_text.strip().lower(),
                    transformer, source_vec, target_vec,
                )
            st.session_state.result = result
            st.session_state.history.insert(0, {
                "en": source_text.strip(),
                "te": result,
            })
            st.session_state.history = st.session_state.history[:20]
        else:
            st.warning("Please enter some English text.")

    result = st.session_state.result
    if result:
        st.markdown(f'<div class="out-box active">{result}</div>', unsafe_allow_html=True)

        # Telugu char count
        tel_chars = sum(1 for c in result if 0x0C00 <= ord(c) <= 0x0C7F)
        st.markdown(
            f'<div class="chips">'
            f'<div class="chip">Telugu chars: <b>{tel_chars}</b></div>'
            f'<div class="chip">Tokens: <b>{len(result.split())}</b></div>'
            f'</div>',
            unsafe_allow_html=True
        )
        st.markdown("<br>", unsafe_allow_html=True)
        # Copyable text
        st.code(result, language=None)
        st.caption("☝️ Click the copy icon to copy Telugu text")
    else:
        st.markdown(
            '<div class="out-box"><span class="placeholder">'
            'Telugu translation will appear here…</span></div>',
            unsafe_allow_html=True
        )


# ── history ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🕑 Translation History")

if st.session_state.history:
    col_a, col_b = st.columns([9, 1])
    with col_b:
        if st.button("🗑️ Clear"):
            st.session_state.history = []
            st.rerun()

    for entry in st.session_state.history:
        st.markdown(
            f'<div class="hcard">'
            f'<div class="en">🇬🇧 {entry["en"]}</div>'
            f'<div class="te">🇮🇳 {entry["te"]}</div>'
            f'</div>',
            unsafe_allow_html=True
        )
else:
    st.markdown('<span style="color:#3D444D">No translations yet.</span>',
                unsafe_allow_html=True)


# ── footer ─────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#3D444D;font-size:.78rem;padding:.8rem 0">'
    'English → Telugu · Custom Transformer from transformer_Eng_French.ipynb · Streamlit'
    '</div>',
    unsafe_allow_html=True
)
