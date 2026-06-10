# English → Telugu Translator — Streamlit App

Built using the **same custom Transformer architecture** from `transformer_Eng_French.ipynb`.

## How It Connects to the Notebook

```
transformer_Eng_French.ipynb
         │
         │  Same classes, same training flow
         ▼
     model.py
   ┌──────────────────────────────────────┐
   │  positionalEmbedding  (unchanged)   │
   │  TransformerEncoder   (+ Dropout)   │
   │  TransformerDecoder   (+ Dropout)   │
   │  same compile / fit / predict loop  │
   └──────────────────────────────────────┘
         │ train_and_save()
         ▼
   saved_model/
     transformer_eng_telugu.keras
     vocabularies.pkl
         │
         ▼
      app.py  (Streamlit frontend)
```

## Accuracy Improvements Over the Notebook

| Setting | Notebook | This App |
|---|---|---|
| Training sentence pairs | 10 | **60** |
| embed_dim | 128 | **256** |
| dense_dim | 256 | **512** |
| num_heads | 4 | **8** |
| Epochs | 25 | **300** |
| Dropout regularisation | ✗ | **✓ 0.1** |
| sequence_length | 20 | **30** |
| LR scheduling | ✗ | **✓ ReduceLROnPlateau** |

## Folder Structure

```
eng_telugu_app/
│
├── app.py            ← Streamlit frontend
├── model.py          ← Transformer architecture + train_and_save()
├── train.py          ← Run once to train and save the model
├── requirements.txt  ← Python dependencies
├── README.md         ← This file
│
├── .streamlit/
│   └── config.toml   ← Dark theme
│
└── saved_model/      ← Created after running train.py
    ├── transformer_eng_telugu.keras
    └── vocabularies.pkl
```

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (run ONCE — takes a few minutes)
python train.py

# 3. Launch the app
streamlit run app.py
```

## Deploy on Streamlit Cloud

**Option A — Pre-train and commit model weights (recommended for small model):**
1. Run `python train.py` locally
2. Commit the `saved_model/` folder to your GitHub repo
3. Connect repo on share.streamlit.io → Deploy

**Option B — Train on startup:**
Add this to `app.py` before `load_everything()`:
```python
if not os.path.exists("saved_model/transformer_eng_telugu.keras"):
    from model import train_and_save
    with st.spinner("Training model on first launch (takes ~3 min)…"):
        train_and_save()
```
This trains the model live on Streamlit Cloud's first cold start.

## Extending the Model

- **More data:** Add more tuples to `DATA` in `model.py` for better generalisation.
- **Deeper model:** Wrap `TransformerEncoder` / `TransformerDecoder` in a loop to stack N layers.
- **Beam search:** Replace `np.argmax` in `translate()` with a beam search loop for better output.
