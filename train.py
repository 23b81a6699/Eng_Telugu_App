"""
train.py
════════
Run this ONCE before launching the Streamlit app.
It trains the Transformer from model.py and saves weights + vocabularies
to the saved_model/ folder, which app.py then loads.

Usage:
    python train.py

Output:
    saved_model/transformer_eng_telugu.keras   ← trained model weights
    saved_model/vocabularies.pkl               ← source & target vocab lists
"""

from model import train_and_save

if __name__ == "__main__":
    print("=" * 55)
    print(" English → Telugu Transformer — Training Script")
    print(" Architecture: from transformer_Eng_French.ipynb")
    print("=" * 55)
    train_and_save()
    print("\nDone! Now run:  streamlit run app.py")
