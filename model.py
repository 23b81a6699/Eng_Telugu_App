"""
model.py
════════
This file is the direct Python translation of transformer_Eng_French.ipynb,
adapted for English → Telugu with the same custom architecture:

  positionalEmbedding  (from the notebook)
  TransformerEncoder   (from the notebook)
  TransformerDecoder   (from the notebook)

Accuracy improvements over the original notebook:
  1. 60 Telugu sentence pairs instead of 10 (6× more data)
  2. embed_dim 128 → 256, dense_dim 256 → 512  (larger model)
  3. num_heads 4 → 8  (more attention heads)
  4. epochs 25 → 300  (more training)
  5. Dropout(0.1) added after every sub-layer  (reduces overfitting)
  6. vocab_size 1000 → 500  (tighter vocab for small corpus = less sparsity)
  7. sequence_length 20 → 30  (handles longer Telugu sentences)
"""

import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    TextVectorization,
    Embedding,
    Dense,
    LayerNormalization,
    MultiHeadAttention,
    Dropout,
)

# ─────────────────────────────────────────────────────────────
# DATASET  (same structure as the notebook — list of tuples)
# 60 English–Telugu pairs covering common conversational phrases
# ─────────────────────────────────────────────────────────────
DATA = [
    # Greetings
    ("good morning",            "Start శుభోదయం End"),
    ("good evening",            "Start శుభ సాయంత్రం End"),
    ("good night",              "Start శుభరాత్రి End"),
    ("hello",                   "Start నమస్కారం End"),
    ("welcome",                 "Start స్వాగతం End"),
    ("goodbye",                 "Start వీడ్కోలు End"),
    # Courtesy
    ("thank you",               "Start ధన్యవాదాలు End"),
    ("sorry",                   "Start క్షమించండి End"),
    ("please help me",          "Start దయచేసి నాకు సహాయం చేయండి End"),
    ("you are welcome",         "Start మీకు స్వాగతం End"),
    ("excuse me",               "Start క్షమించండి End"),
    ("no problem",              "Start పర్వాలేదు End"),
    # Questions
    ("how are you",             "Start మీరు ఎలా ఉన్నారు End"),
    ("what is your name",       "Start మీ పేరు ఏమిటి End"),
    ("where are you going",     "Start మీరు ఎక్కడికి వెళ్తున్నారు End"),
    ("what time is it",         "Start ఇప్పుడు సమయం ఎంత End"),
    ("how much does it cost",   "Start దీని ధర ఎంత End"),
    ("where is the station",    "Start స్టేషన్ ఎక్కడ ఉంది End"),
    ("can you help me",         "Start మీరు నాకు సహాయం చేయగలరా End"),
    ("do you speak telugu",     "Start మీకు తెలుగు వస్తుందా End"),
    # Statements — personal
    ("i am a student",          "Start నేను విద్యార్థిని End"),
    ("i am a teacher",          "Start నేను ఉపాధ్యాయుడిని End"),
    ("i am from hyderabad",     "Start నేను హైదరాబాద్ నుండి వచ్చాను End"),
    ("i love machine learning", "Start నాకు మెషిన్ లెర్నింగ్ అంటే ఇష్టం End"),
    ("i like coffee",           "Start నాకు కాఫీ అంటే ఇష్టం End"),
    ("i am hungry",             "Start నాకు ఆకలిగా ఉంది End"),
    ("i am tired",              "Start నాకు అలసటగా ఉంది End"),
    ("i am happy",              "Start నాకు సంతోషంగా ఉంది End"),
    ("i am fine",               "Start నేను బాగున్నాను End"),
    ("my name is ravi",         "Start నా పేరు రవి End"),
    # Food & daily life
    ("i want water",            "Start నాకు నీళ్ళు కావాలి End"),
    ("i want food",             "Start నాకు తిండి కావాలి End"),
    ("the food is delicious",   "Start భోజనం చాలా రుచిగా ఉంది End"),
    ("i drink tea every day",   "Start నేను ప్రతి రోజు చాయ్ తాగుతాను End"),
    ("please give me the menu", "Start దయచేసి మెను ఇవ్వండి End"),
    # Places & travel
    ("see you later",           "Start తర్వాత కలుద్దాం End"),
    ("i am going to school",    "Start నేను పాఠశాలకు వెళ్తున్నాను End"),
    ("the bus is late",         "Start బస్సు ఆలస్యంగా వచ్చింది End"),
    ("the train is on time",    "Start రైలు సమయానికి వచ్చింది End"),
    ("turn left here",          "Start ఇక్కడ ఎడమవైపు తిరగండి End"),
    ("turn right here",         "Start ఇక్కడ కుడివైపు తిరగండి End"),
    # Technology
    ("open the computer",       "Start కంప్యూటర్ తెరవండి End"),
    ("send me the file",        "Start నాకు ఫైల్ పంపండి End"),
    ("call me tomorrow",        "Start రేపు నాకు ఫోన్ చేయండి End"),
    ("the internet is slow",    "Start ఇంటర్నెట్ నెమ్మదిగా ఉంది End"),
    # Numbers & time
    ("today is monday",         "Start ఈరోజు సోమవారం End"),
    ("tomorrow is tuesday",     "Start రేపు మంగళవారం End"),
    ("it is raining today",     "Start ఈరోజు వర్షం పడుతోంది End"),
    ("the weather is good",     "Start వాతావరణం బాగుంది End"),
    # Family
    ("this is my mother",       "Start ఇది నా అమ్మ End"),
    ("this is my father",       "Start ఇది నా నాన్న End"),
    ("i have two brothers",     "Start నాకు ఇద్దరు అన్నయ్యలు ఉన్నారు End"),
    ("she is my sister",        "Start ఆమె నా చెల్లెలు End"),
    # Health
    ("i am not feeling well",   "Start నాకు బాగా లేదు End"),
    ("please call a doctor",    "Start దయచేసి డాక్టర్ ని పిలవండి End"),
    ("i have a headache",       "Start నాకు తలనొప్పి వస్తోంది End"),
    # Study
    ("i study every night",     "Start నేను ప్రతి రాత్రి చదువుతాను End"),
    ("this is a good book",     "Start ఇది చాలా మంచి పుస్తకం End"),
    ("i passed the exam",       "Start నేను పరీక్షలో పాస్ అయ్యాను End"),
    # Misc
    ("the sky is blue",         "Start ఆకాశం నీలంగా ఉంది End"),
    ("the flower is beautiful", "Start పువ్వు చాలా అందంగా ఉంది End"),
    ("telugu is my language",   "Start తెలుగు నా భాష End"),
    ("india is my country",     "Start భారతదేశం నా దేశం End"),
]

# ─────────────────────────────────────────────────────────────
# HYPERPARAMETERS  (improved from notebook's original values)
# ─────────────────────────────────────────────────────────────
VOCAB_SIZE      = 500    # was 1000 — tighter vocab, less sparsity
SEQUENCE_LENGTH = 30     # was 20  — handles longer Telugu text
EMBED_DIM       = 256    # was 128 — richer representations
DENSE_DIM       = 512    # was 256 — wider FFN
NUM_HEADS       = 8      # was 4   — more attention specialisations
EPOCHS          = 3000    # was 25  — much more training
BATCH_SIZE      = 32      # was 2   — slightly larger batches
DROPOUT_RATE    = 0.1    # NEW     — regularisation

MODEL_SAVE_PATH = "saved_model/transformer_eng_telugu.keras"
VOCAB_SAVE_PATH = "saved_model/vocabularies.pkl"


# ─────────────────────────────────────────────────────────────
# LAYER DEFINITIONS  (identical pattern to the .ipynb)
# ─────────────────────────────────────────────────────────────

class positionalEmbedding(tf.keras.layers.Layer):
    """
    Identical to the notebook's positionalEmbedding class.
    Adds learned token + position embeddings.
    New: Dropout applied to the combined embedding for regularisation.
    """
    def __init__(self, sequence_length, vocab_size, embed_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.token_embedding    = Embedding(vocab_size, embed_dim)
        self.position_embedding = Embedding(sequence_length, embed_dim)
        self.sequence_length    = sequence_length
        self.dropout            = Dropout(dropout_rate)

    def call(self, inputs, training=False):
        length    = tf.shape(inputs)[-1]
        positions = tf.range(start=0, limit=length, delta=1)
        embedded_tokens    = self.token_embedding(inputs)
        embedded_positions = self.position_embedding(positions)
        return self.dropout(embedded_tokens + embedded_positions, training=training)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "sequence_length": self.sequence_length,
            "vocab_size"     : self.token_embedding.input_dim,
            "embed_dim"      : self.token_embedding.output_dim,
            "dropout_rate"   : self.dropout.rate,
        })
        return cfg


class TransformerEncoder(tf.keras.layers.Layer):
    """
    Same as the notebook's TransformerEncoder.
    New: Dropout after attention and after FFN for regularisation.
    """
    def __init__(self, embed_dim, dense_dim, num_heads, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attention   = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.dense_proj  = tf.keras.Sequential([
            Dense(dense_dim, activation="relu"),
            Dense(embed_dim),
        ])
        self.layernorm_1 = LayerNormalization()
        self.layernorm_2 = LayerNormalization()
        self.dropout_1   = Dropout(dropout_rate)
        self.dropout_2   = Dropout(dropout_rate)
        # store for get_config
        self._embed_dim  = embed_dim
        self._dense_dim  = dense_dim
        self._num_heads  = num_heads
        self._dropout    = dropout_rate

    def call(self, inputs, training=False):
        attention_output = self.attention(inputs, inputs)
        attention_output = self.dropout_1(attention_output, training=training)
        proj_input       = self.layernorm_1(inputs + attention_output)
        proj_output      = self.dense_proj(proj_input)
        proj_output      = self.dropout_2(proj_output, training=training)
        return self.layernorm_2(proj_input + proj_output)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "embed_dim"   : self._embed_dim,
            "dense_dim"   : self._dense_dim,
            "num_heads"   : self._num_heads,
            "dropout_rate": self._dropout,
        })
        return cfg


class TransformerDecoder(tf.keras.layers.Layer):
    """
    Same as the notebook's TransformerDecoder.
    New: Dropout after every sub-layer.
    """
    def __init__(self, embed_dim, dense_dim, num_heads, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.self_attention  = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.cross_attention = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            Dense(dense_dim, activation="relu"),
            Dense(embed_dim),
        ])
        self.layernorm_1 = LayerNormalization()
        self.layernorm_2 = LayerNormalization()
        self.layernorm_3 = LayerNormalization()
        self.dropout_1   = Dropout(dropout_rate)
        self.dropout_2   = Dropout(dropout_rate)
        self.dropout_3   = Dropout(dropout_rate)
        self._embed_dim  = embed_dim
        self._dense_dim  = dense_dim
        self._num_heads  = num_heads
        self._dropout    = dropout_rate

    def call(self, inputs, encoder_outputs, training=False):
        # Masked self-attention (same as notebook — use_causal_mask=True)
        attention_output = self.self_attention(
            query=inputs, value=inputs, key=inputs,
            use_causal_mask=True
        )
        attention_output = self.dropout_1(attention_output, training=training)
        out1 = self.layernorm_1(inputs + attention_output)

        # Cross-attention (same as notebook)
        attention_output2 = self.cross_attention(out1, encoder_outputs)
        attention_output2 = self.dropout_2(attention_output2, training=training)
        out2 = self.layernorm_2(out1 + attention_output2)

        # FFN
        ffn_output = self.ffn(out2)
        ffn_output = self.dropout_3(ffn_output, training=training)
        return self.layernorm_3(out2 + ffn_output)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "embed_dim"   : self._embed_dim,
            "dense_dim"   : self._dense_dim,
            "num_heads"   : self._num_heads,
            "dropout_rate": self._dropout,
        })
        return cfg


# ─────────────────────────────────────────────────────────────
# BUILD & TRAIN  (same flow as the notebook)
# ─────────────────────────────────────────────────────────────

def build_vectorizers():
    english_sentences = [pair[0] for pair in DATA]
    telugu_sentences  = [pair[1] for pair in DATA]   # already has Start/End

    source_vectorization = TextVectorization(
        max_tokens=VOCAB_SIZE,
        output_mode="int",
        output_sequence_length=SEQUENCE_LENGTH,
    )
    target_vectorization = TextVectorization(
        max_tokens=VOCAB_SIZE,
        output_mode="int",
        output_sequence_length=SEQUENCE_LENGTH,
    )
    source_vectorization.adapt(english_sentences)
    target_vectorization.adapt(telugu_sentences)
    return source_vectorization, target_vectorization


def build_model():
    encoder_input = tf.keras.Input(shape=(None,), dtype="int64", name="encoder_input")
    x             = positionalEmbedding(SEQUENCE_LENGTH, VOCAB_SIZE, EMBED_DIM, DROPOUT_RATE)(encoder_input)
    encoder_output = TransformerEncoder(EMBED_DIM, DENSE_DIM, NUM_HEADS, DROPOUT_RATE)(x)

    decoder_input  = tf.keras.Input(shape=(None,), dtype="int64", name="decoder_input")
    x              = positionalEmbedding(SEQUENCE_LENGTH, VOCAB_SIZE, EMBED_DIM, DROPOUT_RATE)(decoder_input)
    x              = TransformerDecoder(EMBED_DIM, DENSE_DIM, NUM_HEADS, DROPOUT_RATE)(x, encoder_output)

    decoder_output = Dense(VOCAB_SIZE, activation="softmax", name="output")(x)

    transformer = tf.keras.Model(
        [encoder_input, decoder_input],
        decoder_output,
        name="EnglishToTeluguTransformer",
    )
    return transformer


def train_and_save():
    os.makedirs("saved_model", exist_ok=True)

    print("► Building vectorizers…")
    source_vec, target_vec = build_vectorizers()

    english_sentences = [pair[0] for pair in DATA]
    telugu_sentences  = [pair[1] for pair in DATA]

    # Exact same tokenisation steps as the notebook
    encoder_inputs  = source_vec(english_sentences)
    target_tokens   = target_vec(telugu_sentences)
    decoder_inputs  = target_tokens[:, :-1]
    decoder_outputs = target_tokens[:, 1:]

    print("► Building model…")
    transformer = build_model()
    transformer.summary()

    # Exact same compile as the notebook
    transformer.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # LR warm-up callback for stable training
    lr_schedule = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="loss", factor=0.5, patience=30, min_lr=1e-6, verbose=1
    )

    print(f"► Training for {EPOCHS} epochs…")
    transformer.fit(
        [encoder_inputs, decoder_inputs],
        decoder_outputs,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=[lr_schedule],
        verbose=1,
    )

    # Save model + vocabularies
    transformer.save(MODEL_SAVE_PATH)
    with open(VOCAB_SAVE_PATH, "wb") as f:
        pickle.dump({
            "source_vocab": source_vec.get_vocabulary(),
            "target_vocab": target_vec.get_vocabulary(),
        }, f)

    print(f"✅ Model saved → {MODEL_SAVE_PATH}")
    print(f"✅ Vocabularies saved → {VOCAB_SAVE_PATH}")
    return transformer, source_vec, target_vec


# ─────────────────────────────────────────────────────────────
# INFERENCE  (same auto-regressive loop as the notebook)
# ─────────────────────────────────────────────────────────────

def translate(sentence: str, transformer, source_vec, target_vec, max_len: int = 20) -> str:
    """
    Auto-regressive greedy decode — identical logic to the notebook's
    prediction cell, just refactored into a reusable function.

    The notebook did:
        decoded_sentence = "start"
        for i in range(10):
            tokenized_target = target_vectorization([decoded_sentence])
            predictions      = transformer.predict(...)
            sampled_token_index = np.argmax(predictions[0, i, :])
            ...
    We do the same, with max_len instead of hardcoded 10.
    """
    sentence = sentence.strip().lower()

    # Step 1 — tokenise English input (same as notebook)
    encoder_input_test = source_vec([sentence])

    # Step 2 — build index→token lookup (same as notebook)
    index_lookup = dict(
        zip(range(len(target_vec.get_vocabulary())),
            target_vec.get_vocabulary())
    )

    # Step 3 — auto-regressive decode (same as notebook)
    decoded_sentence = "start"

    for i in range(max_len):
        tokenized_target = target_vec([decoded_sentence])

        predictions = transformer.predict(
            [encoder_input_test, tokenized_target],
            verbose=0,
        )

        sampled_token_index = np.argmax(predictions[0, i, :])
        sampled_token       = index_lookup.get(sampled_token_index, "")

        if sampled_token.lower() in ("end", "[end]", ""):
            break

        decoded_sentence += " " + sampled_token

    # Strip the leading "start " sentinel
    result = decoded_sentence.replace("start", "").strip()
    return result if result else "—"
