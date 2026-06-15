import streamlit as st
import tensorflow as tf
import numpy as np
import joblib

from tensorflow.keras.layers import (
    Embedding,
    Dense,
    LayerNormalization,
    MultiHeadAttention,
    TextVectorization
)

# =====================================================
# CUSTOM LAYERS
# =====================================================

class PositionalEmbedding(tf.keras.layers.Layer):

    def __init__(
        self,
        sequence_length,
        vocab_size,
        embed_dim,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.sequence_length = sequence_length
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        self.token_embedding = Embedding(
            input_dim=vocab_size,
            output_dim=embed_dim
        )

        self.position_embedding = Embedding(
            input_dim=sequence_length,
            output_dim=embed_dim
        )

    def call(self, inputs):

        length = tf.shape(inputs)[-1]

        positions = tf.range(
            start=0,
            limit=length,
            delta=1
        )

        embedded_tokens = self.token_embedding(
            inputs
        )

        embedded_positions = self.position_embedding(
            positions
        )

        return embedded_tokens + embedded_positions

    def get_config(self):

        config = super().get_config()

        config.update({
            "sequence_length": self.sequence_length,
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim
        })

        return config


class GPTBlock(tf.keras.layers.Layer):

    def __init__(
        self,
        embed_dim,
        dense_dim,
        num_heads,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.embed_dim = embed_dim
        self.dense_dim = dense_dim
        self.num_heads = num_heads

        self.attention = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )

        self.ffn = tf.keras.Sequential([
            Dense(
                dense_dim,
                activation="relu"
            ),
            Dense(embed_dim)
        ])

        self.layernorm1 = LayerNormalization()

        self.layernorm2 = LayerNormalization()

    def call(self, inputs):

        attention_output = self.attention(
            query=inputs,
            value=inputs,
            key=inputs,
            use_causal_mask=True
        )

        x = self.layernorm1(
            inputs + attention_output
        )

        ffn_output = self.ffn(x)

        return self.layernorm2(
            x + ffn_output
        )

    def get_config(self):

        config = super().get_config()

        config.update({
            "embed_dim": self.embed_dim,
            "dense_dim": self.dense_dim,
            "num_heads": self.num_heads
        })

        return config


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Tiny GPT Generator",
    page_icon="🤖",
    layout="wide"
)

# =====================================================
# CONSTANTS
# =====================================================

VOCAB_SIZE = 1000
SEQUENCE_LENGTH = 10

# =====================================================
# LOAD VOCABULARY
# =====================================================

vocab = joblib.load(
    "models/vocabulary.pkl"
)

index_lookup = dict(
    zip(
        range(len(vocab)),
        vocab
    )
)

# =====================================================
# REBUILD VECTORIZER
# =====================================================

vectorizer = TextVectorization(
    max_tokens=VOCAB_SIZE,
    output_mode="int",
    output_sequence_length=SEQUENCE_LENGTH
)

vectorizer.set_vocabulary(vocab)

# =====================================================
# LOAD MODEL
# =====================================================

model = tf.keras.models.load_model(
    "models/gpt_model.keras",
    custom_objects={
        "PositionalEmbedding": PositionalEmbedding,
        "GPTBlock": GPTBlock
    },
    compile=False
)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🤖 Tiny GPT")

    st.markdown("""
    ### Architecture

    ✅ Positional Embeddings

    ✅ Multi-Head Attention

    ✅ Transformer Decoder

    ✅ GPT-style Text Generation

    Built completely from scratch using TensorFlow.
    """)

    st.markdown("---")

    st.subheader("Try Examples")

    examples = [
        "i love",
        "how are",
        "what is",
        "where are",
        "thank",
        "good"
    ]

    selected = st.selectbox(
        "Example Prompt",
        examples
    )

# =====================================================
# MAIN PAGE
# =====================================================

st.title("🤖 Tiny GPT Text Generator")

st.write(
    """
    Generate text using a miniature GPT-style Transformer Decoder.
    This model was trained from scratch and predicts the next word
    based on previous context.
    """
)

st.markdown("---")

prompt = st.text_input(
    "Enter Prompt",
    value=selected
)

num_words = st.slider(
    "Words to Generate",
    min_value=1,
    max_value=10,
    value=5
)

# =====================================================
# GENERATE
# =====================================================

if st.button("🚀 Generate Text"):

    generated_text = prompt

    for _ in range(num_words):

        tokenized = vectorizer(
            [generated_text]
        )

        tokenized = tokenized[:, :-1]

        predictions = model.predict(
            tokenized,
            verbose=0
        )

        length = np.count_nonzero(
            tokenized[0]
        )

        if length == 0:
            break

        next_token_id = np.argmax(
            predictions[0, length - 1]
        )

        if next_token_id == 0:
            break

        next_word = index_lookup.get(
            next_token_id,
            ""
        )

        generated_text += " " + next_word

    st.success("Generated Text")

    st.code(
        generated_text,
        language="text"
    )

    st.info(
        f"Generated {num_words} token(s) using Transformer decoding."
    )

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Built using TensorFlow, Multi-Head Attention, Positional Embeddings, and Transformer Decoder blocks."
)