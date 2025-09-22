import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras import regularizers

st.set_page_config(page_title="Sparse Autoencoder", layout="wide")
st.title("🔹 Day 40 — Sparse Autoencoder for Dimensionality Reduction")

st.markdown("""
This app demonstrates a **Sparse Autoencoder** applied to the MNIST dataset.  
Sparse autoencoders learn compressed representations while forcing hidden neurons to be **sparse**.
""")

# --- Load MNIST dataset ---
(x_train, _), (x_test, _) = mnist.load_data()
x_train = x_train.astype("float32") / 255.
x_test = x_test.astype("float32") / 255.
x_train = x_train.reshape((len(x_train), -1))
x_test = x_test.reshape((len(x_test), -1))

# --- Model Parameters ---
encoding_dim = st.slider("Encoding dimension (bottleneck size)", 16, 128, 32, step=16)
l1_reg = st.slider("L1 regularization strength", 1e-6, 1e-2, 1e-4, format="%.6f")

# --- Build Sparse Autoencoder ---
input_img = Input(shape=(784,))
encoded = Dense(
    encoding_dim,
    activation="relu",
    activity_regularizer=regularizers.l1(l1_reg)
)(input_img)
decoded = Dense(784, activation="sigmoid")(encoded)

autoencoder = Model(input_img, decoded)
autoencoder.compile(optimizer="adam", loss="binary_crossentropy")

# Encoder model
encoder = Model(input_img, encoded)

if st.button("Train Sparse Autoencoder"):
    with st.spinner("Training... (few epochs for demo)"):
        autoencoder.fit(
            x_train, x_train,
            epochs=5,
            batch_size=256,
            shuffle=True,
            validation_data=(x_test, x_test),
            verbose=0
        )

    st.success("✅ Training complete!")

    # Encoded representation
    encoded_imgs = encoder.predict(x_test)
    decoded_imgs = autoencoder.predict(x_test)

    # Show some original vs reconstructed
    n = 10
    plt.figure(figsize=(20, 4))
    for i in range(n):
        # Original
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(x_test[i].reshape(28, 28), cmap="gray")
        plt.title("Original")
        plt.axis("off")

        # Reconstructed
        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(decoded_imgs[i].reshape(28, 28), cmap="gray")
        plt.title("Reconstructed")
        plt.axis("off")
    st.pyplot(plt.gcf())

else:
    st.info("Click **Train Sparse Autoencoder** to start training.")
