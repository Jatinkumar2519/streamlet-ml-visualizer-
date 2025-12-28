import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time

st.set_page_config(layout="wide", page_title="Elastic Net Regression")

st.title("📈 Elastic Net Regression Visualizer")

left, right = st.columns([1, 2])

with left:
    alpha = st.slider("Learning Rate (α)", 0.0001, 0.1, 0.01, 0.0001)
    lambda1 = st.slider("L1 (λ₁)", 0.0, 5.0, 0.5, 0.1)
    lambda2 = st.slider("L2 (λ₂)", 0.0, 5.0, 0.5, 0.1)
    epochs = st.slider("Epochs", 10, 500, 200, 10)
    speed = st.slider("Animation Speed", 0.01, 0.5, 0.05, 0.01)
    noise = st.slider("Noise Level", 0.0, 2.0, 0.3, 0.1)
    n_samples = st.slider("Number of Samples", 50, 500, 100, 50)

    run = st.button("🚀 Run Training", type="primary")

with right:
    if run:
        np.random.seed(42)
        x = np.random.uniform(-3, 3, n_samples)
        y = 2 * x + 1 + np.random.normal(0, noise, n_samples)

        w, b = 0.0, 0.0
        losses = []

        plot_placeholder = st.empty()

        for epoch in range(epochs):
            y_pred = w * x + b
            loss = (
                np.mean((y - y_pred)**2)
                + lambda1 * abs(w)
                + lambda2 * w**2
            )
            losses.append(loss)

            dw = (
                -(2/n_samples) * np.sum(x * (y - y_pred))
                + lambda1 * np.sign(w)
                + 2 * lambda2 * w
            )
            db = -(2/n_samples) * np.sum(y - y_pred)

            w -= alpha * dw
            b -= alpha * db

            if epoch % max(1, epochs // 50) == 0:
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.scatter(x, y, alpha=0.6)
                xs = np.linspace(x.min(), x.max(), 100)
                ax.plot(xs, w * xs + b, 'r', linewidth=2)
                ax.set_title(f"Epoch {epoch}")
                plot_placeholder.pyplot(fig)
                plt.close()

                time.sleep(speed)

        st.success("✅ Training Complete!")
