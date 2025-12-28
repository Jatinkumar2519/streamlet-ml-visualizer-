import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time

st.set_page_config(layout="wide", page_title="Ridge Regression")

st.title("📈 Ridge Regression Visualizer")

left, right = st.columns([1, 2])

with left:
    st.write("## 🎛️ Parameters")

    alpha = st.slider("Learning Rate (α)", 0.0001, 0.1, 0.01, 0.0001)
    lambda_ = st.slider("Lambda (λ)", 0.0, 10.0, 1.0, 0.1)
    epochs = st.slider("Epochs", 10, 500, 200, 10)
    speed = st.slider("Animation Speed", 0.01, 0.5, 0.05, 0.01)
    noise = st.slider("Noise Level", 0.0, 2.0, 0.3, 0.1)

    n_samples = st.slider("Number of Samples", 50, 500, 100, 50)

    run = st.button("🚀 Run Training", type="primary")

with right:
    st.write("## 📉 Training Visualization")

    if run:
        np.random.seed(42)
        x = np.random.uniform(-3, 3, n_samples)
        y = 2 * x + 1 + np.random.normal(0, noise, n_samples)

        w, b = 0.0, 0.0
        losses = []

        plot_placeholder = st.empty()
        metrics_placeholder = st.empty()

        for epoch in range(epochs):
            y_pred = w * x + b
            loss = np.mean((y - y_pred)**2) + lambda_ * w**2
            losses.append(loss)

            dw = -(2/n_samples) * np.sum(x * (y - y_pred)) + 2 * lambda_ * w
            db = -(2/n_samples) * np.sum(y - y_pred)

            w -= alpha * dw
            b -= alpha * db

            if epoch % max(1, epochs // 50) == 0 or epoch == epochs - 1:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

                ax1.scatter(x, y, alpha=0.6)
                xs = np.linspace(x.min(), x.max(), 100)
                ax1.plot(xs, w * xs + b, 'r', linewidth=2)
                ax1.set_title(f"Epoch {epoch + 1}/{epochs}")
                ax1.grid(True, alpha=0.3)

                ax2.plot(losses)
                ax2.set_title("Training Loss")
                ax2.grid(True, alpha=0.3)

                plot_placeholder.pyplot(fig)
                plt.close()

                metrics_placeholder.markdown(f"""
                **Current Metrics:**
                - Weight (w): `{w:.4f}`
                - Bias (b): `{b:.4f}`
                - Loss: `{loss:.4f}`
                """)

                time.sleep(speed)

        st.success("✅ Training Complete!")

