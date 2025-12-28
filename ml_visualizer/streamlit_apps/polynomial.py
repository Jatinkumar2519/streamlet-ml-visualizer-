import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time

st.set_page_config(layout="wide", page_title="Polynomial Regression")

st.title("📈 Polynomial Regression Visualizer")

left, right = st.columns([1, 2])

with left:
    st.write("## 🎛️ Parameters")

    degree = st.slider("Polynomial Degree", 1, 6, 2)
    alpha = st.slider("Learning Rate (α)", 0.0001, 0.1, 0.01, 0.0001)
    epochs = st.slider("Epochs", 10, 500, 200, 10)
    speed = st.slider("Animation Speed", 0.01, 0.5, 0.05, 0.01)
    noise = st.slider("Noise Level", 0.0, 2.0, 0.3, 0.1)

    st.write("## 📊 Data Generation")
    n_samples = st.slider("Number of Samples", 50, 500, 100, 50)

    run = st.button("🚀 Run Training", type="primary")

with right:
    st.write("## 📉 Training Visualization")

    if run:
        np.random.seed(42)
        x = np.random.uniform(-3, 3, n_samples)
        y = 3 * x**2 + 2 * x + 1 + np.random.normal(0, noise, n_samples)

        X = np.vstack([x**i for i in range(degree + 1)]).T
        w = np.zeros(degree + 1)

        losses = []
        plot_placeholder = st.empty()
        metrics_placeholder = st.empty()

        for epoch in range(epochs):
            y_pred = X @ w
            loss = np.mean((y - y_pred) ** 2)
            losses.append(loss)

            grad = -(2/n_samples) * X.T @ (y - y_pred)
            w -= alpha * grad

            if epoch % max(1, epochs // 50) == 0 or epoch == epochs - 1:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

                ax1.scatter(x, y, alpha=0.6)
                xs = np.linspace(x.min(), x.max(), 200)
                Xs = np.vstack([xs**i for i in range(degree + 1)]).T
                ax1.plot(xs, Xs @ w, 'r', linewidth=2)
                ax1.set_title(f"Epoch {epoch + 1}/{epochs}")
                ax1.grid(True, alpha=0.3)

                ax2.plot(losses)
                ax2.set_title("Training Loss")
                ax2.grid(True, alpha=0.3)

                plot_placeholder.pyplot(fig)
                plt.close()

                metrics_placeholder.markdown(f"""
                **Current Metrics:**
                - Degree: `{degree}`
                - Loss (MSE): `{loss:.4f}`
                - Epoch: `{epoch + 1}/{epochs}`
                """)

                time.sleep(speed)

        st.success("✅ Training Complete!")
