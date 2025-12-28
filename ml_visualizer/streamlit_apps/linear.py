import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time

st.set_page_config(layout="wide", page_title="Linear Regression")

st.title("📈 Linear Regression Visualizer")

left, right = st.columns([1, 2])

with left:
    st.write("## 🎛️ Parameters")
    
    alpha = st.slider("Learning Rate (α)", 0.001, 1.0, 0.01, 0.001)
    epochs = st.slider("Epochs", 10, 500, 100, 10)
    speed = st.slider("Animation Speed", 0.01, 0.5, 0.05, 0.01)
    noise = st.slider("Noise Level", 0.0, 2.0, 0.3, 0.1)
    
    st.write("## 📊 Data Generation")
    n_samples = st.slider("Number of Samples", 50, 500, 100, 50)
    true_slope = st.slider("True Slope", -5.0, 5.0, 2.0, 0.5)
    true_intercept = st.slider("True Intercept", -5.0, 5.0, 1.0, 0.5)
    
    run = st.button("🚀 Run Training", type="primary")

with right:
    st.write("## 📉 Training Visualization")
    
    if run:
        # Generate data
        np.random.seed(42)
        x = np.random.uniform(-3, 3, n_samples)
        y = true_slope * x + true_intercept + np.random.normal(0, noise, n_samples)
        
        # Reshape for matrix operations
        X = x.reshape(-1, 1)
        
        # Initialize parameters
        w = 0.0
        b = 0.0
        
        # Storage for metrics
        losses = []
        
        # Create placeholders
        plot_placeholder = st.empty()
        metrics_placeholder = st.empty()
        
        for epoch in range(epochs):
            # Forward pass
            y_pred = w * x + b
            
            # Compute loss (MSE)
            loss = np.mean((y - y_pred) ** 2)
            losses.append(loss)
            
            # Backward pass (gradients)
            dw = -(2/n_samples) * np.sum(x * (y - y_pred))
            db = -(2/n_samples) * np.sum(y - y_pred)
            
            # Update parameters
            w -= alpha * dw
            b -= alpha * db
            
            # Visualize every few epochs
            if epoch % max(1, epochs // 50) == 0 or epoch == epochs - 1:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
                
                # Plot 1: Data and regression line
                ax1.scatter(x, y, alpha=0.6, s=30, label='Data points')
                
                # Plot regression line
                x_line = np.linspace(x.min(), x.max(), 100)
                y_line = w * x_line + b
                ax1.plot(x_line, y_line, 'r-', linewidth=2, label=f'y = {w:.2f}x + {b:.2f}')
                
                # Plot true line
                y_true_line = true_slope * x_line + true_intercept
                ax1.plot(x_line, y_true_line, 'g--', linewidth=2, alpha=0.5, label=f'True: y = {true_slope}x + {true_intercept}')
                
                ax1.set_xlabel('X', fontsize=12)
                ax1.set_ylabel('Y', fontsize=12)
                ax1.set_title(f'Epoch {epoch + 1}/{epochs}', fontsize=14, fontweight='bold')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                # Plot 2: Loss curve
                ax2.plot(losses, 'b-', linewidth=2)
                ax2.set_xlabel('Epoch', fontsize=12)
                ax2.set_ylabel('Loss (MSE)', fontsize=12)
                ax2.set_title('Training Loss', fontsize=14, fontweight='bold')
                ax2.grid(True, alpha=0.3)
                
                plt.tight_layout()
                plot_placeholder.pyplot(fig)
                plt.close()
                
                # Display metrics
                metrics_placeholder.markdown(f"""
                **Current Metrics:**
                - Weight (w): `{w:.4f}` (True: `{true_slope}`)
                - Bias (b): `{b:.4f}` (True: `{true_intercept}`)
                - Loss (MSE): `{loss:.4f}`
                - Epoch: `{epoch + 1}/{epochs}`
                """)
                
                time.sleep(speed)
        
        st.success("✅ Training Complete!")
        
        # Final statistics
        st.write("## 📊 Final Results")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Final Weight", f"{w:.4f}", f"{w - true_slope:.4f}")
        with col2:
            st.metric("Final Bias", f"{b:.4f}", f"{b - true_intercept:.4f}")
        with col3:
            st.metric("Final Loss", f"{loss:.4f}")

with st.expander("ℹ️ About Linear Regression"):
    st.markdown("""
    **Linear Regression** finds the best-fitting straight line through data points.
    
    **Model:** `y = wx + b`
    - `w`: weight (slope)
    - `b`: bias (intercept)
    
    **Loss Function:** Mean Squared Error (MSE)
    - `L = (1/n) Σ(y_true - y_pred)²`
    
    **Gradient Descent Updates:**
    - `w = w - α * ∂L/∂w`
    - `b = b - α * ∂L/∂b`
    
    **Use Cases:** Predicting continuous values, trend analysis, forecasting
    """)