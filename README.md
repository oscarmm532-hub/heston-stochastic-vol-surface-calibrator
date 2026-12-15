# Heston Stochastic Volatility Surface Calibrator & 3D Greeks Engine

A quantitative derivatives calibration and risk modeling engine built with **Python**, **SciPy (Little Heston Trap & Gauss-Laguerre Quadrature)**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit** that fits 3D implied volatility surfaces, enforces Feller variance positivity bounds, computes second-order cross-Greeks (**Vanna** and **Volga**), and simulates coupled stochastic volatility paths.

🚀 **Live Demo:** [Try the Heston Volatility Surface Calibrator Here](https://oscar-heston-vol-surface.streamlit.app/)

## Modular Derivatives Calibration & Risk Architecture
```mermaid
flowchart LR
    A["Market Implied Vol Grid<br/>Maturities T × Moneyness K/S₀"] --> B["Little Heston Trap CF<br/>Branch-Cut Stable Characteristic Fn"]
    B --> C["48-Node Gauss-Laguerre<br/>Fast Vectorized Option Pricing"]
    C --> D["Trust-Region Least Squares<br/>(κ, θ, σ_v, ρ, v₀) & Feller Audit"]
    D --> E["3D Surface, Vanna/Volga<br/>& Full-Truncation Euler Paths"]
```

## Project Structure
* `src/heston_pricing_engine.py` — Implements the Albrecher et al. *Little Heston Trap* characteristic function, 48-node Gauss-Laguerre numerical quadrature for European Call valuation, Brent root-finding for Black-Scholes implied volatility inversion, and analytical first/second-order Greeks (`Delta`, `Gamma`, `Vega`, `Vanna`, `Volga`).
* `src/surface_calibrator.py` — Generates synthetic market implied volatility surfaces with negative skew, calibrates the 5 Heston structural parameters via bounded Trust-Region Reflective optimization (`scipy.optimize.least_squares`), verifies the Feller condition ($2\kappa\theta > \sigma_v^2$), and simulates coupled spot-variance paths via Full Truncation Euler discretization.
* `app.py` — Interactive Streamlit quantitative workstation featuring regime sliders ($\rho$, $\sigma_v$, $\kappa$, $r$), 3D implied volatility surface rendering, maturity-slice volatility smile and Vanna overlays, Monte Carlo variance trajectories, and option chain tables.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Numerical Stability via Little Heston Trap:** Eliminates complex logarithm branch-cut discontinuities across long maturities and high vol-of-vol regimes during characteristic function integration.
* **Second-Order Cross-Greeks Attribution:** Quantifies `Vanna` ($\partial \Delta / \partial \sigma$) and `Volga` ($\partial^2 V / \partial \sigma^2$) across strikes to measure smile-risk exposure beyond standard Black-Scholes sensitivities.
* **Feller Boundary Diagnostics:** Automatically checks $2\kappa\theta > \sigma_v^2$ post-calibration to verify whether the CIR variance process remains strictly positive.

<img width="923" height="427" alt="image" src="https://github.com/user-attachments/assets/45cf064a-2e17-497f-ab70-d41f81bdda03" />
