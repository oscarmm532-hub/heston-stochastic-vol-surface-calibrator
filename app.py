import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from surface_calibrator import (
    calibrate_heston_to_surface,
    generate_market_vol_surface,
    simulate_heston_paths,
)

st.set_page_config(
    page_title="Heston Stochastic Volatility Surface Calibrator", page_icon="📐", layout="wide"
)

st.title("📐 Heston Stochastic Volatility Surface Calibrator & 3D Greeks Engine")
st.markdown(
    "Quantitative derivatives calibration engine built with **Python**, **SciPy (Little Heston"
    " Trap & Gauss-Laguerre Quadrature)**, **NumPy**, **Matplotlib**, and **Streamlit** to fit"
    " 3D implied volatility surfaces, audit Feller boundary conditions, and compute second-order"
    " cross-Greeks (**Vanna** and **Volga**)."
)

with st.sidebar:
  st.header("Target Market Regime Controls")
  true_rho = st.slider("Spot-Vol Correlation (ρ - Skew Driver)", -0.85, -0.15, -0.68, 0.03)
  true_sigma_v = st.slider("Vol-of-Vol (σ_v - Kurtosis / Smile)", 0.18, 0.65, 0.38, 0.02)
  true_kappa = st.slider("Mean Reversion Speed (κ)", 1.0, 4.5, 2.4, 0.2)
  risk_free_r = st.slider("Risk-Free Rate (r)", 0.01, 0.08, 0.045, 0.005)
  selected_T = st.selectbox("Smile Slice Maturity (Years)", [0.15, 0.25, 0.50, 1.00, 1.50], index=2)

S0 = 100.0
market_df = generate_market_vol_surface(
    S0=S0,
    r=risk_free_r,
    true_params=(true_kappa, 0.045, true_sigma_v, true_rho, 0.052),
    seed=42,
)
cal_res = calibrate_heston_to_surface(market_df, S0=S0, r=risk_free_r)
p = cal_res["params"]
surf_df = cal_res["surface_df"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Calibration IV RMSE", f"{cal_res['rmse_iv_bps']:.2f} bps")
m2.metric("Calibrated ρ / σ_v", f"ρ={p['rho']:.2f} | σ_v={p['sigma_v']:.2f}")
m3.metric("Calibrated κ / θ / v₀", f"{p['kappa']:.2f} / {p['theta']:.3f} / {p['v0']:.3f}")
m4.metric(
    "Feller Condition (2κθ > σ_v²)",
    f"{'PASSED' if cal_res['feller_satisfied'] else 'VIOLATED'} ({cal_res['feller_lhs']:.3f} vs {cal_res['feller_rhs']:.3f})",
)

col_3d, col_smile = st.columns([1.15, 1])

with col_3d:
  st.subheader("1. Calibrated 3D Implied Volatility Surface")
  piv = surf_df.pivot(index="maturity_T", columns="moneyness", values="model_iv") * 100.0
  X_grid, Y_grid = np.meshgrid(piv.columns.to_numpy(), piv.index.to_numpy())
  Z_grid = piv.to_numpy()

  fig3d = plt.figure(figsize=(6.6, 4.6), dpi=150)
  ax3d = fig3d.add_subplot(111, projection="3d")
  surf = ax3d.plot_surface(
      X_grid, Y_grid, Z_grid, cmap="viridis", edgecolor="#1e293b", linewidth=0.35, alpha=0.92
  )
  ax3d.set_xlabel("Moneyness (K / S₀)", fontsize=8.5)
  ax3d.set_ylabel("Maturity T (Years)", fontsize=8.5)
  ax3d.set_zlabel("Implied Vol (%)", fontsize=8.5)
  ax3d.set_title("Heston Model Implied Volatility Surface", fontsize=10.5, fontweight="bold")
  ax3d.view_init(elev=26, azim=-128)
  fig3d.colorbar(surf, shrink=0.55, aspect=12, pad=0.08)
  plt.tight_layout()
  st.pyplot(fig3d)

with col_smile:
  st.subheader(f"2. Volatility Smile Fit & Second-Order Greeks (T = {selected_T}y)")
  slice_df = surf_df[surf_df["maturity_T"] == selected_T].sort_values("moneyness")

  fig_sm, ax1 = plt.subplots(figsize=(6.2, 4.4), dpi=150)
  ax1.scatter(
      slice_df["moneyness"],
      slice_df["market_iv"] * 100.0,
      color="#dc2626",
      s=48,
      zorder=4,
      label="Observed Market IV (%)",
  )
  ax1.plot(
      slice_df["moneyness"],
      slice_df["model_iv"] * 100.0,
      color="#2563eb",
      linewidth=2.3,
      label="Calibrated Heston IV (%)",
  )
  ax1.set_xlabel("Moneyness (K / S₀)")
  ax1.set_ylabel("Implied Volatility (%)", color="#2563eb")
  ax1.grid(True, linestyle="--", alpha=0.35)

  ax2 = ax1.twinx()
  ax2.plot(
      slice_df["moneyness"],
      slice_df["vanna"],
      color="#10b981",
      linestyle="--",
      linewidth=1.8,
      label="Vanna (∂Δ/∂σ)",
  )
  ax2.set_ylabel("Vanna Sensitivity", color="#10b981")

  lines1, labels1 = ax1.get_legend_handles_labels()
  lines2, labels2 = ax2.get_legend_handles_labels()
  ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8.0, loc="upper right")
  ax1.set_title("Market vs. Heston Smile & Vanna Profile", fontsize=10.5, fontweight="bold")
  plt.tight_layout()
  st.pyplot(fig_sm)

st.divider()

col_mc, col_tbl = st.columns([1.05, 1.2])

with col_mc:
  st.subheader("3. Simulated Stochastic Volatility Paths (Full Truncation Euler)")
  t_grid, _, vol_paths = simulate_heston_paths(
      S0=S0,
      r=risk_free_r,
      kappa=p["kappa"],
      theta=p["theta"],
      sigma_v=p["sigma_v"],
      rho=p["rho"],
      v0=p["v0"],
      T=1.0,
      n_steps=252,
      n_paths=18,
      seed=42,
  )
  fig_mc, ax_mc = plt.subplots(figsize=(6.0, 3.8), dpi=150)
  for idx in range(vol_paths.shape[0]):
    ax_mc.plot(t_grid, vol_paths[idx] * 100.0, linewidth=1.1, alpha=0.65)
  ax_mc.axhline(
      np.sqrt(p["theta"]) * 100.0,
      color="#111827",
      linestyle="--",
      linewidth=1.8,
      label=f"Long-Run Vol √θ = {np.sqrt(p['theta'])*100:.1f}%",
  )
  ax_mc.set_xlabel("Time Horizon (Years)")
  ax_mc.set_ylabel("Instantaneous Volatility √v_t (%)")
  ax_mc.set_title("Mean-Reverting Stochastic Volatility Trajectories", fontsize=10.3, fontweight="bold")
  ax_mc.grid(True, linestyle="--", alpha=0.35)
  ax_mc.legend(fontsize=8.5)
  plt.tight_layout()
  st.pyplot(fig_mc)

with col_tbl:
  st.subheader(f"4. Option Chain Pricing & Cross-Greeks Table (T = {selected_T}y)")
  display_cols = [
      "strike_K",
      "moneyness",
      "market_iv",
      "model_iv",
      "iv_error_bps",
      "model_price",
      "delta",
      "vanna",
      "volga",
  ]
  st.dataframe(
      slice_df[display_cols].round(4),
      use_container_width=True,
      hide_index=True,
  )
