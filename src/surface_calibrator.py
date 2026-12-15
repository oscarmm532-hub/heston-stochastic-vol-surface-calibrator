import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from heston_pricing_engine import (
    compute_second_order_greeks,
    heston_call_price,
    implied_volatility_call,
)


def generate_market_vol_surface(
    S0: float = 100.0,
    r: float = 0.045,
    true_params: tuple[float, float, float, float, float] = (2.4, 0.045, 0.38, -0.68, 0.052),
    seed: int = 42,
) -> pd.DataFrame:
  """Genera una superficie de volatilidad implícita de mercado con skew negativo y ruido."""
  rng = np.random.default_rng(seed)
  kappa, theta, sigma_v, rho, v0 = true_params

  maturities = [0.15, 0.25, 0.50, 1.00, 1.50]
  moneyness_grid = [0.82, 0.88, 0.94, 0.97, 1.00, 1.03, 1.06, 1.12, 1.18]

  rows = []
  for T in maturities:
    for m in moneyness_grid:
      K = round(S0 * m, 2)
      clean_price = heston_call_price(S0, K, T, r, kappa, theta, sigma_v, rho, v0)
      clean_iv = implied_volatility_call(clean_price, S0, K, T, r)
      # Añadir micro-ruido bid-ask de mercado (~15 bps de volatilidad)
      noisy_iv = max(0.05, clean_iv + float(rng.normal(0.0, 0.0015)))
      rows.append({
          "maturity_T": T,
          "strike_K": K,
          "moneyness": m,
          "market_iv": noisy_iv,
      })
  return pd.DataFrame(rows)


def calibrate_heston_to_surface(
    market_df: pd.DataFrame,
    S0: float = 100.0,
    r: float = 0.045,
) -> dict:
  """Calibra (kappa, theta, sigma_v, rho, v0) mediante Trust-Region Reflective least_squares."""
  # Punto inicial razonable para opciones equity/index
  x0 = np.array([1.8, 0.04, 0.32, -0.55, 0.045])
  lower_bounds = np.array([0.2, 0.005, 0.05, -0.95, 0.005])
  upper_bounds = np.array([10.0, 0.40, 1.50, 0.20, 0.40])

  T_arr = market_df["maturity_T"].to_numpy()
  K_arr = market_df["strike_K"].to_numpy()
  mkt_iv_arr = market_df["market_iv"].to_numpy()

  def residuals(params: np.ndarray) -> np.ndarray:
    kappa, theta, sigma_v, rho, v0 = params
    errs = np.zeros(len(market_df))
    for idx in range(len(market_df)):
      model_p = heston_call_price(S0, K_arr[idx], T_arr[idx], r, kappa, theta, sigma_v, rho, v0)
      model_iv = implied_volatility_call(model_p, S0, K_arr[idx], T_arr[idx], r)
      errs[idx] = model_iv - mkt_iv_arr[idx]
    return errs

  res = least_squares(
      residuals,
      x0=x0,
      bounds=(lower_bounds, upper_bounds),
      method="trf",
      ftol=1e-5,
      xtol=1e-5,
      max_nfev=35,
  )

  kappa, theta, sigma_v, rho, v0 = [float(v) for v in res.x]
  feller_lhs = 2.0 * kappa * theta
  feller_rhs = sigma_v**2
  feller_satisfied = bool(feller_lhs > feller_rhs)

  # Evaluar superficie calibrada completa y griegas de 2.º orden
  eval_df = market_df.copy()
  model_ivs = []
  model_prices = []
  vannas = []
  volgas = []
  deltas = []

  for _, row in eval_df.iterrows():
    T_i = float(row["maturity_T"])
    K_i = float(row["strike_K"])
    p_i = heston_call_price(S0, K_i, T_i, r, kappa, theta, sigma_v, rho, v0)
    iv_i = implied_volatility_call(p_i, S0, K_i, T_i, r)
    greeks = compute_second_order_greeks(S0, K_i, T_i, r, iv_i)

    model_prices.append(p_i)
    model_ivs.append(iv_i)
    deltas.append(greeks["delta"])
    vannas.append(greeks["vanna"])
    volgas.append(greeks["volga"])

  eval_df["model_price"] = model_prices
  eval_df["model_iv"] = model_ivs
  eval_df["iv_error_bps"] = (eval_df["model_iv"] - eval_df["market_iv"]) * 10000.0
  eval_df["delta"] = deltas
  eval_df["vanna"] = vannas
  eval_df["volga"] = volgas

  rmse_iv_bps = float(np.sqrt(np.mean(eval_df["iv_error_bps"] ** 2)))

  return {
      "params": {
          "kappa": round(kappa, 4),
          "theta": round(theta, 4),
          "sigma_v": round(sigma_v, 4),
          "rho": round(rho, 4),
          "v0": round(v0, 4),
      },
      "rmse_iv_bps": round(rmse_iv_bps, 2),
      "feller_lhs": round(feller_lhs, 4),
      "feller_rhs": round(feller_rhs, 4),
      "feller_satisfied": feller_satisfied,
      "surface_df": eval_df,
  }


def simulate_heston_paths(
    S0: float,
    r: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    v0: float,
    T: float = 1.0,
    n_steps: int = 252,
    n_paths: int = 25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Simula trayectorias acopladas de precio y varianza estocástica (Full Truncation Euler)."""
  rng = np.random.default_rng(seed)
  dt = T / n_steps
  sqrt_dt = np.sqrt(dt)

  S = np.full((n_paths, n_steps + 1), S0, dtype=float)
  v = np.full((n_paths, n_steps + 1), v0, dtype=float)

  for t in range(n_steps):
    z1 = rng.standard_normal(n_paths)
    z2_indep = rng.standard_normal(n_paths)
    z2 = rho * z1 + np.sqrt(max(0.0, 1.0 - rho**2)) * z2_indep

    v_pos = np.maximum(v[:, t], 0.0)
    sqrt_v = np.sqrt(v_pos)

    S[:, t + 1] = S[:, t] * np.exp((r - 0.5 * v_pos) * dt + sqrt_v * sqrt_dt * z1)
    v[:, t + 1] = np.maximum(
        0.0,
        v[:, t] + kappa * (theta - v_pos) * dt + sigma_v * sqrt_v * sqrt_dt * z2,
    )

  time_grid = np.linspace(0.0, T, n_steps + 1)
  return time_grid, S, np.sqrt(v)
