import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_laguerre
from scipy.stats import norm

# Cuadratura de Gauss-Laguerre de 48 nodos precalculada para valoración rápida vectorizada
_GL_NODES, _GL_WEIGHTS = roots_laguerre(48)
_GL_EXP_WEIGHTS = _GL_WEIGHTS * np.exp(_GL_NODES)


def heston_characteristic_function(
    u: np.ndarray,
    S0: float,
    T: float,
    r: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    v0: float,
) -> np.ndarray:
  """Función característica de Heston bajo formulación estable 'Little Heston Trap'."""
  u = np.asarray(u, dtype=np.complex128)
  x0 = np.log(S0)
  i = 1j

  xi = kappa - rho * sigma_v * i * u
  d = np.sqrt(xi**2 + (sigma_v**2) * (i * u + u**2))
  # Formulación Little Heston Trap: g = (xi - d) / (xi + d) evita saltos de rama
  g = (xi - d) / (xi + d + 1e-16)

  exp_dt = np.exp(-d * T)
  one_minus_g_exp = 1.0 - g * exp_dt
  one_minus_g = 1.0 - g

  C = (
      r * i * u * T
      + (kappa * theta / (sigma_v**2 + 1e-12))
      * ((xi - d) * T - 2.0 * np.log(one_minus_g_exp / one_minus_g))
  )
  D = ((xi - d) / (sigma_v**2 + 1e-12)) * ((1.0 - exp_dt) / one_minus_g_exp)

  return np.exp(C + D * v0 + i * u * x0)


def heston_call_price(
    S0: float,
    K: float,
    T: float,
    r: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    v0: float,
) -> float:
  """Valora una opción Europea Call mediante integración de Lewis/Carr-Madan sobre Gauss-Laguerre."""
  if T <= 1e-6:
    return max(0.0, S0 - K)

  u = _GL_NODES
  k_log = np.log(K)
  i = 1j

  # Probabilidad P1 (numeraire activo) y P2 (numeraire riesgo neutral)
  cf_p2 = heston_characteristic_function(u, S0, T, r, kappa, theta, sigma_v, rho, v0)
  cf_p1 = heston_characteristic_function(u - i, S0, T, r, kappa, theta, sigma_v, rho, v0)
  cf_norm = S0 * np.exp(r * T)

  integrand_p2 = np.real(np.exp(-i * u * k_log) * cf_p2 / (i * u + 1e-16))
  integrand_p1 = np.real(np.exp(-i * u * k_log) * (cf_p1 / cf_norm) / (i * u + 1e-16))

  P1 = 0.5 + (1.0 / np.pi) * np.sum(_GL_EXP_WEIGHTS * integrand_p1)
  P2 = 0.5 + (1.0 / np.pi) * np.sum(_GL_EXP_WEIGHTS * integrand_p2)

  P1 = float(np.clip(P1, 0.0, 1.0))
  P2 = float(np.clip(P2, 0.0, 1.0))

  price = S0 * P1 - K * np.exp(-r * T) * P2
  intrinsic = max(0.0, S0 - K * np.exp(-r * T))
  return float(max(intrinsic, price))


def black_scholes_call(S0: float, K: float, T: float, r: float, vol: float) -> float:
  if T <= 1e-6 or vol <= 1e-6:
    return max(0.0, S0 - K * np.exp(-r * T))
  sqrt_t = np.sqrt(T)
  d1 = (np.log(S0 / K) + (r + 0.5 * vol**2) * T) / (vol * sqrt_t)
  d2 = d1 - vol * sqrt_t
  return float(S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))


def implied_volatility_call(
    market_price: float, S0: float, K: float, T: float, r: float
) -> float:
  """Extrae la volatilidad implícita Black-Scholes mediante búsqueda de raíz de Brent."""
  intrinsic = max(0.0, S0 - K * np.exp(-r * T))
  if market_price <= intrinsic + 1e-7 or T <= 1e-6:
    return 0.05

  def obj(sigma: float) -> float:
    return black_scholes_call(S0, K, T, r, sigma) - market_price

  try:
    iv = brentq(obj, 1e-4, 4.0, xtol=1e-6, maxiter=100)
    return float(iv)
  except ValueError:
    return 0.20


def compute_second_order_greeks(
    S0: float, K: float, T: float, r: float, vol: float
) -> dict[str, float]:
  """Calcula Griegas de 1.º y 2.º orden: Delta, Gamma, Vega, Vanna y Volga."""
  sqrt_t = np.sqrt(max(T, 1e-5))
  vol = max(vol, 1e-4)
  d1 = (np.log(S0 / K) + (r + 0.5 * vol**2) * T) / (vol * sqrt_t)
  d2 = d1 - vol * sqrt_t
  pdf_d1 = float(norm.pdf(d1))

  delta = float(norm.cdf(d1))
  gamma = float(pdf_d1 / (S0 * vol * sqrt_t))
  vega = float(S0 * pdf_d1 * sqrt_t) / 100.0  # Por cambio de 1% en volatilidad
  # Vanna: d(Delta)/d(vol) = d(Vega)/d(S)
  vanna = float(-pdf_d1 * d2 / vol) / 100.0
  # Volga (Vomma): d^2(Price)/d(vol)^2
  volga = float((vega * 100.0) * d1 * d2 / vol) / 10000.0

  return {
      "delta": delta,
      "gamma": gamma,
      "vega_1pct": vega,
      "vanna": vanna,
      "volga": volga,
  }
