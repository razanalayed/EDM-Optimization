"""Adapted from Person 3's desirability_benchmark.py.

Linked to the same prediction provider as the NSGA-II solver. Original
desirability bounds, weights, objective and differential evolution retained.
"""
import numpy as np
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize
from edm_optimization_linked import MODELS_READY, predict_all

def d_maximize(y: float, y_min: float, y_max: float, r: float = 1.0) -> float:
  """دالة رغبة للتعظيم (مثل MRR)."""
  if y <= y_min:
    return 0.0
  if y >= y_max:
    return 1.0
  return ((y - y_min) / (y_max - y_min)) ** r


def d_minimize(y: float, y_min: float, y_max: float, r: float = 1.0) -> float:
  """دالة رغبة للتصغير (مثل Sa و WL)."""
  if y >= y_max:
    return 0.0
  if y <= y_min:
    return 1.0
  return ((y_max - y) / (y_max - y_min)) ** r


class DesirabilityProblem(ElementwiseProblem):

  def __init__(self, bounds_y, weights=(1 / 3, 1 / 3, 1 / 3), r_vals=(1.0, 1.0, 1.0)):
    super().__init__(
        n_var=3,  # I, Ton, Toff
        n_obj=1,  # نصغّر (-D) لتعظيم Composite Desirability
        xl=np.array([3.0, 13.0, 10.0]),
        xu=np.array([14.0, 400.0, 150.0]),
    )
    self.bounds_y = bounds_y
    self.w1, self.w2, self.w3 = weights
    self.r1, self.r2, self.r3 = r_vals

  def _evaluate(self, x, out, *args, **kwargs):
    mrr, sa, wl = predict_all(x)

    d1 = d_maximize(mrr, *self.bounds_y["mrr"], r=self.r1)
    d2 = d_minimize(sa, *self.bounds_y["sa"], r=self.r2)
    d3 = d_minimize(wl, *self.bounds_y["wl"], r=self.r3)

    # Composite Desirability (هندسي مرجّح)
    eps = 1e-12
    d_comp = (
        (max(d1, eps) ** self.w1)
        * (max(d2, eps) ** self.w2)
        * (max(d3, eps) ** self.w3)
    )
    out["F"] = np.array([-d_comp], dtype=float)


def run_desirability(
    bounds_y,
    weights=(1 / 3, 1 / 3, 1 / 3),
    seed: int = 42,
):
  problem = DesirabilityProblem(bounds_y=bounds_y, weights=weights)
  algorithm = DE(pop_size=60)
  res = minimize(problem, algorithm, termination=("n_gen", 120), seed=seed, verbose=False)

  if res.X is None or res.F is None:
    raise RuntimeError("Desirability optimization found no solution.")
  x_best = np.asarray(res.X, dtype=float).reshape(3)
  d_best = float(-np.asarray(res.F).reshape(-1)[0])
  y_best = predict_all(x_best)
  return x_best, y_best, d_best


if __name__ == "__main__":
  if not MODELS_READY:
    print("بانتظار معادلات الشخص الثاني وضبط bounds_y (حدود MRR, Sa, WL).")
  else:
    bounds_y = {
        "mrr": (0.08, 37.33),
        "sa": (1.8, 12.7),
        "wl": (5.17, 33.5),
    }
    profiles = {
        "Balanced": (1 / 3, 1 / 3, 1 / 3),
        "Production": (0.7, 0.15, 0.15),
        "Quality": (0.1, 0.45, 0.45),
    }
    for name, w in profiles.items():
      x, (mrr, sa, wl), d = run_desirability(bounds_y=bounds_y, weights=w)
      print(
          f"{name:10s} | D={d:.3f} | I={x[0]:.2f}, Ton={x[1]:.1f}, Toff={x[2]:.1f} "
          f"-> MRR={mrr:.2f}, Sa={sa:.2f}, WL={wl:.2f}"
      )