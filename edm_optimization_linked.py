"""Adapted from Person 3's edm_optimization.py for Person 4 integration.

Only the prediction provider is linked to the validated shared model module.
NSGA-II objective, bounds, population, generations, seed and selection rules are retained.
"""
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize
from edm_models import predict_edm

MODELS_READY = True

def predict_all(x):
    v = tuple(float(p) for p in x)
    result = predict_edm(*v)
    y = tuple(float(result[k]) for k in ("MRR", "Sa", "WL"))
    if not all(np.isfinite(p) and p > 0 for p in y):
        raise ValueError("Prediction must be finite and positive")
    return y

def predict_mrr(x):
    return predict_all(x)[0]

def predict_sa(x):
    return predict_all(x)[1]

def predict_wl(x):
    return predict_all(x)[2]

class EDMOptimizationProblem(ElementwiseProblem):

  def __init__(self, fn_mrr=predict_mrr, fn_sa=predict_sa, fn_wl=predict_wl):
    super().__init__(
        n_var=3,
        n_obj=3,
        n_ieq_constr=3,
        xl=np.array([3.0, 13.0, 10.0]),
        xu=np.array([14.0, 400.0, 150.0]),
    )
    self.fn_mrr, self.fn_sa, self.fn_wl = fn_mrr, fn_sa, fn_wl

  def _evaluate(self, x, out, *args, **kwargs):
    if (self.fn_mrr, self.fn_sa, self.fn_wl) == (predict_mrr, predict_sa, predict_wl):
      mrr, sa, wl = predict_all(x)
    else:
      mrr = float(self.fn_mrr(x))
      sa = float(self.fn_sa(x))
      wl = float(self.fn_wl(x))
    out["F"] = np.array([-mrr, sa, wl], dtype=float)
    eps = 1e-6
    out["G"] = np.array([eps - mrr, eps - sa, eps - wl], dtype=float)


def run_nsga2(pop_size: int = 80, n_gen: int = 120, seed: int = 42):
  problem = EDMOptimizationProblem()
  res = minimize(
      problem,
      NSGA2(pop_size=pop_size),
      termination=("n_gen", n_gen),
      seed=seed,
      verbose=False,
  )
  if res.X is None or res.F is None:
    raise RuntimeError("NSGA-II found no feasible solutions.")
  X_pareto = np.atleast_2d(res.X)
  F_pareto = np.atleast_2d(res.F).copy()
  F_pareto[:, 0] = -F_pareto[:, 0]
  return X_pareto, F_pareto


def pick_representative_solutions(X_pareto: np.ndarray, F_pareto: np.ndarray):
  idx_prod = int(np.argmax(F_pareto[:, 0]))
  idx_qual = int(np.argmin(F_pareto[:, 1] + F_pareto[:, 2]))
  denom = np.ptp(F_pareto, axis=0) + 1e-9
  norm = (F_pareto - F_pareto.min(axis=0)) / denom
  idx_bal = int(np.argmin((1.0 - norm[:, 0]) + norm[:, 1] + norm[:, 2]))
  return {
      "Production": (X_pareto[idx_prod], F_pareto[idx_prod]),
      "Quality": (X_pareto[idx_qual], F_pareto[idx_qual]),
      "Balanced": (X_pareto[idx_bal], F_pareto[idx_bal]),
  }


if __name__ == "__main__":
  X_p, F_p = run_nsga2()
  for name, (x, f) in pick_representative_solutions(X_p, F_p).items():
    print(
        f"{name:10s} | I={x[0]:.2f}, Ton={x[1]:.1f}, Toff={x[2]:.1f} "
        f"-> MRR={f[0]:.2f}, Sa={f[1]:.2f}, WL={f[2]:.2f}"
    )