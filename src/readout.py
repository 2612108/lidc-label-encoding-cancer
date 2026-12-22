"""Read-out functions of analyze.py, importable without running the analysis."""
import numpy as np
def sig(x): return 1 / (1 + np.exp(-x))
def sm(x): e = np.exp(x - x.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
RO = {"E1": lambda o: sig(o[:, 0]), "E2": lambda o: sig(o[:, 0]), "E4": lambda o: sig(o[:, 0]), "E7": lambda o: sig(o[:, 0]),
      "E3": lambda o: sm(o)[:, 2], "E3_pIM": lambda o: sm(o)[:, 1:].sum(1),
      "E5": lambda o: (sm(o) * np.arange(5)).sum(1) / 4, "E5_p45": lambda o: sm(o)[:, 3:].sum(1),
      "E6": lambda o: np.cumprod(sig(o), 1).sum(1) / 4, "E6_p45": lambda o: np.cumprod(sig(o), 1)[:, 2]}  
