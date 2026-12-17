from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.linalg import expm

@dataclass(frozen=True)
class DecayTransition:
    parent: str
    daughter: str
    half_life_sec: float
    branching_ratio: float = 1.0

class BatemanSolver:
    def __init__(self, transitions: list[DecayTransition]) -> None:
        self.nuclides = sorted({t.parent for t in transitions} | {t.daughter for t in transitions})
        self.idx_map = {name: i for i, name in enumerate(self.nuclides)}
        self.transition_matrix = self._build_matrix(transitions)

    def _build_matrix(self, transitions: list[DecayTransition]) -> sparse.csc_matrix:
        n = len(self.nuclides)
        rows, cols, data = [], [], []
        total_decay_rates = np.zeros(n, dtype=np.float64)

        for t in transitions:
            if t.half_life_sec <= 0 or np.isinf(t.half_life_sec):
                continue
            p_idx, d_idx = self.idx_map[t.parent], self.idx_map[t.daughter]
            lam = np.log(2.0) / t.half_life_sec
            rows.append(d_idx); cols.append(p_idx); data.append(lam * t.branching_ratio)
            total_decay_rates[p_idx] += lam * t.branching_ratio

        for i in range(n):
            if total_decay_rates[i] > 0:
                rows.append(i); cols.append(i); data.append(-total_decay_rates[i])

        return sparse.csc_matrix((data, (rows, cols)), shape=(n, n))

    def evolve(self, initial_counts: dict[str, float], time_sec: float) -> dict[str, float]:
        n0 = np.zeros(len(self.nuclides), dtype=np.float64)
        for name, count in initial_counts.items():
            if name in self.idx_map:
                n0[self.idx_map[name]] = count
        nt = np.maximum(expm(self.transition_matrix.toarray() * time_sec) @ n0, 0.0)
        return {name: float(nt[i]) for i, name in enumerate(self.nuclides)}
