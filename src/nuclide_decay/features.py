import numpy as np
import pandas as pd

MAGIC_PROTONS = np.array([2, 8, 20, 28, 50, 82, 114])
MAGIC_NEUTRONS = np.array([2, 8, 20, 28, 50, 82, 126, 184])

def engineer_nuclear_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    z, n = out["Z"].to_numpy(), out["N"].to_numpy()
    a = z + n
    out["A"] = a
    out["n_to_z"] = n / np.maximum(z, 1)
    out["pairing"] = (z % 2 == 0).astype(int) + (n % 2 == 0).astype(int) - 1
    out["dist_magic_z"] = np.min(np.abs(z[:, None] - MAGIC_PROTONS[None, :]), axis=1)
    out["dist_magic_n"] = np.min(np.abs(n[:, None] - MAGIC_NEUTRONS[None, :]), axis=1)
    out["coulomb"] = (z * (z - 1)) / np.maximum(np.power(a, 1 / 3), 1e-6)
    return out
