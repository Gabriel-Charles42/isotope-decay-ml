# nuclide-decay-ml

**Matrix Exponential Solver for Stiff Bateman Decay Chains & Out-of-Sample Nuclear Half-Life Predictor**

## Overview
Radioactive decay chains span over 20 orders of magnitude ($10^{-6}\text{ s}$ to $10^{17}\text{ s}$), making standard explicit ODE solvers (like RK45) numerically stiff. This repository implements:
1. **Padé Matrix Exponential Solver (BatemanSolver):** Solves $\frac{d\mathbf{N}}{dt} = \mathbf{A}\mathbf{N}$ directly at arbitrary time horizons with machine-precision mass conservation.
2. **Physics-Informed Half-Life Predictor (LightGBM):** Engineers nuclear shell-closure ("magic numbers"), nucleon pairing parity, and Coulomb scaling terms, validated on strict atomic-number extrapolation ($Z \le 92 \rightarrow Z > 92$) with an out-of-sample MAE of **6.69 orders of magnitude**.

## Results
![Decay Chain Evolution](assets/decay_chain.png)
![Superheavy Half-Life Extrapolation](assets/nuclide_chart_predictions.png)

## Quickstart
    pip install -e ".[dev]"
    pytest -v
