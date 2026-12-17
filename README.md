# nuclide-decay-ml

**MSimulates radioactive decay chains using matrix math and predicts the half-lives of superheavy elements with machine learning.
## Overview
Radioactive decay is surprisingly hard to simulate on a computer. Some elements vanish in fractions of a second, while others stick around for billions of years—which tends to break standard math solvers.
I built a small Python project (nuclide-decay-ml) to tackle this from two angles:
• A fast decay simulator using matrix math so it can jump straight to any point in time without losing accuracy.
• A machine learning model trained on nuclear physics data to predict the half-lives of superheavy elements it has never seen before.

## Results
![Decay Chain Evolution](assets/decay_chain.png)
![Superheavy Half-Life Extrapolation](assets/nuclide_chart_predictions.png)

## Quickstart
    pip install -e ".[dev]"
    pytest -v
