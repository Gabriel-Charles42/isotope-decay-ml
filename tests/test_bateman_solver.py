import numpy as np
from nuclide_decay.bateman_solver import BatemanSolver, DecayTransition

def test_mass_conservation_stiff_chain():
    transitions = [
        DecayTransition("Isotope_A", "Isotope_B", 10.0),
        DecayTransition("Isotope_B", "Isotope_C", 1e10),
    ]
    solver = BatemanSolver(transitions)
    for t in [1.0, 50.0, 1e5, 1e11]:
        res = solver.evolve({"Isotope_A": 1000.0}, time_sec=t)
        assert np.isclose(sum(res.values()), 1000.0, rtol=1e-11)
