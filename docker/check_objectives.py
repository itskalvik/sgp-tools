"""Checks behind the remarks in docker/REPLICATION_LOG.md. The library is used as released.

1. DifferentiableObjective: value of Schur-MI before and after gradient descent, as released and with the loss negated.
2. A-, B- and D-optimality with greedy selection: which locations are chosen, and with which error.
Usage: check_objectives.py [map.tif or .npy]   (synthetic terrain if omitted)
"""
import os
import sys
import tempfile

import numpy as np
import tensorflow as tf
from run_schur import load_benchmark
from sgptools.utils.metrics import get_reconstruction, get_smse


def main():
    mod = load_benchmark()
    mod.methods = []
    path = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None
    os.chdir(tempfile.mkdtemp())
    if path is None:
        path = os.path.abspath("synthetic.npy")
        np.save(path, mod.prep_synthetic_dataset(shape=(300, 300), random_seed=1))
    bench = mod.IPPBenchmark(path, 1, 1, 350, 2, [20], [], False)
    data, kern, noise = bench.dataset, bench.kernel_opt, bench.noise_variance_opt
    cand, n = data.candidates, 20

    print(f"\n[check] 1. DifferentiableObjective, Schur-MI, {n} placements (MI should rise)")
    for text, sign in (("as released", 1.0), ("loss negated", -1.0)):
        model = mod.get_method("DifferentiableObjective")(n, cand, kern, noise, objective="SchurMI", X_init=cand[:n].copy())
        loss = model._objective
        model._objective = lambda loss=loss, sign=sign: sign * loss()
        start = float(model.objective(model.X_sol))
        model.optimize()
        x = model.X_sol.numpy()
        outside = int(((x < cand.min(0) - 1) | (x > cand.max(0) + 1)).any(1).sum())
        print(f"[check]    {text:12s}: MI {start:.2f} -> {float(model.objective(model.X_sol)):.2f}, placements outside the map: {outside}")

    print(f"[check] 2. greedy selection, {n} placements")
    rng = np.random.default_rng(0)
    trace = mod.get_objective("AOptimal")(cand, kern, noise)
    values = [float(trace(tf.constant(cand[rng.choice(len(cand), n, replace=False)]))) for _ in range(100)]
    print(f"[check]    AOptimal of 100 random sets: from {min(values):.6f} to {max(values):.6f}")
    for name, opt in (("SchurMI", "lazy"), ("AOptimal", "naive"), ("BOptimal", "naive"), ("DOptimal", "naive")):
        sol = mod.get_method("GreedyObjective")(n, cand, kern, noise, objective=name).optimize(optimizer=opt)[0]
        mean, var = get_reconstruction(data.get_sensor_data(sol, max_samples=1500), data.X_test, noise, kern)
        usual = float(np.mean((mean - data.y_test) ** 2) / np.var(data.y_test))
        width = np.round(np.ptp(sol, 0) / np.ptp(cand, 0), 2)
        print(f"[check]    {name:8s}: extent {width[0]:.2f} x {width[1]:.2f} of the map, first {n} candidates: "
              f"{np.allclose(sol, cand[:n])}, SMSE as in get_smse {get_smse(mean, data.y_test, var):.3f}, "
              f"divided by the variance of the targets {usual:.3f}", flush=True)


if __name__ == "__main__":
    main()
