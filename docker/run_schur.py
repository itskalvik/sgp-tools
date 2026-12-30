"""Driver for benchmarks/objectives.py (Schur-MI against Standard-MI).

The benchmark class, the objectives and the optimizers are the authors' code. This file selects the
methods and sizes, records the solutions and checks MI and SMSE with plain numpy.
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
MI4 = ["SLogMI", "SLogMI.cache", "SchurMI", "SchurMI.cache"]
LAZY = [f"GreedyObjective.{m}.lazy" for m in MI4]
DESIGN = ["GreedyObjective.SchurMI.cache.lazy"] + [f"GreedyObjective.{m}" for m in ("AOptimal", "BOptimal", "DOptimal")]
NAIVE = ["GreedyObjective.SchurMI.cache.lazy", "GreedyObjective.SchurMI.cache"]


def load_benchmark():
    spec = importlib.util.spec_from_file_location("schur_bench", ROOT / "benchmarks" / "objectives.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rbf(a, b, var, ls):
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return var * np.exp(-0.5 * d2 / ls ** 2)


def numpy_mi(x, v, var, ls, noise, jitter=1e-6):
    s = noise + jitter
    j = np.vstack([v, x])

    def logdet(k):
        return 2.0 * np.log(np.diag(np.linalg.cholesky(k + s * np.eye(len(k))))).sum()
    return logdet(rbf(v, v, var, ls)) + logdet(rbf(x, x, var, ls)) - logdet(rbf(j, j, var, ls))


def numpy_smse(x, y, xt, yt, var, ls, noise):
    k = rbf(x, x, var, ls) + noise * np.eye(len(x))
    ks = rbf(xt, x, var, ls)
    mean = ks @ np.linalg.solve(k, y)
    pvar = var - np.einsum("ij,ji->i", ks, np.linalg.solve(k, ks.T))
    return float(np.mean((mean - yt)[:, 0] ** 2 / pvar))


def make_benchmark(mod, dataset, sizes, mc, methods, out):
    """Upstream IPPBenchmark plus recording of solution, constructor time and number of evaluations."""
    original = mod.get_method
    state = {}

    def get_method(name):
        cls = original(name)

        def build(*args, **kwargs):
            t0 = time.perf_counter()
            model = cls(*args, **kwargs)
            state["init"] = time.perf_counter() - t0
            state["evals"] = 0
            inner = model._objective

            def counted(idx):
                state["evals"] += 1
                return inner(idx)
            model._objective = counted
            return model
        return build

    class Recorder(mod.IPPBenchmark):
        records = []

        def evaluate(self, solution, num_waypoints, method, ok, ipp_time, param_time):
            super().evaluate(solution, num_waypoints, method, ok, ipp_time, param_time)
            res = self.results[num_waypoints][method]
            kern, noise = self.kernel_opt, float(self.noise_variance_opt)
            var, ls = float(kern.variance.numpy()), float(kern.lengthscales.numpy())
            sol = np.asarray(solution).reshape(-1, 2)
            xs, ys = self.dataset.get_sensor_data(solution[0], continuous_sening=False, max_samples=1500)
            self.records.append({
                "n": num_waypoints, "method": method, "rep": len(res["IPPTime"]) - 1,
                "time": ipp_time, "init_time": state["init"], "evals": state["evals"],
                "load1": os.getloadavg()[0], "SMSE": res["SMSE"][-1], "MI_test": res["MI"][-1],
                "MI_candidates_numpy": numpy_mi(sol, self.dataset.candidates, var, ls, noise),
                "SMSE_numpy": numpy_smse(xs, ys, self.dataset.X_test, self.dataset.y_test, var, ls, noise),
                "solution": sol.tolist()})
            out.write_text(json.dumps({
                "dataset": str(dataset), "variance": var, "lengthscale": ls, "noise": noise,
                "gp_seconds": self.gp_time, "threads": tf.config.threading.get_intra_op_parallelism_threads(),
                "records": self.records}))

    mod.get_method = get_method
    mod.methods = methods  # the upstream loop reads this module-level name
    bench = Recorder(str(dataset), mc, 1, 350, 2, sizes, methods, False)
    data = bench.dataset
    np.savez_compressed(out.with_suffix(".npz"), candidates=data.candidates, X_train=data.X_train,
                        y_train=data.y_train, X_test=data.X_test, y_test=data.y_test)
    return bench


def check_equal(mod, bench, sets=50):
    """Four formulations against each other and against numpy on random placement sets."""
    kern, noise = bench.kernel_opt, float(bench.noise_variance_opt)
    var, ls = float(kern.variance.numpy()), float(kern.lengthscales.numpy())
    cand = bench.dataset.candidates
    objs = [mod.get_objective(m.split(".")[0])(cand, kern, bench.noise_variance_opt, cache=m.endswith("cache")) for m in MI4]
    rng = np.random.default_rng(7)
    low, high = cand.min(0), cand.max(0)
    rows = []
    for i in range(sets):
        n = 5 * (i % 20 + 1)
        # even sets: candidate locations (as in greedy); odd sets: free positions
        x = cand[rng.choice(len(cand), n, replace=False)] if i % 2 == 0 else rng.uniform(low, high, (n, 2))
        vals = [float(o(tf.constant(x)).numpy()) for o in objs] + [numpy_mi(x, cand, var, ls, noise)]
        rows.append([n] + vals)
    v = np.array(rows)[:, 1:]
    worst = float((np.ptp(v, axis=1) / np.abs(v[:, -1])).max())
    return worst, rows


def summary(records, worst):
    """Print the times and each criterion (docker/criterion.txt: C1, C2 and C3a). True if all three hold."""
    identical, fastest = True, True
    for n in sorted({r["n"] for r in records}):
        cell = {m: [r for r in records if r["n"] == n and r["method"] == m] for m in LAZY}
        t = [np.mean([r["time"] for r in cell[m]]) for m in LAZY]
        same = all(r["solution"] == cell[LAZY[0]][0]["solution"] for m in LAZY for r in cell[m])
        identical &= same
        fastest &= int(np.argmin(t)) == 3
        print(f"[demo] {n:3d} placements: Standard {t[0]:.2f} s, Standard PC {t[1]:.2f} s, Schur {t[2]:.2f} s, "
              f"Schur PC {t[3]:.2f} s, Standard / Schur PC {t[0] / t[3]:.2f}, same selection: {same}", flush=True)
    checks = [("C1  the four formulations and numpy give the same MI (1e-6)", worst <= 1e-6),
              ("C2  the four formulations select the same locations", identical),
              ("C3a Schur-MI (PC) has the shortest mean time at every size", fastest)]
    for text, met in checks:
        print(f"[demo] {text}: {'met' if met else 'NOT MET'}")
    print(f"[demo] machine load: {min(r['load1'] for r in records):.1f} to {max(r['load1'] for r in records):.1f}")
    return all(met for _, met in checks)


def attentive(mod, dataset, sizes, mc, out):
    """Time only: the attentive kernel with its initial, untrained weights, 300 candidates."""
    data = mod.Dataset(str(dataset), num_candidates=300)
    kern = mod.get_kernel("Attentive")()
    rows = []
    for rep in range(mc):
        for n in sizes:
            for name, cache in (("SLogMI", False), ("SLogMI", True), ("SchurMI", False), ("SchurMI", True)):
                model = mod.get_method("GreedyObjective")(n, data.candidates, kern, 0.1, objective=name, cache=cache)
                t0 = time.perf_counter()
                sol = model.optimize(optimizer="lazy")
                rows.append({"n": n, "rep": rep, "method": name + (".cache" if cache else ""),
                             "time": time.perf_counter() - t0, "load1": os.getloadavg()[0], "solution": sol.reshape(-1, 2).tolist()})
                print(rows[-1]["n"], rows[-1]["method"], round(rows[-1]["time"], 2), flush=True)
                out.write_text(json.dumps(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["demo", "grid", "designs", "naive", "attentive"])
    ap.add_argument("--dataset", type=Path, help="GeoTIFF or .npy map; synthetic terrain if omitted")
    ap.add_argument("--sizes", type=int, nargs="+")
    ap.add_argument("--mc", type=int, help="repetitions, methods interleaved (default: 3 for the demo, else 1)")
    ap.add_argument("--out", type=Path, default=Path(tempfile.mkdtemp()))
    args = ap.parse_args()
    args.mc = args.mc or (3 if args.mode == "demo" else 1)
    mod = load_benchmark()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    os.chdir(args.out)
    if args.dataset is None:
        args.dataset = args.out / "synthetic.npy"
        np.save(args.dataset, mod.prep_synthetic_dataset(shape=(300, 300), random_seed=1))
    out = args.out / f"{args.mode}_{args.dataset.stem}.json"
    if args.mode == "attentive":
        attentive(mod, args.dataset, args.sizes, args.mc, out)
        return 0
    methods = {"designs": DESIGN, "naive": NAIVE}.get(args.mode, LAZY)
    sizes = args.sizes or ([5, 20, 40] if args.mode == "demo" else list(range(5, 101, 5)))
    bench = make_benchmark(mod, args.dataset, sizes, args.mc, methods, out)
    worst = 0.0
    if methods is LAZY:
        worst, rows = check_equal(mod, bench)
        (args.out / f"equal_{args.dataset.stem}.json").write_text(json.dumps({"columns": ["n"] + MI4 + ["numpy"], "rows": rows}))
        print(f"[demo] largest relative difference of MI, 4 formulations and numpy, 50 sets: {worst:.2e}", flush=True)
    bench.run()
    if methods is LAZY:
        good = summary(bench.records, worst)
        print(f"[demo] RESULT: {'PASS' if good else 'FAIL'}")
        return 0 if good else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
