---
venue: IROS
year: 2026
repo: itskalvik__sgp-tools
url: https://github.com/itskalvik/sgp-tools
commit: fdb09af
paper: "Schur-MI: Fast Mutual Information for Robotic Information Gathering"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_schur.py, docker/check_objectives.py, docker/fetch_data.sh, docker/constraints.txt, docker/criterion.txt
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: "synthetic (demo); downloaded: four NOAA NCEI elevation crops, 1 MB each, as stand-ins for the paper's undistributed maps"
demo: "upstream benchmarks/objectives.py class, Standard-MI against Schur-MI with and without precomputation, lazy greedy, on a small synthetic terrain, with a numpy check"
run_command: "docker build -t osrr/itskalvik__sgp-tools:demo . && docker run --init --rm --cpus=2 --memory=6g osrr/itskalvik__sgp-tools:demo"
result: partial
result_detail: "Substitute maps: 4 MI formulations equal to 1.2e-12 and same selections in 80 of 80 cells; Schur-MI (PC) fastest in 80 of 80, 2.4-3.2x (median 2.7x) over Standard-MI with the RBF kernel; 13x with an untrained attentive kernel at 5 placements (paper: up to 12.7x, trained); SMSE ranking of Fig. 2 not met on 1 of 4 maps"
fixes: "maps not distributed (public stand-ins); lazy greedy chosen in the driver, the benchmark's default list has plain greedy only; package versions pinned"
image_size: 3.41 GB
build_minutes: 3
work_minutes: 320
date: "2026-12-29"
---

## Summary

Schur-MI rewrites the mutual information (MI) between sensor placements and candidate locations so that the expensive
matrix inverse is computed once and reused ("PC", precomputation). We ran the repository's own benchmark class on four
public elevation maps, with the paper's sizes (5 to 100 placements, 500 candidates, RBF kernel, lazy greedy).

The central claim holds here. All four formulations give the same MI and choose the same locations, and Schur-MI with
precomputation was the fastest in every case, 2.4 to 3.2 times faster than Standard-MI. In Fig. 4 of the paper we read about 2 to 2.7.
The 12.7x of the abstract belongs to another experiment (Fig. 8, attentive neural kernel). We did not train that kernel; with its
initial weights the same timing gave 13.0x at 5 placements and 8.4x at 100.

The result is `partial` because one condition fixed in advance failed: on our Mississippi map the SMSE of MI placements
was worse than that of B- and D-optimality. The paper's own maps are not available, so its figures could not be repeated directly.

## Repository

- `sgptools/objectives.py`: `SLogMI` (Standard-MI) and `SchurMI`; `cache=True` is PC. `sgptools/methods.py`: `GreedyObjective`.
- `benchmarks/objectives.py`: the benchmark, 22 methods, default data `../datasets/mississippi.tif`, which is not in the repository.

## Steps

1. **Data.** No matching maps in the working tree, releases, the PyPI file list or the author's related public repositories
   (`uncertainty-guaranteed-ipp` has four other `.npy` maps). Four 0.5 x 0.5 degree crops of the public NOAA NCEI mosaic
   replace them (Mississippi coast, Nantucket, Virgin Islands, Wrangell). They include land and are not the paper's files.
2. **Criterion** (`docker/criterion.txt`) written before the first run and not changed.
3. **Driver.** `docker/run_schur.py` loads the upstream class and sets its method list. Objectives, optimizers, data sampling, GP fit,
   timer and metrics are the authors' code; the driver records the solutions and repeats MI and SMSE in plain numpy.
   The benchmark's default list has plain greedy only; Figs. 4 and 5 use lazy greedy, which the class accepts as `....lazy`.
4. **Runs.** A full pass over 20 sizes took 24-41 minutes per map. Ten repetitions on four maps would need about 20 hours, so all sizes have 1
   repetition and sizes 5, 50 and 100 have 3. Greedy is deterministic; repetitions only measure timing noise.
5. **Timing.** One thread per process, `--cpus=2`, the four methods run one after another within each size; another job was
   running, load 1.0-5.1. The objective runs eagerly, so there is no tracing time. The upstream timer leaves out the
   constructor, where the precomputation happens: 0.02-0.03 s, against 5 s or more for the shortest run.

## Result

Lazy greedy, RBF kernel, `optimize()` time in seconds, mean of 3 repetitions. Ratio = Standard / Schur (PC).

| Map | Placements | Standard | Standard (PC) | Schur | Schur (PC) | Ratio | Ratio over the 20 sizes: min / median / max |
|---|---|---|---|---|---|---|---|
| Mississippi | 5 | 14.3 | 8.2 | 16.8 | 5.3 | 2.71 | 2.37 / 2.63 / 2.99 |
| | 50 | 37.9 | 22.8 | 44.0 | 14.5 | 2.62 | |
| | 100 | 54.5 | 32.5 | 61.2 | 20.7 | 2.64 | |
| Nantucket | 5 | 14.4 | 8.2 | 16.8 | 5.3 | 2.71 | 2.50 / 2.64 / 2.88 |
| | 50 | 24.7 | 14.4 | 29.3 | 9.5 | 2.61 | |
| | 100 | 37.1 | 22.2 | 42.5 | 14.7 | 2.53 | |
| Virgin Islands | 5 | 14.1 | 8.3 | 16.3 | 5.1 | 2.75 | 2.50 / 2.66 / 2.75 |
| | 50 | 33.6 | 19.2 | 37.9 | 12.5 | 2.69 | |
| | 100 | 46.1 | 27.2 | 52.6 | 17.9 | 2.58 | |
| Wrangell | 5 | 14.2 | 7.9 | 16.4 | 5.1 | 2.78 | 2.37 / 2.67 / 3.17 |
| | 50 | 18.6 | 10.6 | 22.1 | 6.9 | 2.72 | |
| | 100 | 28.8 | 17.6 | 33.0 | 11.2 | 2.57 | |

SMSE as the repository computes it, mean over 20, 40, 60, 80 and 100 placements, and the value at 100:

| Map | MI, lazy | A-optimal | B-optimal | D-optimal | At 100: MI / A |
|---|---|---|---|---|---|
| Mississippi | **1.159** | 0.974 | 0.919 | 0.923 | 1.80 / 1.25 |
| Nantucket | 1.328 | 1.342 | 2.129 | 2.115 | 1.45 / 1.49 |
| Virgin Islands | 0.590 | 0.745 | 1.609 | 1.579 | 0.56 / 0.67 |
| Wrangell | 1.233 | 1.326 | 1.525 | 1.530 | 1.13 / 1.31 |

| Condition | Observed | |
|---|---|---|
| C1 four formulations and numpy equal (1e-6) | 1.2e-12 at most, 200 random sets | met |
| C2 same selection (95 % of cells), same MI (1e-4) | 80 of 80 cells, identical | met |
| C3a Schur (PC) fastest (95 %) | 80 of 80 | met |
| C3b ratio: median >= 1.7, maximum >= 2.0 | 2.66 and 3.17 | met |
| C3c order Schur (PC) < Standard (PC) < Standard < Schur (80 %) | 79 of 80 | met |
| C4 MI below B and D on every map | 3 of 4, not on Mississippi | **not met** |
| C4 MI not above A at 100, 3 of 4 maps | 3 of 4 | met |
| C5 lazy = plain greedy (1 %) | same SMSE at 20 and 60; 8 s against 106 s, 16 s against 325 s | met |

Not part of the criterion: attentive kernel with initial, **untrained** weights, 300 candidates, Nantucket stand-in, one run.
Standard / Schur (PC) in seconds: 239 / 18.4 (13.0x) at 5 placements, 427 / 42.3 (10.1x) at 50, 617 / 73.5 (8.4x) at 100.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/itskalvik__sgp-tools.git
cd itskalvik__sgp-tools
docker build -t osrr/itskalvik__sgp-tools:demo .
docker run --init --rm --cpus=2 --memory=6g osrr/itskalvik__sgp-tools:demo      # about 4 minutes, offline
bash docker/fetch_data.sh <data>
docker run --init --rm --cpus=2 --memory=6g -v <data>:/data:ro -v <out>:/out osrr/itskalvik__sgp-tools:demo \
  python /opt/sgp-tools/docker/run_schur.py grid --dataset /data/mississippi.tif --out /out
```
Other maps: `nantucket.tif`, `virgin_islands.tif`, `wrangell.tif`. SMSE table: `designs --sizes 20 40 60 80 100`.
C5: `naive --sizes 20 60`. Attentive timing: `attentive --sizes 5 50 100` (47 minutes). `<out>` must be writable by uid 1001.

## Limitations / notes

- The repository's `get_smse` divides the squared error by the predictive variance, not by the variance of the targets (the usual SMSE).
  It therefore rises when the model is too confident. On all four maps MI has a lower RMSE than B- and D-optimality at all five
  sizes, Mississippi included (0.33 against 0.76 at 100). We looked at RMSE after seeing the SMSE result, so it does not change C4.
- In Fig. 8 the paper's Standard-MI is I(A; V\A). We found no such objective in `objectives.py`; `SLogMI` computes I(A; V), the same
  quantity as Schur-MI. Our attentive timing uses `SLogMI`, and says nothing about the SMSE gap in Fig. 8.
- Not run: training of the attentive kernel, the continuous-space comparison (Figs. 6 and 7: CMA-ES, gradient descent,
  ContinuousSGP), Standard-MI with plain greedy (Fig. 3), and the field trial.
- 17 of the 20 sizes have a single timing. Absolute times are not comparable with the paper's machine; the values read from Fig. 4 are approximate.

## Reviewer note (2026-12-29)

Recomputed from the raw files with our own code. MI values match to 2e-13; a separately written greedy search picks the same 20 locations as Schur-MI on all four maps; speed ratios, 80/80, 80/80 and 79/80 confirmed. The SMSE means are those recorded by the upstream code; our own check took observations from the nearest training points (about 1.5 pixels off), so it confirms only that MI has a lower RMSE than B- and D-optimality at all five sizes on every map.

## Test of this branch (2026-12-30)

A second computer (Intel i7-11700KF, shared, 2 cores for the container), same commit, which is still the head of `main`.
The image was built from a fresh clone of this branch in 3 minutes, and the four stand-in maps were downloaded again.

**Demo.** The first run of the demo, with one timing per method, ended with FAIL: at 40 placements Schur-MI (PC) took 10.094 s and
Standard-MI (PC) 10.086 s, while other programs were running. Two more runs of the same version ended with PASS (Standard / Schur (PC) at 40
placements 3.64 and 3.46). After that we changed the demo to three interleaved timings per method, as `criterion.txt` describes
(mean over repetitions); the conditions are the same, and each one is now printed. This version ended with PASS twice (ratios 3.10, 3.27 and 3.03, then 3.25, 2.80 and 2.70
with `--memory=6g`, 8 minutes).
A timing condition can still fail on a busy machine.

**Speed on the four maps**, one timing, load 5 to 7 (up to 20 for a short time during Nantucket). Ratio Standard / Schur (PC):

| Map | 5 | 50 | 100 |
|---|---|---|---|
| Mississippi | 3.21 | 3.09 | 3.05 |
| Nantucket | 2.72 | 2.96 | 3.03 |
| Virgin Islands | 3.41 | 2.96 | 3.21 |
| Wrangell | 2.42 | 2.76 | 3.33 |

Same selection and the order Schur (PC) < Standard (PC) < Standard < Schur in 12 of 12 cells; MI equal to 1.4e-12.
In the figure files of the arXiv version (2602.12346) the curves of Fig. 4 give 1.97 to 2.67 (medians of the maps 2.45 to 2.56), and
Fig. 8 gives 12.7 at 5 placements and 5.8 at 100.

**SMSE.** All 16 mean values of the SMSE table above came out identical. C4 therefore fails again on the Mississippi stand-in. With the SMSE of
Rasmussen and Williams (squared error divided by the variance of the test targets), computed from the same predictions, MI has the lowest
mean on all four maps. We computed this after the result of C4 was known, so C4 stays "not met".

Mean over 20, 40, 60, 80 and 100 placements, squared error divided by the variance of the targets (greedy selection):

| Map | MI | A, released | B, released | D, released | random set, 20 draws | A, posterior | D, sign changed |
|---|---|---|---|---|---|---|---|
| Mississippi | 0.167 | 0.260 | 0.679 | 0.675 | 0.296 +- 0.045 | 0.167 | 0.146 |
| Nantucket | 0.492 | 0.588 | 0.813 | 0.814 | 0.567 +- 0.067 | 0.521 | 0.413 |
| Virgin Islands | 0.193 | 0.282 | 0.595 | 0.586 | 0.286 +- 0.090 | 0.208 | 0.125 |
| Wrangell | 0.765 | 0.802 | 0.926 | 0.937 | 0.790 +- 0.028 | 0.756 | 0.763 |

The last two columns are our own numpy versions: "A, posterior" minimises the trace of the covariance of all candidates given the
measurements, and "D, sign changed" maximises log det(K(X, X) + noise), which for placements among the candidates is the same as minimising the
log-determinant of that posterior covariance.

**What we saw in the objectives**
- `AOptimal` returns -tr K(X, X). With an RBF kernel this has the same value for every set (200 random sets of 20: no difference),
  so greedy selection returned the first 100 candidates of the random list on all four maps, and gradient descent did not move any placement.
- `BOptimal` and `DOptimal` with greedy selection put the first 20 placements in a part of the map with 18 to 22 % of its width and height.
- `DifferentiableObjective._objective` returns the reward, and `optimize_model` minimises it. Schur-MI fell from its start value on all four
  maps. With the loss negated it rose nearly to the value of lazy greedy (MI without the factor 1/2):

| Map | Placements | Start | As released | Loss negated | Lazy greedy | Outside the map, released |
|---|---|---|---|---|---|---|
| Mississippi | 20 | 54.3 | 5.0 | 55.7 | 55.8 | 18 |
| | 50 | 125.9 | 0.0 | 131.7 | 130.4 | 50 |
| Nantucket | 20 | 36.4 | 3.3 | 40.5 | 40.7 | 17 |
| | 50 | 92.9 | 4.3 | 98.0 | 98.8 | 47 |
| Virgin Islands | 20 | 92.1 | 0.0 | 96.1 | 96.4 | 20 |
| | 50 | 226.3 | 0.0 | 233.8 | 234.1 | 50 |
| Wrangell | 20 | 32.7 | 13.9 | 52.0 | 53.8 | 1 |
| | 50 | 92.4 | 15.7 | 127.4 | 131.6 | 20 |

  These are values before the library moves the placements to the nearest candidates. One start per case.
- I(A; V\A), the Standard-MI of the paper, was maximised with our own numpy greedy search. It selects the same locations as `SchurMI` for the
  first 8 to 13 placements and 69 to 77 of the same 100. The value of I(A; V\A) reached by `SchurMI` is at most 0.3 % lower up to 40 placements, and 1.5 to 5.5 % lower at 100.
- `--distance_budget` in `benchmarks/objectives.py` stops with `UnboundLocalError` (`fname += '_B'` instead of `self.fname`).

`docker/check_objectives.py` repeats the checks of `DifferentiableObjective` and of A-, B- and D-optimality on a synthetic terrain (or on a given map) in less than 3 minutes.
Not repeated here: the attentive kernel, plain greedy (C5), and the other 17 sizes.
