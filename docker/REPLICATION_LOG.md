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
replication_files: Dockerfile, docker/run_schur.py, docker/fetch_data.sh, docker/constraints.txt, docker/criterion.txt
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
