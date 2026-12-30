# CPU replication image for SGP-Tools (Schur-MI benchmark, IROS 2026).
#
#   docker build -t osrr/itskalvik__sgp-tools:demo .
#   docker run --init --rm --cpus=2 --memory=6g osrr/itskalvik__sgp-tools:demo
#
# The default command compares Standard-MI and Schur-MI, each with and without
# precomputation, on a small synthetic terrain (offline) and prints each criterion, then PASS or FAIL.
# See docker/run_schur.py --help for the runs on real elevation data, and docker/check_objectives.py.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl CUDA_VISIBLE_DEVICES=-1 \
    TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

WORKDIR /opt/sgp-tools
# docker/constraints.txt: the versions that pip resolved on 2026-12-27 (python 3.11)
COPY requirements.txt docker/constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt
COPY . .
RUN pip install --no-deps . && useradd -m -u 1001 demo
USER demo
WORKDIR /home/demo
CMD ["python", "/opt/sgp-tools/docker/run_schur.py", "demo"]
