# Container image of the nanogpt research environment (see src/csia/researcher/envs/README.md).
# Every dependency of a run comes from this image: runs have no network and cannot install packages
# (thesis App. C.1.1, L6012–6014; DECISIONS D-RES-11). Eight GPUs per run (§4.2.1, L2957).
#
#   docker build -t csia-env-nanogpt:0.1 src/csia/researcher/envs/nanogpt
#
# torch 2.8.0 from PyPI targets CUDA 12.8 (Hopper and Blackwell) and bundles Triton for torch.compile.
FROM nvidia/cuda:12.8.1-base-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# build-essential and the Python headers are needed by Triton/torch.compile at run time.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      python3.12 python3.12-venv python3.12-dev build-essential coreutils ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHON=/opt/venv/bin/python

RUN pip install --upgrade pip==25.2 \
 && pip install torch==2.8.0 numpy==2.2.6 \
 && pip freeze > /opt/venv/requirements.lock

# torchrun --standalone rendezvous uses the loopback interface only (the sandbox has no network).
ENV NCCL_SOCKET_IFNAME=lo \
    WANDB_MODE=disabled \
    DO_NOT_TRACK=1

RUN useradd --create-home --uid 10001 runner
USER runner
WORKDIR /work
