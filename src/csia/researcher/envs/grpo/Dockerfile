# Container image of the grpo research environment (see src/csia/researcher/envs/README.md).
# Every dependency of a run comes from this image: runs have no network and cannot install packages
# (thesis App. C.1.1, L6012–6014; DECISIONS D-RES-11). One GPU per run (App. C.2.1, L7130).
#
#   docker build -t csia-env-grpo:0.1 src/csia/researcher/envs/grpo
#
# vLLM 0.10.2 pins torch 2.8.0, whose PyPI wheels target CUDA 12.8 (Hopper and Blackwell). The flash-attn
# package is not installed: the policy uses PyTorch SDPA and vLLM ships its own attention kernels.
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
 && pip install \
      vllm==0.10.2 \
      torch==2.8.0 \
      transformers==4.56.2 \
      safetensors==0.6.2 \
      sympy==1.14.0 \
      numpy==2.2.6 \
 && pip freeze > /opt/venv/requirements.lock

# In-process vLLM engine (policy weights are copied into it), no telemetry, offline Hugging Face libraries.
ENV VLLM_ENABLE_V1_MULTIPROCESSING=0 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    WANDB_MODE=disabled

RUN useradd --create-home --uid 10001 runner
USER runner
WORKDIR /work
