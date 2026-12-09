# Ours (gfx803 build from reviewed patches): as Schaka/rocm-gfx803's python-base, with uv from PyPI at a pinned
# version instead of `curl https://astral.sh/uv/install.sh | sh`. uv's own Python download list carries hashes.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV PIP_ROOT_USER_ACTION=ignore
ENV CMAKE_POLICY_VERSION_MINIMUM=3.5
RUN apt-get update && apt-get install -y --no-install-recommends \
        git python3 python3-dev python3-venv python3-pip curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ARG UV_VERSION
RUN pip3 install --no-cache-dir "uv==${UV_VERSION}" && uv python install 3.12
