# Self-contained Lean 4 + Mathlib v4.29.1 + InfraFormalization Docker toolchain
# Clones WolframInstitute/InfraFormalization at an exact pinned commit SHA so anyone
# can verify all 17 WolframGauge Lean 4 modules (2,167 declarations, 0 sorryAx) with:
#
#   docker build -f docker/Dockerfile.lean -t discrete-spacetime-lean:v1 .
#   docker run --rm --network none -v "$PWD:/workspace" discrete-spacetime-lean:v1 \
#     python3 /workspace/repro/reproduce.py --verify-lean

FROM python:3.12-slim

ARG LEAN_TOOLCHAIN=leanprover/lean4:v4.29.1
ARG INFRA_REPO=https://github.com/WolframInstitute/InfraFormalization.git
ARG INFRA_COMMIT=cb5a3e866cc5c7383dfcf98dabff1df4e22f4268

ENV DEBIAN_FRONTEND=noninteractive \
    ELAN_HOME=/opt/elan \
    XDG_CACHE_HOME=/tmp/lean-xdg-cache \
    LEAN_INFRA_DIR=/opt/infra-formalization/lean \
    LEAN_INVENTORY_PATH=/opt/infra-formalization/results/lean_inventory.tsv \
    PATH=/opt/elan/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl git ca-certificates xz-utils zstd procps \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

# Install elan and exact Lean 4.29.1 toolchain into /opt/elan
RUN curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
      | sh -s -- -y --default-toolchain "${LEAN_TOOLCHAIN}" --no-modify-path \
    && elan --version && lean --version && lake --version

# Fetch pinned InfraFormalization commit & prebuild Mathlib + InfraFormalization .olean cache
RUN git clone "${INFRA_REPO}" /opt/infra-formalization \
    && git -C /opt/infra-formalization checkout --detach "${INFRA_COMMIT}" \
    && rm -rf /opt/infra-formalization/.git

WORKDIR /opt/infra-formalization/lean
RUN lake update \
    && lake exe cache get \
    && lake build \
    && rm -rf /tmp/lean-xdg-cache /root/.cache/mathlib \
    && chmod -R a+rX /opt/elan /opt/infra-formalization

WORKDIR /workspace
CMD ["bash"]
