# The prebuilt confidential-sglang router wheel (sglang_router), shared by both
# the engine and the router image. The compile of this wheel is the single most
# expensive step of either image build (~13 min of Rust), yet it depends only
# on sgl-model-gateway/ (and this file, canonicalize_wheel.py, the pinned rust
# base, the Debian snapshot and the maturin pin) - never on python/. So it is
# built once, by the images workflow's `base` job, which hashes these inputs
# (confidential/ci/image_inputs.py inputs-hash --inputs router-wheel-inputs.txt),
# gates reuse on that content hash, and publishes the image
# (ghcr.io/confidential-dot-ai/confidential-sglang/router-wheel) pinned by digest
# and tagged sha-<first 12 hex of the content hash>; it is reused by digest, so a
# change that touches only python/ never rebuilds it.
#
# Build context: the repository root (router-wheel.Dockerfile.dockerignore keeps
# only sgl-model-gateway/ and confidential/router/canonicalize_wheel.py).
# The final image is `scratch` holding just /out/sglang_router-*.whl; the engine
# and router Dockerfiles bind-mount /out from it. Every input is pinned, and the
# wheel's entries are sorted (canonicalize_wheel.py) with epoch timestamps
# (SOURCE_DATE_EPOCH), so two clean builds give the same wheel bytes.

FROM docker.io/library/rust@sha256:3914072ca0c3b8aad871db9169a651ccfce30cf58303e5d6f2db16d1d8a7e58f AS build
ARG DEBIAN_SNAPSHOT=20261104T000000Z
ARG SOURCE_DATE_EPOCH
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CARGO_NET_RETRY=10
# Rust 1.90.0 on Debian 12, as sgl-model-gateway/rust-toolchain.toml asks.
RUN test -n "${SOURCE_DATE_EPOCH}" \
    && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/%s bookworm main\ndeb [check-valid-until=no] http://snapshot.debian.org/archive/debian-security/%s bookworm-security main\n' \
        "${DEBIAN_SNAPSHOT}" "${DEBIAN_SNAPSHOT}" > /etc/apt/sources.list \
    && rm -f /etc/apt/sources.list.d/* \
    && apt-get -o Acquire::Retries=5 update \
    && apt-get install -y --no-install-recommends \
        python3 python3-venv clang protobuf-compiler libprotobuf-dev \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/build \
    && printf 'maturin==1.9.6 --hash=sha256:%s\n' \
        0246202377c49449315305209f45c8ecef6e2d6bd27a04b5b6f1ab3e4ea47238 > /tmp/maturin.lock \
    && /opt/build/bin/pip install --require-hashes --only-binary=:all: -r /tmp/maturin.lock
WORKDIR /src
COPY sgl-model-gateway /src/sgl-model-gateway
COPY confidential/router/canonicalize_wheel.py /inputs/canonicalize_wheel.py
ENV RUSTFLAGS="--remap-path-prefix=/src=/usr/src/sglang --remap-path-prefix=/usr/local/cargo/registry=/usr/src/cargo-registry"
RUN test -f sgl-model-gateway/Cargo.lock \
    && /opt/build/bin/maturin build --locked --release --features vendored-openssl \
        --manifest-path sgl-model-gateway/bindings/python/Cargo.toml --out /out \
    && /opt/build/bin/python3 /inputs/canonicalize_wheel.py /out/*.whl \
    && ls /out/sglang_router-*.whl

# Only the wheel: the engine and router Dockerfiles bind-mount /out from here.
FROM scratch
COPY --from=build /out /out
