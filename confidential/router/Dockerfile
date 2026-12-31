# The SGLang router (sgl-model-gateway) of this checkout, built into a small
# Python image: no CUDA, no engine. Build context: the repository root
# (Dockerfile.dockerignore keeps only sgl-model-gateway/ and this directory).
#
#   docker buildx build -f confidential/router/Dockerfile \
#     --build-arg SOURCE_REVISION=$(git rev-parse HEAD) \
#     --build-arg SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) \
#     --output type=oci,dest=router.tar,rewrite-timestamp=true .
#
# Every input is pinned: both base images by digest, Debian packages by a
# snapshot.debian.org timestamp per stage, Rust crates by
# sgl-model-gateway/Cargo.lock (--locked), maturin by version and hash, Python
# wheels by SHA-256 (requirements.lock). SOURCE_DATE_EPOCH (the commit time)
# sets the router's build time; the wheel's entries are sorted
# (canonicalize_wheel.py), and no bytecode is written, so two clean builds give
# the same image digest.
#
# The router-wheel stage is also the engine image's router
# (confidential/engine/Dockerfile copies it verbatim): the DeepSeek-V4.1
# launcher runs the router inside the pair pod.

FROM docker.io/library/rust@sha256:e90e846de4124376164ddfbaab4b0774c7bdeef5e738866295e5a90a34a307a2 AS router-wheel
ARG DEBIAN_SNAPSHOT=20261104T000000Z
ARG SOURCE_DATE_EPOCH
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CARGO_NET_RETRY=10
# Rust 1.92.0 on Debian 12, as sgl-model-gateway/rust-toolchain.toml asks
# (dynamo-tokenizers needs 1.91+).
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
# pcre2-sys (fastokens' regex pre-tokenizer) links a system libpcre2-8 when
# pkg-config finds one; build its bundled, crate-pinned PCRE2 10.46 instead.
ENV PCRE2_SYS_STATIC=1
RUN test -f sgl-model-gateway/Cargo.lock \
    && /opt/build/bin/maturin build --locked --release --features vendored-openssl \
        --manifest-path sgl-model-gateway/bindings/python/Cargo.toml --out /out \
    && /opt/build/bin/python3 /inputs/canonicalize_wheel.py /out/*.whl \
    && ls /out/sglang_router-*.whl

# DeepSeek-V4.1-Flash-1214's chat tokenizer files, for the router's
# --input-ids-tokenizer-dir. Pinned by sha256 to the 1214 model at revision
# 8108c1f477ea07125394e8be834696f6f9b13cfe: config.json and tokenizer_config.json
# are the files the production pair's model gate pins (--expected-file), and
# tokenizer.json is the volume's copy (.model-lock-local-manifest.json). ADD
# fails the build when a download does not match its checksum.
FROM docker.io/library/python@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337 AS dsv41-1214-tokenizer
ADD --checksum=sha256:c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b \
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/8108c1f477ea07125394e8be834696f6f9b13cfe/tokenizer.json /tok/tokenizer.json
ADD --checksum=sha256:6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547 \
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/8108c1f477ea07125394e8be834696f6f9b13cfe/tokenizer_config.json /tok/tokenizer_config.json
ADD --checksum=sha256:8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879 \
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/8108c1f477ea07125394e8be834696f6f9b13cfe/config.json /tok/config.json
# ADD writes downloads 0600; COPY --chmod would also apply to the directory.
RUN chmod 0755 /tok && chmod 0444 /tok/*

FROM docker.io/library/python@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337
ARG SOURCE_REVISION
ARG SOURCE_DATE_EPOCH
LABEL org.opencontainers.image.title="confidential-sglang router"
LABEL org.opencontainers.image.source="https://github.com/confidential-dot-ai/confidential-sglang"
LABEL org.opencontainers.image.revision="${SOURCE_REVISION}"
LABEL org.opencontainers.image.version="sha-${SOURCE_REVISION}"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.base.name="docker.io/library/python"
LABEL org.opencontainers.image.base.digest="sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337"
LABEL ai.confidential.build.source-date-epoch="${SOURCE_DATE_EPOCH}"
ENV CI_DIAGNOSTIC_SOURCE_REVISION=${SOURCE_REVISION} \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp
# The base image's Debian packages, upgraded from one snapshot.debian.org
# timestamp (bookworm and bookworm-security); its own apt sources are not read.
# An upgrade with no package lists succeeds, so the build checks the versions
# it must deliver.
ARG RUNTIME_DEBIAN_SNAPSHOT=20261201T000000Z
RUN printf 'deb http://snapshot.debian.org/archive/debian/%s bookworm main\ndeb http://snapshot.debian.org/archive/debian-security/%s bookworm-security main\n' \
        "${RUNTIME_DEBIAN_SNAPSHOT}" "${RUNTIME_DEBIAN_SNAPSHOT}" > /tmp/snapshot.list \
    && apt-get -o Dir::Etc::SourceList=/tmp/snapshot.list -o Dir::Etc::SourceParts=/dev/null \
        -o Acquire::Check-Valid-Until=false -o Acquire::Retries=5 -o APT::Update::Error-Mode=any update \
    && DEBIAN_FRONTEND=noninteractive apt-get -o Dir::Etc::SourceList=/tmp/snapshot.list \
        -o Dir::Etc::SourceParts=/dev/null upgrade -y --no-install-recommends \
    && for floor in apt=2.6.2 libapt-pkg6.0=2.6.2 libpam0g=1.5.2-6+deb12u3 libpam-modules=1.5.2-6+deb12u3 \
            libpam-modules-bin=1.5.2-6+deb12u3 libpam-runtime=1.5.2-6+deb12u3 zlib1g=1:1.2.13.dfsg-1+deb12u1; do \
        dpkg --compare-versions "$(dpkg-query -W -f='${Version}' "${floor%%=*}")" ge "${floor#*=}" \
            || { echo "${floor%%=*} is older than ${floor#*=}" >&2; exit 1; }; \
    done \
    && rm -rf /tmp/snapshot.list /var/lib/apt/lists/* /var/cache/apt/*.bin /var/cache/apt/archives/*.deb \
        /var/log/apt /var/log/dpkg.log /var/log/alternatives.log /var/cache/ldconfig/aux-cache
# No pip cache: with one, pip writes its self-check state with the wall-clock
# time under /root/.cache/pip. No bytecode: a .pyc records the mtime of its
# source at import time, which is the install time.
RUN --mount=type=bind,source=confidential/router/requirements.lock,target=/inputs/requirements.lock,readonly \
    --mount=type=bind,from=router-wheel,source=/out,target=/router-wheels,readonly \
    python3 -m pip install --no-cache-dir --disable-pip-version-check --no-compile \
        --require-hashes -r /inputs/requirements.lock \
    && python3 -m pip install --no-cache-dir --disable-pip-version-check --no-compile --no-deps \
        /router-wheels/sglang_router-*.whl \
    && python3 -B -c 'import sglang_router.sglang_router_rs, sglang_router.launch_router'
COPY --chmod=0555 confidential/router/private_router.py /usr/local/bin/ci-sglang-router
# Files 0444 root in a 0755 directory: readable by the router's uid.
COPY --from=dsv41-1214-tokenizer /tok/ /opt/tokenizer/deepseek-v4.1-flash-1214/
USER 1001:1001
# The router's uid can read them (an unreadable file fails the build here).
RUN python3 -c 'import pathlib; [p.read_bytes() for p in sorted(pathlib.Path("/opt/tokenizer/deepseek-v4.1-flash-1214").iterdir())]'
EXPOSE 30000 29000
# The chart runs `python3 /usr/local/bin/ci-sglang-router ARGS`; the launcher
# runs `python3 -m sglang_router.launch_router ARGS --log-level warn` and
# keeps its output private (README.md).
ENTRYPOINT ["python3", "/usr/local/bin/ci-sglang-router"]
