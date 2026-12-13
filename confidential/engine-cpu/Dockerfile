# The confidential-sglang CPU engine image: one image per main commit, for
# CPU-only Intel TDX confidential VMs (for example Qwen3.5-0.8B on Xeon AMX).
#
# Build context: the repository root (Dockerfile.dockerignore keeps only
# python/, recipes/qwen35-0.8b/ and confidential/). Build it with
# .github/workflows/images.yml, or locally:
#   docker buildx build -f confidential/engine-cpu/Dockerfile \
#     --build-arg SOURCE_REVISION=$(git rev-parse HEAD) \
#     --build-arg SOURCE_DATE_EPOCH=$(git show -s --format=%ct HEAD) \
#     --output type=oci,dest=engine-cpu.tar,rewrite-timestamp=true --provenance=false .
#
# Every input is pinned: base images by linux/amd64 digest, Ubuntu packages by
# one snapshot.ubuntu.com timestamp (Ubuntu 26.04 resolute, GCC 15), Python
# wheels by SHA-256 (requirements.lock). SGLang and sglang-kernel-cpu are built
# from this checkout's python/.
#
# uid 1001, HOME=/tmp, nothing writable under /opt, no ENTRYPOINT and no CMD:
# the chart (or `docker run --entrypoint`) names every command.

FROM ghcr.io/astral-sh/uv@sha256:265d074d08ed8080bc578087ca68a8e94611f9c7be671d40e18b3d3b1ad0dad4 AS uv
FROM docker.io/library/python@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337 AS certs

# Ubuntu 26.04 (resolute, linux/amd64): matches our ConfCloud guest OS and
# upstream SGLang's xeon.Dockerfile, and ships GCC 15 for sglang-kernel-cpu.
FROM docker.io/library/ubuntu@sha256:59ece4bf6b7ecc5850550e13c2703fd252715fa4b0108bddb402651f68274c4c AS base
ENV DEBIAN_FRONTEND=noninteractive
# Ubuntu packages from one snapshot.ubuntu.com timestamp, never the moving
# archive. Minimal ubuntu:26.04 has no ca-certificates yet; bind-mount the
# CA bundle from the digest-pinned certs stage so TLS peer verification stays
# enabled for every snapshot.ubuntu.com request alongside ubuntu-keyring.
RUN --mount=type=bind,from=certs,source=/etc/ssl/certs/ca-certificates.crt,target=/tmp/ca-certificates.crt,readonly \
    printf 'deb https://snapshot.ubuntu.com/ubuntu/20261206T000000Z %s main universe\n' \
        resolute resolute-updates resolute-security > /tmp/snapshot.list \
    && apt-get -o Dir::Etc::SourceList=/tmp/snapshot.list -o Dir::Etc::SourceParts=/dev/null \
        -o Acquire::Check-Valid-Until=false -o Acquire::https::CaInfo=/tmp/ca-certificates.crt update \
    && apt-get -o Dir::Etc::SourceList=/tmp/snapshot.list -o Dir::Etc::SourceParts=/dev/null \
        -o Acquire::Check-Valid-Until=false -o Acquire::https::CaInfo=/tmp/ca-certificates.crt \
        upgrade -y --no-install-recommends \
    && apt-get -o Dir::Etc::SourceList=/tmp/snapshot.list -o Dir::Etc::SourceParts=/dev/null \
        -o Acquire::Check-Valid-Until=false -o Acquire::https::CaInfo=/tmp/ca-certificates.crt \
        install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git ninja-build procps \
        libssl-dev libnuma-dev numactl libgoogle-perftools-dev libtbb-dev \
    && rm -rf /tmp/snapshot.list /var/lib/apt/lists/* /var/cache/apt/*.bin /var/cache/apt/archives/*.deb \
        /var/log/apt /var/log/dpkg.log /var/log/alternatives.log /var/cache/ldconfig/aux-cache \
        /var/cache/fontconfig

# uv installs at build time only: every RUN that calls it bind-mounts it.
# No bytecode from installs: a .pyc records its source's mtime, and the runtime
# user cannot write the root-owned environment.
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/sglang-cpu \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=0 \
    UV_NO_CACHE=1 \
    PYTHONDONTWRITEBYTECODE=1
ENV PATH=/opt/sglang-cpu/bin:${PATH}

# Install Python 3.12 (exact build pinned inside the pinned uv binary) and the
# hash-locked CPU environment.
RUN --mount=type=bind,source=confidential/engine-cpu/requirements.lock,target=/inputs/requirements.lock,readonly \
    --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv,readonly \
    uv python install 3.12 --managed-python \
    && uv venv --python 3.12 --managed-python /opt/sglang-cpu \
    && uv pip install --no-deps --require-hashes -r /inputs/requirements.lock \
    && rm -rf /root/.cache /tmp/* \
    && find /opt/python /opt/sglang-cpu -name __pycache__ -prune -exec rm -rf {} + \
    && chmod -R go-w /opt/python /opt/sglang-cpu \
    && find /opt/python /opt/sglang-cpu -xdev -exec touch -h -d @0 {} +

FROM base
ARG SOURCE_REVISION
ARG SOURCE_DATE_EPOCH

# Build sglang-kernel-cpu from this checkout's python/sglang/kernels/aot with
# deterministic compiler paths and timestamps.
RUN --mount=type=bind,source=python/sglang/kernels/aot,target=/src/aot,readonly \
    --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv,readonly \
    test -n "${SOURCE_DATE_EPOCH}" \
    && cp -a /src/aot /tmp/aot \
    && cd /tmp/aot \
    && cp pyproject_cpu.toml pyproject.toml \
    && CFLAGS="-ffile-prefix-map=/tmp/aot=/usr/src/sglang-aot" \
       CXXFLAGS="-ffile-prefix-map=/tmp/aot=/usr/src/sglang-aot" \
       LDFLAGS="-Wl,--build-id=sha1" \
       SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH}" \
       uv pip install --no-build-isolation --no-deps . \
    && dist=$(echo /opt/sglang-cpu/lib/python3.12/site-packages/sglang_kernel_cpu-*.dist-info) \
    && rm -f "$dist/uv_cache.json" "$dist/direct_url.json" \
    && sed -i '/\/uv_cache\.json,\|\/direct_url\.json,/d' "$dist/RECORD" \
    && so=$(echo /opt/sglang-cpu/lib/python3.12/site-packages/sgl_kernel/common_ops*.so) \
    && test -f "$so" \
    && (! grep -qw avx512f /proc/cpuinfo || python3 -I -B -c "import torch, sgl_kernel; assert hasattr(torch.ops.sgl_kernel, 'convert_weight_packed')") \
    && rm -rf /tmp/aot /root/.cache \
    && find /opt/sglang-cpu/lib/python3.12/site-packages/sgl_kernel "$dist" -name __pycache__ -prune -exec rm -rf {} + \
    && chmod -R go-w /opt/sglang-cpu/lib/python3.12/site-packages/sgl_kernel "$dist" \
    && find /opt/sglang-cpu/lib/python3.12/site-packages/sgl_kernel "$dist" -xdev -exec touch -h -d @0 {} +

# This checkout's SGLang, editable at /opt/sglang/python, hardened identically
# to confidential/engine/Dockerfile.
WORKDIR /opt/sglang
COPY python /opt/sglang/python
RUN --mount=type=bind,source=confidential/helpers,target=/run-src/helpers,readonly \
    --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv,readonly \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.5.24.dev0 SGLANG_BUILD_RUST_EXTS=none \
        uv pip install --no-deps --no-build-isolation -e /opt/sglang/python \
    && dist=$(echo /opt/sglang-cpu/lib/python3.12/site-packages/sglang-*.dist-info) \
    && rm -f "$dist/uv_cache.json" \
    && sed -i '/^sglang-[^/]*\.dist-info\/uv_cache\.json,/d' "$dist/RECORD" \
    && ! grep -q uv_cache "$dist/RECORD" \
    && python3 -I -B /run-src/helpers/harden_http.py --root /opt/sglang/python/sglang --variant pd \
    && python3 -I -B /run-src/helpers/harden_media.py --root /opt/sglang/python/sglang \
    && python3 -I -B /run-src/helpers/harden_dist.py --root /opt/sglang/python/sglang \
    && HOME=/tmp/import-check SGLANG_USE_CPU_ENGINE=1 python3 -B -c \
        "import sglang.launch_server, sglang.srt.entrypoints.http_server" \
    && (! grep -qw avx512f /proc/cpuinfo || HOME=/tmp/import-check SGLANG_USE_CPU_ENGINE=1 python3 -B -c \
        "import sglang.srt.models.qwen3_5, sglang.srt.models.qwen3") \
    && rm -rf /tmp/* /root/.cache \
    && find /opt/sglang/python /opt/sglang-cpu/lib/python3.12/site-packages/sglang-*.dist-info -name __pycache__ -prune -exec rm -rf {} + \
    && chmod -R go-w /opt/sglang/python /opt/sglang-cpu/lib/python3.12/site-packages/sglang-*.dist-info

# Verify the CPU LD_PRELOAD libraries exist at fixed paths.
RUN test -f /usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 \
    && test -f /usr/lib/x86_64-linux-gnu/libtbbmalloc.so \
    && test -f /opt/sglang-cpu/lib/libiomp5.so

COPY recipes/qwen35-0.8b /opt/sglang/recipes/qwen35-0.8b

# The chart's helpers, at the paths the chart runs them by.
RUN --mount=type=bind,source=confidential/helpers,target=/run-src,readonly \
    install -D -m 0555 /run-src/wait_for_model.py /usr/local/bin/wait-for-model \
    && install -D -m 0555 /run-src/fetch_model.py /usr/local/bin/fetch-model \
    && install -D -m 0444 /run-src/private_log_sink.py /usr/local/bin/private_log_sink.py

# The source record and permissions check.
RUN test -n "${SOURCE_REVISION}" \
    && printf '{"diff_sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855","image":"ghcr.io/confidential-dot-ai/confidential-sglang/engine-cpu","revision":"%s","status":""}\n' \
        "${SOURCE_REVISION}" > /opt/sglang/SOURCE_RECORD.json \
    && python3 -I -B -c 'import json; json.load(open("/opt/sglang/SOURCE_RECORD.json"))' \
    && chmod -R go-w /opt/sglang \
    && test -z "$(find /opt/sglang /opt/sglang-cpu /opt/python -xdev -perm /022 ! -type l -print -quit)"

LABEL org.opencontainers.image.title="confidential-sglang engine-cpu"
LABEL org.opencontainers.image.source="https://github.com/confidential-dot-ai/confidential-sglang"
LABEL org.opencontainers.image.revision="${SOURCE_REVISION}"
LABEL org.opencontainers.image.version="sha-${SOURCE_REVISION}"
LABEL org.opencontainers.image.licenses="Apache-2.0"
LABEL org.opencontainers.image.base.name="docker.io/library/ubuntu"
LABEL org.opencontainers.image.base.digest="sha256:59ece4bf6b7ecc5850550e13c2703fd252715fa4b0108bddb402651f68274c4c"
LABEL ai.confidential.build.source-date-epoch="${SOURCE_DATE_EPOCH}"
LABEL ai.confidential.ubuntu.snapshot="20261206T000000Z"

ENV CI_DIAGNOSTIC_SOURCE_REVISION=${SOURCE_REVISION} \
    SGLANG_USE_CPU_ENGINE=1 \
    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4:/usr/lib/x86_64-linux-gnu/libtbbmalloc.so:/opt/sglang-cpu/lib/libiomp5.so \
    HOME=/tmp
USER 1001:1001
ENTRYPOINT []
CMD []
