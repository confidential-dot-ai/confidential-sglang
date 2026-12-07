# The confidential-sglang engine base: the heavy, rarely-changing bottom of the
# engine image - the CUDA toolkit, the Ubuntu packages from one snapshot, and
# the whole Python environment from confidential/engine/requirements.lock
# (torch, FlashInfer's prebuilt kernels, Mooncake, ~15 GB). It depends only on
# the CUDA/uv base digests, the Ubuntu snapshot and requirements.lock - never on
# python/ or the recipes. It is built once by the images workflow's `engine-base`
# job into a content-addressed image
# (ghcr.io/confidential-dot-ai/confidential-sglang/engine-base), pinned by
# immutable digest in git (confidential/base/engine-base.digest), and the engine
# build pulls it by that digest through the ENGINE_BASE build arg
# (confidential/engine/Dockerfile: FROM ${ENGINE_BASE} AS base). A push that
# touches only python/ reuses it and skips the CUDA pull, the apt install and the
# requirements.lock install entirely.
#
# Build context: the repository root (engine-base.Dockerfile.dockerignore keeps
# only confidential/engine/requirements.lock). Every input is pinned: base
# images by linux/amd64 digest, Ubuntu packages by one snapshot.ubuntu.com
# timestamp, Python wheels by SHA-256 (requirements.lock). uid-neutral, epoch
# mtimes, no bytecode, so two clean builds give the same image digest.

FROM ghcr.io/astral-sh/uv@sha256:265d074d08ed8080bc578087ca68a8e94611f9c7be671d40e18b3d3b1ad0dad4 AS uv

# CUDA 13.0.3 devel (nvidia/cuda:13.0.3-devel-ubuntu24.04, linux/amd64): the
# toolkit Daniyal's dsv41-pd image was tested with. FlashInfer, Triton and the
# SGLang JIT kernels compile against it at run time.
FROM docker.io/nvidia/cuda@sha256:7d56ebe2b7cd864a60dca3c8b2d0a39f8fc110417e8253e32505c3387f59119c AS base
ENV DEBIAN_FRONTEND=noninteractive
# Ubuntu packages from one snapshot.ubuntu.com timestamp, never the moving
# archive; the base image's NVIDIA apt source is not read. Mooncake links
# ibverbs/mlx5, libnl, numa and curl even for intra-node NVLink; FFmpeg 6.1
# keeps torchcodec's import quiet; the OpenSSL headers serve the HiCache hash
# extension's JIT build; git serves setuptools-scm.
RUN printf 'deb https://snapshot.ubuntu.com/ubuntu/20261104T000000Z %s main universe\n' \
        noble noble-updates noble-security > /tmp/snapshot.list \
    && apt-get -o Dir::Etc::SourceList=/tmp/snapshot.list -o Dir::Etc::SourceParts=/dev/null \
        -o Acquire::Check-Valid-Until=false update \
    && apt-get -o Dir::Etc::SourceList=/tmp/snapshot.list -o Dir::Etc::SourceParts=/dev/null \
        upgrade -y --no-install-recommends \
    && apt-get -o Dir::Etc::SourceList=/tmp/snapshot.list -o Dir::Etc::SourceParts=/dev/null \
        install -y --no-install-recommends \
        python3.12 python3.12-dev python3.12-venv \
        build-essential ca-certificates curl git procps libssl-dev \
        ibverbs-providers libibverbs1 libnuma1 libcurl4t64 libnl-3-200 libnl-route-3-200 \
        libavcodec60 libavdevice60 libavfilter9 libavformat60 libavutil58 libswresample4 libswscale7 \
    && rm -rf /tmp/snapshot.list /var/lib/apt/lists/* /var/cache/apt/*.bin /var/cache/apt/archives/*.deb \
        /var/log/apt /var/log/dpkg.log /var/log/alternatives.log /var/cache/ldconfig/aux-cache \
        /var/cache/fontconfig

COPY --from=uv /uv /usr/local/bin/uv
# No bytecode from installs: a .pyc records its source's mtime, and the runtime
# user cannot write the root-owned environment.
ENV VIRTUAL_ENV=/opt/dsv41 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=0 \
    UV_NO_CACHE=1 \
    PYTHONDONTWRITEBYTECODE=1
ENV PATH=/opt/dsv41/bin:${PATH}
# The whole environment, by hash, without resolution. Epoch mtimes: FlashInfer's
# JIT cache compares source and object mtimes, so a fresh install would
# otherwise rebuild every op. flashinfer-python and torch-c-dlpack-ext both ship
# a top-level build_backend.py (their PEP 517 build shim, never imported at run
# time); uv installs wheels in parallel, so which copy survives varies between
# builds: the file and both RECORD lines go.
# FlashInfer's prebuilt kernels: without them FlashInfer JIT-compiles modules on
# first use inside the scheduler (the top-k/top-p sampling module took ~65-86 s
# on B200, enough for a liveness probe or a 90 s watchdog to kill the worker).
# The build fails unless both providers ship sampling.so.
RUN --mount=type=bind,source=confidential/engine/requirements.lock,target=/inputs/requirements.lock,readonly \
    uv venv --python /usr/bin/python3.12 /opt/dsv41 \
    && uv pip install --no-deps --require-hashes -r /inputs/requirements.lock \
    && site=/opt/dsv41/lib/python3.12/site-packages \
    && rm "$site/build_backend.py" \
    && sed -i '/^build_backend\.py,/d' "$site"/flashinfer_python-*.dist-info/RECORD "$site"/torch_c_dlpack_ext-*.dist-info/RECORD \
    && ! grep -l '^build_backend\.py,' "$site"/*.dist-info/RECORD \
    && python -I -B -c "import flashinfer, flashinfer_jit_cache as j, flashinfer_cubin as c, pathlib; \
assert flashinfer.__version__ == '0.7.3', flashinfer.__version__; \
root = pathlib.Path(j.__file__).parent / 'providers'; \
missing = [a for a in ('sm100a', 'sm103a') if not (root / a / 'jit_cache/sampling/sampling.so').is_file()]; \
assert not missing, f'jit-cache providers missing sampling.so: {missing}'; \
print('flashinfer', flashinfer.__version__, 'jit-cache', j.__version__, 'cubin', c.__version__)" \
    && rm -rf /root/.cache /root/.triton /tmp/* \
    && find /opt/dsv41 -xdev -exec touch -h -d @0 {} +
# Mooncake's transfer engine links the CUDA 12 runtime from its wheel.
ENV LD_LIBRARY_PATH=/opt/dsv41/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH}
