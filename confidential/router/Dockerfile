# The SGLang router (sgl-model-gateway) of this checkout, built into a small
# Python image: no CUDA, no engine. Build context: the repository root
# (Dockerfile.dockerignore keeps only confidential/router).
#
#   docker buildx build -f confidential/router/Dockerfile \
#     --build-arg SOURCE_REVISION=$(git rev-parse HEAD) \
#     --build-arg SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) \
#     --build-arg ROUTER_WHEEL=<router-wheel image built from router-wheel.Dockerfile> \
#     --output type=oci,dest=router.tar,rewrite-timestamp=true .
#
# Every input is pinned: the base image by digest, the router wheel by digest
# (ROUTER_WHEEL, confidential/base/router-wheel.Dockerfile), Python wheels by
# SHA-256 (requirements.lock). SOURCE_DATE_EPOCH (the commit time) sets the
# router's build time; no bytecode is written, so two clean builds give the
# same image digest.
#
# The router wheel (sglang_router) of this checkout's sgl-model-gateway, built
# once by the images workflow's `base` job into a content-addressed image and
# pinned by digest through the ROUTER_WHEEL build arg
# (confidential/base/router-wheel.Dockerfile). The engine image uses the same
# wheel (confidential/engine/Dockerfile). The DeepSeek-V4.1 launcher runs the
# router inside the pair pod.
ARG ROUTER_WHEEL
FROM ${ROUTER_WHEEL} AS router-wheel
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
USER 1001:1001
EXPOSE 30000 29000
# The chart runs `python3 /usr/local/bin/ci-sglang-router ARGS`; the launcher
# runs `python3 -m sglang_router.launch_router ARGS --log-level warn` and
# keeps its output private (README.md).
ENTRYPOINT ["python3", "/usr/local/bin/ci-sglang-router"]
