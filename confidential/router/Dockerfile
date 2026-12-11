# The SGLang router (sgl-model-gateway) of this checkout, built into a small
# Python image: no CUDA, no engine. Build context: the repository root
# (Dockerfile.dockerignore keeps only confidential/router).
#
#   docker buildx build -f confidential/router/Dockerfile \
#     --build-arg SOURCE_REVISION=$(git rev-parse HEAD) \
#     --build-arg SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) \
#     --build-arg ROUTER_WHEEL=$(head -n1 confidential/base/router-wheel.digest) \
#     --output type=oci,dest=router.tar,rewrite-timestamp=true .
# The head -n1 ROUTER_WHEEL ref resolves only after the wheel is published; to
# build against an unpublished (branch-bumped) wheel, see confidential/base/README.md.
#
# Every input is pinned: the base image by digest, its Debian packages upgraded
# from one snapshot.debian.org timestamp (RUNTIME_DEBIAN_SNAPSHOT), the router
# wheel by digest (ROUTER_WHEEL, confidential/base/router-wheel.Dockerfile),
# Python wheels by SHA-256 (requirements.lock). SOURCE_DATE_EPOCH (the commit
# time) sets the router's build time; no bytecode is written, so two clean
# builds give the same image digest.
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
USER 1001:1001
EXPOSE 30000 29000
# The chart runs `python3 /usr/local/bin/ci-sglang-router ARGS`; the launcher
# runs `python3 -m sglang_router.launch_router ARGS --log-level warn` and
# keeps its output private (README.md).
ENTRYPOINT ["python3", "/usr/local/bin/ci-sglang-router"]
