# syntax=docker/dockerfile:1
FROM ghcr.io/opentofu/opentofu:1.13.11-minimal AS tofu
FROM ghcr.io/yannh/kubeconform:v0.8.0 AS kubeconform
FROM rhysd/actionlint:1.7.12 AS actionlint

FROM python:3.12-slim-trixie AS assets
RUN apt-get update && apt-get install -y --no-install-recommends git unzip ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=tofu /usr/local/bin/tofu /usr/local/bin/tofu
WORKDIR /mirror
COPY providers.tf .
# An unpacked mirror lets `tofu init` link providers instead of unzipping them on every run.
RUN tofu providers mirror /zips \
 && find /zips -name '*.zip' | while read -r zip; do \
      dir=$(dirname "$zip"); base=$(basename "$zip" .zip); rest=${base#terraform-provider-*_}; \
      target="/opt/providers/${dir#/zips/}/${rest%%_*}/${rest#*_}"; \
      mkdir -p "$target" && unzip -q "$zip" -d "$target"; \
    done
ARG K8S_VERSION=1.34.12
RUN git clone -q --depth 1 --filter=blob:none --sparse https://github.com/yannh/kubernetes-json-schema /schemas \
 && git -C /schemas sparse-checkout set "v${K8S_VERSION}-standalone-strict" \
 && mv "/schemas/v${K8S_VERSION}-standalone-strict" /opt/schemas

FROM python:3.12-slim-trixie
COPY --from=ghcr.io/astral-sh/uv:0.12.9 /uv /usr/local/bin/uv
ENV UV_TOOL_DIR=/opt/tools UV_TOOL_BIN_DIR=/usr/local/bin UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# Separate environments: Checkov pins many packages that would clash with cfn-lint and this service.
RUN uv tool install --no-cache cfn-lint==1.61.0 && uv tool install --no-cache checkov==3.4.14
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache
COPY --from=tofu /usr/local/bin/tofu /usr/local/bin/tofu
COPY --from=kubeconform /kubeconform /usr/local/bin/kubeconform
COPY --from=actionlint /usr/local/bin/actionlint /usr/local/bin/actionlint
COPY --from=assets /opt/providers /opt/providers
COPY --from=assets /opt/schemas /opt/schemas
COPY tofurc service.py policy.yaml ./
RUN useradd --uid 10001 --no-create-home validator
ARG K8S_VERSION=1.34.12
ENV PATH=/srv/.venv/bin:/usr/local/bin:/usr/bin:/bin TF_CLI_CONFIG_FILE=/srv/tofurc K8S_VERSION=${K8S_VERSION} PYTHONDONTWRITEBYTECODE=1
USER 10001
EXPOSE 8090
HEALTHCHECK --interval=10s --timeout=3s --retries=5 CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8090/healthz', timeout=2)"]
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8090", "--no-access-log"]
