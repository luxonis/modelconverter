FROM ubuntu:24.04

WORKDIR /app
ENV IN_DOCKER="" PATH="/opt/venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-venv libgl1 libglib2.0-0 ca-certificates && \
    rm -rf /var/lib/apt/lists/* && python3 -m venv /opt/venv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY modelconverter/platforms/rvc2ng/requirements.txt requirements-rvc2ng.txt
RUN pip install --no-cache-dir -r requirements-rvc2ng.txt

ARG DEV=false
COPY requirements-dev.txt .
RUN if [ "$DEV" = "true" ]; then \
        apt-get update && apt-get install -y --no-install-recommends git && \
        rm -rf /var/lib/apt/lists/* && \
        pip install --no-cache-dir -r requirements-dev.txt; \
    fi

ARG VERSION=2.3.0.1
COPY --chmod=755 docker/extra_packages/a3000conv-${VERSION} /usr/local/bin/a3000conv
RUN echo "85608d4612d81b624446fe0bdc02ec42dd6f0fd1a7c0bb7180ab7ac9195f22c2  /usr/local/bin/a3000conv" | sha256sum -c -

COPY docker/rvc2ng/notices/ /usr/share/doc/a3000conv/
COPY modelconverter /app/modelconverter/
COPY pyproject.toml .
RUN pip install -e . --no-deps --no-cache-dir

ARG MODELCONVERTER_REVISION
ENV MODELCONVERTER_REVISION=${MODELCONVERTER_REVISION}

COPY docker/entrypoint_common.sh /app/
COPY --chmod=755 docker/rvc2ng/entrypoint.sh /app/entrypoint.sh
ENTRYPOINT ["/app/entrypoint.sh"]
