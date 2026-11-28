# Evaluation only. Resolve BASE to a public image digest before building.
ARG BASE
FROM ${BASE}
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
USER 65534:65534
WORKDIR /tmp
