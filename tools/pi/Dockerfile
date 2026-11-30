FROM node:22.22.0-bookworm-slim@sha256:dd9d21971ec4395903fa6143c2b9267d048ae01ca6d3ea96f16cb30df6187d94
RUN apt-get update && apt-get install -y --no-install-recommends ripgrep && rm -rf /var/lib/apt/lists/*
WORKDIR /client
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund --fetch-retries=0 --fetch-timeout=60000
COPY qualify.mjs reliability.mjs reliability_policy.mjs reliability_cases.json cancelled_turn.mjs long_context.mjs long_context_fixture.mjs long_context_cases.json ./
USER node
ENTRYPOINT ["node", "/client/qualify.mjs"]
