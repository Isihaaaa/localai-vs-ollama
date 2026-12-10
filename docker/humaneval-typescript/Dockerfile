# syntax=docker/dockerfile:1.7
# The sandbox HumanEval TypeScript solutions run in (#7): the TypeScript compiler on Node.js.
# The harness builds it on first use (`harness humaneval-typescript`), or by hand:
#
#   docker build -t localai-vs-ollama/humaneval-typescript:1 docker/humaneval-typescript
#
# The base image is pinned by digest and the compiler by exact version, so every
# machine compiles with the same tools. Bump the tag in src/harness/humaneval.py
# whenever this file changes.
FROM node:24.24.0-bookworm-slim@sha256:115c0283a4266dd3efe6c0cd3841738842d8fd66fb8b4fd2eebbaee2ff7d27b8

RUN npm install --global --no-fund --no-audit typescript@7.0.2 && npm cache clean --force

COPY run-solution /usr/local/bin/run-solution
RUN chmod 755 /usr/local/bin/run-solution

ENV HOME=/tmp
USER 65534:65534
WORKDIR /tmp
