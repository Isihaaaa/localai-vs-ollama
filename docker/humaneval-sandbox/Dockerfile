# The sandbox HumanEval+ solutions run in (#6): Python with numpy, which the
# HumanEval+ tests use to compare floats. The harness builds it on first use
# (`harness humaneval-python`), or by hand:
#
#   docker build -t localai-vs-ollama/humaneval-sandbox:2 docker/humaneval-sandbox
#
# Every solution runs in a fresh container with no network, no capabilities,
# a read-only file system and a time limit (src/harness/sandbox.py).
#
# The base image is pinned by digest and numpy by version, so every machine runs
# the same tools (#7). Bump the tag in src/harness/sandbox.py whenever this file changes.
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

RUN pip install --no-cache-dir numpy==2.2.6

USER 65534:65534
WORKDIR /tmp
