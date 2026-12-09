# The sandbox HumanEval+ solutions run in (#6): Python with numpy, which the
# HumanEval+ tests use to compare floats. The harness builds it on first use
# (`harness humaneval-python`), or by hand:
#
#   docker build -t localai-vs-ollama/humaneval-sandbox:1 docker/humaneval-sandbox
#
# Every solution runs in a fresh container with no network, no capabilities,
# a read-only file system and a time limit (src/harness/sandbox.py).
FROM python:3.12-slim

RUN pip install --no-cache-dir numpy==2.2.6

USER 65534:65534
WORKDIR /tmp
