# syntax=docker/dockerfile:1.7
# The sandbox HumanEval Kotlin solutions run in (#7): the Kotlin compiler on a JDK.
# The harness builds it on first use (`harness humaneval-kotlin`), or by hand:
#
#   docker build -t localai-vs-ollama/humaneval-kotlin:1 docker/humaneval-kotlin
#
# Every toolchain piece is pinned (base image by digest, the compiler by checksum),
# so every machine compiles with the same tools. Bump the tag in
# src/harness/humaneval.py whenever this file changes.
FROM eclipse-temurin:21.0.13.1_2-jdk-noble@sha256:43151467884a80872f6b3683c08969a8d07188ce3d0c357da52bb7e931c350c1

ADD --checksum=sha256:eed3e0c994d7588d27f74e80c5623a97118006d78ed2c5bb756af97903815a27 \
    https://github.com/JetBrains/kotlin/releases/download/v2.5.0/kotlin-compiler-2.5.0.zip /opt/kotlin-compiler.zip
RUN cd /opt && jar xf kotlin-compiler.zip && rm kotlin-compiler.zip && chmod +x /opt/kotlinc/bin/*

COPY run-solution /usr/local/bin/run-solution
RUN chmod 755 /usr/local/bin/run-solution

# No colours: the console library would try to load native code from /tmp, which is not executable.
ENV PATH=/opt/kotlinc/bin:$PATH HOME=/tmp JAVA_OPTS=-Dkotlin.colors.enabled=false
USER 65534:65534
WORKDIR /tmp
