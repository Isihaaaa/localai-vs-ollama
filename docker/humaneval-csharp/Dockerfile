# syntax=docker/dockerfile:1.7
# The sandbox HumanEval C# solutions run in (#7): the .NET SDK's C# compiler and runtime.
# The harness builds it on first use (`harness humaneval-csharp`), or by hand:
#
#   docker build -t localai-vs-ollama/humaneval-csharp:1 docker/humaneval-csharp
#
# The base image is pinned by digest, so every machine compiles with the same
# tools. Bump the tag in src/harness/humaneval.py whenever this file changes.
FROM mcr.microsoft.com/dotnet/sdk:10.0.405-noble@sha256:aff8e56307cc2389d1b07d60a2d9512402361d445be6e24630e1edf89ae50bcd

# The compiler is called directly (no MSBuild project): much faster per solution.
# Its options and the framework's reference assemblies go into a response file.
RUN set -e; \
    csc=$(ls -d /usr/share/dotnet/sdk/*/Roslyn/bincore/csc.dll); \
    ref=$(ls -d /usr/share/dotnet/packs/Microsoft.NETCore.App.Ref/*/ref/net*); \
    runtime=$(ls /usr/share/dotnet/shared/Microsoft.NETCore.App); \
    mkdir -p /opt/sandbox; \
    ln -s "$csc" /opt/sandbox/csc.dll; \
    { echo "-nologo -nostdlib -langversion:latest -nullable:disable -define:DEBUG -debug- -optimize- -warn:0 -target:exe"; \
      for dll in "$ref"/*.dll; do echo "-r:$dll"; done; } > /opt/sandbox/csc.rsp; \
    printf '{"runtimeOptions":{"tfm":"net10.0","framework":{"name":"Microsoft.NETCore.App","version":"%s"}}}\n' "$runtime" \
      > /opt/sandbox/solution.runtimeconfig.json

COPY run-solution /usr/local/bin/run-solution
RUN chmod 755 /usr/local/bin/run-solution

ENV HOME=/tmp DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
USER 65534:65534
WORKDIR /tmp
