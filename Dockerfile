# syntax=docker/dockerfile:1
FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY src ./src
COPY third_party ./third_party
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DPCORE_ENABLE_VULKAN=OFF -DPCORE_ENABLE_CUDA=OFF -DGGML_NATIVE=OFF \
 && cmake --build build --target pcore-infer --parallel "$(nproc)" \
 && strip build/pcore-infer

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates libgomp1 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /src/build/pcore-infer /app/pcore-infer
RUN mkdir -p /models && ln -s /models /app/models
VOLUME ["/models"]
EXPOSE 8080
ENTRYPOINT ["/app/pcore-infer"]
CMD ["--host", "0.0.0.0", "--port", "8080", "--mode", "cpu"]
