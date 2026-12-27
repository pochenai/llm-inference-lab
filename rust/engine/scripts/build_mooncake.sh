#!/usr/bin/env bash
# Build Mooncake Transfer Engine (v0.3.14) shared library for host-memory TCP
# transfers into rust/engine/.deps/mooncake/build/ (gitignored).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MOONCAKE_TAG="${MOONCAKE_TAG:-v0.3.14}"
SRC_DIR="${ENGINE_DIR}/.deps/mooncake"
BUILD_DIR="${SRC_DIR}/build"

mkdir -p "${ENGINE_DIR}/.deps"
if [ ! -d "${SRC_DIR}" ]; then
  git clone --depth 1 --branch "${MOONCAKE_TAG}" https://github.com/kvcache-ai/Mooncake.git "${SRC_DIR}"
fi

cd "${SRC_DIR}"
git submodule update --init --depth 1 extern/pybind11

cmake -S . -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DWITH_TE=ON \
  -DWITH_STORE=OFF \
  -DWITH_STORE_RUST=OFF \
  -DWITH_EP=OFF \
  -DWITH_PG=OFF \
  -DWITH_P2P_STORE=OFF \
  -DUSE_ETCD=OFF \
  -DUSE_REDIS=OFF \
  -DUSE_HTTP=OFF \
  -DUSE_CUDA=OFF \
  -DUSE_TENT=OFF \
  -DWITH_METRICS=OFF \
  -DBUILD_UNIT_TESTS=OFF \
  -DBUILD_EXAMPLES=OFF

cmake --build "${BUILD_DIR}" --target transfer_engine -j "$(nproc)"

LIB_PATH="${BUILD_DIR}/mooncake-transfer-engine/src/libtransfer_engine.so"
echo "Built Mooncake Transfer Engine: ${LIB_PATH}"
