#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == "--native-c" ]]; then
  OUT_LIB="${2:-libseis_mojo.so}"
  CC="${CC:-clang}"
  if ! command -v "${CC}" >/dev/null 2>&1; then
    CC="gcc"
  fi
  echo "Building SeisTect Native C-ABI v1 Kernel Library (${CC} -O3 -march=native) -> ${OUT_LIB}"
  "${CC}" -O3 -march=native -ffast-math -fPIC -shared \
    "${SCRIPT_DIR}/reference_c_kernels.c" -lm -o "${OUT_LIB}"
  echo "Done! Load '${OUT_LIB}' from SeisTect -> Mojo Studio."
  exit 0
fi

SRC_MOJO="${1:-${SCRIPT_DIR}/seis_kernels.mojo}"
OUT_LIB="${2:-libseis_mojo.so}"

if ! command -v mojo >/dev/null 2>&1; then
  echo "error: 'mojo' CLI not found on PATH." >&2
  echo "  Install Mojo via Modular/Pixi: https://docs.modular.com/mojo" >&2
  echo "  Or build the ABI-identical native C reference library to test dynamic plugins right now:" >&2
  echo "    ./mojo/build.sh --native-c ${OUT_LIB}" >&2
  exit 1
fi

echo "Building Mojo C-ABI v1 seismic kernels (${SRC_MOJO}) -> ${OUT_LIB}"
mojo build --emit shared-lib "${SRC_MOJO}" -o "${OUT_LIB}"
echo "Done! Load '${OUT_LIB}' from SeisTect -> Mojo Studio (or enable Auto-Watch Hot-Reload)."
