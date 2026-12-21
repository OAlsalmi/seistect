#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == "--native-c" ]]; then
  OUT_LIB="${2:-${SCRIPT_DIR}/libseis_v3_demo.so}"
  CC="${CC:-clang}"
  if ! command -v "${CC}" >/dev/null 2>&1; then
    CC="gcc"
  fi
  echo "Building SeisTect Native C-ABI v3 Reference Library (${CC} -O3 -march=native) -> ${OUT_LIB}"
  "${CC}" -O3 -march=native -fPIC -shared \
    "${SCRIPT_DIR}/reference_c_v3_plugin.c" -lm -o "${OUT_LIB}"
  echo "Done! Load '${OUT_LIB}' from SeisTect -> Mojo Studio."
  exit 0
fi

SRC_MOJO="${1:-${SCRIPT_DIR}/seis_kernels_v3.mojo}"
OUT_LIB="${2:-${SCRIPT_DIR}/libseis_mojo_v3.so}"

# Locate mojo on PATH or in standard Modular / Pixi / sibling environments.
MOJO_BIN=""
if command -v mojo >/dev/null 2>&1; then
  MOJO_BIN="$(command -v mojo)"
else
  for cand in \
    "${MOJO_CLI:-}" \
    "${SCRIPT_DIR}/../../flattener/.pixi/envs/default/bin/mojo" \
    "${HOME}/Projects/flattener/.pixi/envs/default/bin/mojo" \
    "${HOME}/.pixi/bin/mojo" \
    "${HOME}/.modular/bin/mojo" \
    "${HOME}/.magic/bin/mojo" \
    "${HOME}/.local/bin/mojo"; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then
      MOJO_BIN="${cand}"
      break
    fi
  done
fi

if [[ -z "${MOJO_BIN}" ]]; then
  echo "error: 'mojo' CLI not found on PATH or standard Modular/Pixi directories." >&2
  echo "  Install Mojo via Modular/Pixi, or build the ABI v3 C companion:" >&2
  echo "    ./mojo/build.sh --native-c ${OUT_LIB}" >&2
  exit 1
fi

# Auto-configure CONDA_PREFIX & MODULAR_HOME when mojo lives inside a Pixi/Conda env.
MOJO_ENV_ROOT="$(cd "$(dirname "${MOJO_BIN}")/.." && pwd)"
if [[ -d "${MOJO_ENV_ROOT}/share/max" ]]; then
  export CONDA_PREFIX="${CONDA_PREFIX:-${MOJO_ENV_ROOT}}"
  export MODULAR_HOME="${MODULAR_HOME:-${MOJO_ENV_ROOT}/share/max}"
fi

echo "Building Pure-Mojo ABI v3 Plugin (${SRC_MOJO}) -> ${OUT_LIB}"
"${MOJO_BIN}" build --emit shared-lib -I "${SCRIPT_DIR}" "${SRC_MOJO}" -o "${OUT_LIB}"
echo "Done! Built '${OUT_LIB}' (zero Python dependencies)."
