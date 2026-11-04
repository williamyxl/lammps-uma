#!/usr/bin/env bash
# Build LAMMPS with ML-UMA (LibTorch). No KOKKOS package — pair_style uma is a
# native pair, not a /kk style.
#
# Prerequisites: python with torch; cmake; optional MPI.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENG="${ROOT}/src/ML-UMA/uma-engine"
LAMMPS_BUILD="${BUILD_DIR:-${ROOT}/build-uma}"
JOBS="${JOBS:-$(nproc)}"

if ! python -c "import torch" >/dev/null 2>&1; then
  echo "ERROR: activate an environment with LibTorch (import torch)" >&2
  exit 1
fi

TORCH_CMAKE="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
echo "Torch cmake prefix: ${TORCH_CMAKE}"
echo "Build dir: ${LAMMPS_BUILD}"

if [ -x "${ENG}/scripts/vendor_vesin_for_arch.sh" ]; then
  bash "${ENG}/scripts/vendor_vesin_for_arch.sh"
fi

USE_XPU=OFF
USE_CUDA=ON
if python -c "import torch; raise SystemExit(0 if hasattr(torch,'xpu') and torch.xpu.is_available() else 1)" 2>/dev/null; then
  USE_XPU=ON
  USE_CUDA=OFF
fi

cmake -S "${ROOT}/cmake" -B "${LAMMPS_BUILD}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${TORCH_CMAKE}" \
  -DPKG_KOKKOS=OFF \
  -DPKG_ML-UMA=ON \
  -DUMA_ENGINE_ROOT="${ENG}" \
  -DUMA_ENGINE_USE_XPU="${USE_XPU}" \
  -DUMA_ENGINE_USE_CUDA="${USE_CUDA}" \
  -DBUILD_MPI=ON \
  -DBUILD_OMP=ON

cmake --build "${LAMMPS_BUILD}" -j"${JOBS}"

echo "Built: ${LAMMPS_BUILD}/lmp"
PAIR_UMA_SYMS="$(nm -C "${LAMMPS_BUILD}/liblammps.a" 2>/dev/null | grep -c 'T LAMMPS_NS::PairUMA::PairUMA' || true)"
if [[ "${PAIR_UMA_SYMS}" -lt 1 ]]; then
  echo "ERROR: PairUMA symbols missing from liblammps.a" >&2
  exit 1
fi
"${LAMMPS_BUILD}/lmp" -h 2>&1 | head -5 || true
