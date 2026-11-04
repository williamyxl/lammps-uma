# lammps-uma-release

Fresh tree cloned from `lammps-uma` branch `uma-multinode-dd` (`393cd4a716`).
Working-tree edits below are **not committed**. Original `lammps-uma` is untouched.

Location: `/lus/flare/projects/MatSciAI/xiaoliyan/workdir/lammps-uma-release`

---

## 1. No `hen/` dependency

LAMMPS runtime loads only a TorchScript **artifact directory** (`pair_coeff`).
Export may read one extra-repo file: `$UMA_CHECKPOINT` (FairChem `uma-s-1p2.pt`).

Removed:

- `src/ML-UMA/uma-engine/python/uma_hen.py`
- `UMA_HEN_ROOT` and every `.../workdir/hen` default
- PYTHONPATH injection of `hen/shim` + `hen/patches`
- Hardcoded Aurora/Polaris activator paths

Vendored into this tree (same math, no sibling checkout):

- `uma-engine/python/xpu_prepare_wigner.py` — edge-chunked FairChem
  `prepare_wigner` for Intel XPU FP64 autograd (optional at export)

XPU **eager** FairChem (`patch_fairchem_xpu_device`) is no longer imported from
`hen/`. Stock `fairchem-core` on CUDA does not need it. XPU eager export fails
with a clear error unless FairChem itself lists device `xpu`, or
`UMA_ALLOW_MISSING_PATCHES=1`.

---

## 2. LAMMPS-compliant API (proposed, partially applied)

**Applied now**

| Before | After |
|---|---|
| Default `precision mixed` | Default `precision double`; `mixed` **errors** |
| `pair_style uma/kk` | Removed. Only `pair_style uma` |
| Kokkos auto `devices = ngpus` | Gone. `devices N` is explicit |
| `src/.gitignore` missing `pair_uma.*` | Added |
| `cmake/presets/all_on.cmake` / `all_off.cmake` | List `ML-UMA` |
| Contributing author anonymous | Xiaoli Yan (xyan11@anl.gov) |

**Still env vars — promote before an upstream PR**

LAMMPS pair styles take keywords, not `getenv`. Suggested mapping:

```lammps
pair_style uma precision double devices 1 &
           virial auto ac off graph auto
```

| Env today | Proposed keyword | Default |
|---|---|---|
| (none) | `precision double` | double (done) |
| `devices N` | already a keyword | 1 |
| `UMA_COMPUTE_VIRIAL` | `virial auto\|yes\|no` | auto (barostat → on) |
| `UMA_AC` / `UMA_CKPT` | `ac off\|chunk\|block\|full` | off |
| `UMA_DD` | `decomp graph\|spatial` | graph (`nprocs>1`) |
| `UMA_ENGINE_BUILD_GRAPH` | `neigh lammps\|engine` | lammps |
| `UMA_GPUS_PER_NODE` | not needed if launcher pins one device/rank | — |
| `UMA_PYTHON_GP_WORKER` | drop from product; keep undocumented debug | off |
| `UMA_SKIP_FORCE_GP_REDUCE` | **do not expose** (changes numerics) | — |

Also still missing for a real LAMMPS PR (not done here): `doc/src/pair_uma.rst`,
package blurb in `Packages_details.rst`, `examples/PACKAGES/uma`, force-style
YAML, rebase onto current `lammps/lammps` `develop`.

---

## 3. Dummy knobs vs real runtime

### `precision mixed` — not a dummy; a landmine (now refused)

It **did** change runtime when it could run:

- Downcast host positions to FP32 and call `predict_host(float*)`.
- `set_compute_dtype(kFloat32)` — **throws** if the artifact is FP64.

On the **production** path it never produced mixed-precision MD:

- Default neighbor-list path already `error`s unless `precision double`.
- Multi-node and `UMA_DD` already required double.
- FP64 artifacts reject float32 compute dtype.

So with the shipped `*-f64` artifacts, `mixed` was either an immediate abort or
(if someone also set `UMA_ENGINE_BUILD_GRAPH=1` and had an FP32 artifact) a
different, less accurate energy graph. It was **not** a no-op. It is now an
explicit illegal keyword.

### `pair_style uma/kk` — not a dummy; a host-sync shim (now removed)

`pair_uma_kokkos.cpp` (79 lines) did:

1. `atomKK->sync(Host, x/type/f)`
2. `PairUMA::compute` (same LibTorch path)
3. `atomKK->modified(Host, f)` + `sync(Device, f)`

No Kokkos kernels, no device UMA. It **did** change runtime if you launched
`lmp -k on -sf kk`: without the shim, Kokkos atom arrays can be stale on host.
It did **not** make UMA a Kokkos pair. Narratives that said otherwise are gone.

### `devices N` — real for same-node fork GP; unused on MPI GP

With `nprocs == 1` and `devices > 1`, the engine forks a graph-parallel worker.
With `nprocs > 1`, `devices > 1` is rejected (one rank per device). Kokkos no
longer auto-fills `devices` from `ngpus`.

---

## 4. Kokkos narratives dropped

- Deleted `src/KOKKOS/pair_uma_kokkos.{cpp,h}`
- Removed `action pair_uma_kokkos*` from `src/KOKKOS/Install.sh`
- Examples use `pair_style uma precision double` and `lmp -in …` (no `-k`/`-sf kk`)
- Build script sets `-DPKG_KOKKOS=OFF`
- Backend label `kokkos_libtorch_vesin` → `libtorch_vesin`
- Internal C++ namespace `uma::kokkos_peer` is **not** LAMMPS Kokkos; it is
  CUDA/XPU peer memcpy. Left as a rename-debt (header now says so). Not a
  `pair_style uma/kk` narrative.

---

## 5–7. Untracked stale / campaign / machine files

Staged deletions (~587 paths), including:

- `attic/` (347), `polaris/` (42), `polaris_template.pbs`, `a100_template.slurm`
- Campaign `docs/CODE_QUALITY.md`, `REPORT_*`, `SESSION_*`, `POSTER_*`, `DEV_PLAN_*`
- All unique `scripts/*.pbs` and phase drivers (kept `scripts/build_lammps_uma.sh`)
- `src/ML-UMA/examples/polaris_*`, PBS under `examples/`, `nacl_supercell_sweep/`
- Outdated uma-engine campaign docs (`*outdated*`, Polarism notes, phase-6 plan)
- `uma_hen.py`, `spike_xpu_force_agfd.py`, `pair_uma_kokkos.*`

Kept as product examples: `getting_started/`, `min-sample/`, `si_sp/`, `si4_sp/`,
`al_sp/`, `multinode-dd/` (short warning README).

Changes are **unstaged-from-HEAD / index deletions** — no git commit was made.

---

## 6. Merge drift outside `src/ML-UMA`

`uma-multinode-dd` is **not** a clean patch on `lammps/lammps` `develop`.

| | |
|---|---|
| Local merge-base with fork `develop` | `51d6927969` (2025-07-21) |
| Fork `develop` | `bfbe899fc5` (2026-08-05, PR #5122) |
| Upstream `develop` (2026-10-30) | `7dbed49448` — **not in this clone** |

`git diff origin/develop...HEAD` is ~1168 files / +128k lines. Most of that is
**LAMMPS history that landed on this branch with different SHAs**, not UMA:

| Area | Files vs fork `develop` | Cause |
|---|---|---|
| `src/GPU`, `lib/gpu` | 51+69 | later GPU PRs (e.g. TIP4P) merged into this branch |
| `src/KOKKOS` | 59 | Kokkos package drift + our (now removed) `pair_uma_kokkos` |
| `doc/src` | 73 | manual updates from LAMMPS merges; **no `pair_uma.rst`** |
| `tools/lammps-gui` | 19 | GUI PRs |
| `src/BPM`, `OPENMP`, `RHEO`, … | tens | same merge noise |
| `cmake/CMakeLists.txt` | mixed | **real UMA:** `ML-UMA` in package lists; **also** nvcc-warning / GNU 9.3 / SCAFACOS MPI-skip from LAMMPS, not from UMA |

**Intentional UMA files outside `src/ML-UMA`:**

- `cmake/Modules/Packages/ML-UMA.cmake` (new)
- `cmake/CMakeLists.txt` package-list insert
- `cmake/presets/all_on.cmake` / `all_off.cmake` (`ML-UMA`) — this working tree
- `src/.gitignore` `pair_uma.cpp/.h` — this working tree
- `src/KOKKOS/Install.sh` had two `pair_uma_kokkos` lines (removed here)

Do **not** open a PR from this branch. Cherry-pick the ML-UMA package onto
current `lammps/lammps` `develop` and leave GPU/Kokkos/GUI/doc drift behind.

---

## 8. License plan

Goal: ship in LAMMPS (`src/`) under GPL-2 without conflicting with FairChem/UMA.

| Component | License | Action |
|---|---|---|
| LAMMPS + `pair_uma.{cpp,h}` + uma-engine C++ | **GPL-2.0** (LAMMPS) | Keep GPL header; named author |
| Python export scripts in `uma-engine/python/` | GPL-2 with the package | Same; they call FairChem at export only |
| Vesin | BSD-3 | Keep `third_party/vesin/LICENSE` |
| nlohmann JSON | MIT | Compatible; keep copyright in the header |
| NCCL `nccl.h` vendor | NVIDIA NCCL | Prefer CUDA-toolkit header; do not relicense |
| LibTorch | BSD-style | User-installed; same pattern as other optional libs |
| fairchem-core (Python) | **MIT** (Meta, LICENSE.md) | **Not vendored.** pip/conda for export only |
| UMA weights (`facebook/UMA`, e.g. `uma-s-1p2.pt`) | **FAIR Chemistry License v1** (2025-05-14), gated on Hugging Face | **Do not ship.** User accepts HF terms and downloads |

**Why weights cannot go in LAMMPS:** the FAIR Chemistry License is **not**
GPL-2. Redistribution of Materials (and derivatives) must stay under *that*
agreement, with acceptable-use and geographic restrictions (not globally
unrestricted). An exported TorchScript artifact is a derivative of the
checkpoint. Putting `.pt` files or artifacts in `potentials/` would mix
incompatible terms with LAMMPS GPL-2.

**Feasible split:**

1. LAMMPS ML-UMA source = GPL-2 only (inference engine + pair style).
2. User obtains `uma-s-1p2.pt` from Hugging Face after accepting FAIR Chemistry
   License, then runs in-tree export → local artifact dir.
3. `pair_coeff` points at that local dir. LAMMPS never redistributes weights.
4. `pair_uma.rst` documents: download, export, and that artifacts inherit
   FAIR Chemistry terms — not LAMMPS GPL.

This is the same pattern as other gated ML potentials used *with* LAMMPS
without being part of the tarball.

Do not vendor FairChem Python. Do not vendor `hen/` patches of FairChem
architecture. Device-only workarounds (chunked Wigner einsum) may live in
uma-engine as we did.

---

## How to use this tree

```bash
cd /lus/flare/projects/MatSciAI/xiaoliyan/workdir/lammps-uma-release
export UMA_CHECKPOINT=/path/to/uma-s-1p2.pt   # export only
./scripts/build_lammps_uma.sh
# pair_style uma precision double
# pair_coeff * * /path/to/artifact_dir Na Cl
```
