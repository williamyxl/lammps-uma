.. index:: pair_style uma

pair_style uma command
======================

Syntax
""""""

.. code-block:: LAMMPS

   pair_style uma keyword value ...

* zero or more keyword/value pairs may be appended

  .. parsed-literal::

     keyword = *precision* or *devices* or *virial* or *ac* or *decomp* or *neigh* or *cleanup*
        *precision* value = *double* or *single*
          *double* = FP64 model (default; host buffers stay double)
          *single* = FP32 model (host buffers stay double)
       *devices* value = N
         N = number of GPU devices for same-node graph-parallel workers (default 1)
       *virial* value = *auto* or *yes* or *no*
         *auto* = enable strain-gradient virial when a barostat is present (default)
         *yes* = always request the virial
         *no* = never compute the virial (NVE/NVT only)
       *ac* value = *off* or *chunk* or *block* or *full*
         *off* = no activation checkpointing (default; required for NPT)
         *chunk*, *block*, *full* = increasing recompute / lower HBM
       *decomp* value = *graph* or *spatial*
         *graph* = graph-parallel over MPI, one device per rank (default)
         *spatial* = LAMMPS spatial domain decomposition with a halo
       *neigh* value = *lammps* or *engine*
         *lammps* = consume the LAMMPS neighbor list (default)
         *engine* = rebuild the graph inside the engine (debug / triclinic)
       *cleanup* value = *yes* or *no*
         *yes* = delete the exported artifact files when the pair style is destroyed
         *no* = leave the artifact in place (default)

Examples
""""""""

.. code-block:: LAMMPS

   pair_style uma precision double
   pair_coeff * * /path/to/uma-s-1p2-omat-f64 Na Cl
   newton off

   pair_style uma precision double devices 1 virial auto ac off decomp graph
   pair_coeff * * ${uma_art} Na Cl
   newton off

Example input scripts (NVT and NPT NaCl) are in ``examples/PACKAGES/uma``.
They require a user-exported TorchScript artifact; UMA weights are not
shipped with LAMMPS.

Description
"""""""""""

Style *uma* evaluates Meta FAIR's Universal Models for Atoms (UMA)
:ref:`(Wood25) <Wood25>` as a native LAMMPS pair style.  Energies and
forces come from a GPU-persistent C++ LibTorch engine
(``src/ML-UMA/uma-engine``).  Forces are obtained by autograd through a
TorchScript energy module.  This is not FairChem's Python ``fix
external`` / ASE calculator path, and it is not a Kokkos accelerator
variant.  There is no ``uma/kk`` style.

Only a single :doc:`pair_coeff <pair_coeff>` command is used.  It names
the TorchScript **artifact directory** (not a Hydra ``.pt`` checkpoint)
followed by N element names, where N is the number of LAMMPS atom types:

* artifact directory
* N element names = mapping of UMA elements to atom types

The artifact directory is produced offline from a user-supplied FairChem
UMA checkpoint.  LAMMPS does not import FairChem at run time.  The only
extra-repo files are that checkpoint at **export** time and the artifact
directory at **run** time.

* One MPI rank: ``src/ML-UMA/uma-engine/python/export_artifact.py``
  (``--dtype float64``, typically ``--task omat``).  This writes
  ``model_traced.pt`` in the directory named by *pair_coeff*.
* W MPI ranks with *decomp graph* and *devices 1*:
  ``src/ML-UMA/uma-engine/python/export_blocks_xpu.py`` with
  ``EXPORT_WORLD=W`` and ``EXPORT_RANK=0..W-1``.  This writes
  ``w{W}/r{R}/`` under the same directory *pair_coeff* names.  A
  single-rank ``export_artifact.py`` directory will not load on
  ``mpiexec -n W``.  The traced atom count is part of a W>1 export;
  changing N or W requires a new export.

Commands for the NaCl examples are in ``examples/PACKAGES/uma``.

The pair style and uma-engine C++ are GNU GPL-2, the same as LAMMPS.
Vendored third-party headers: vesin (BSD-3-Clause).  nlohmann JSON (MIT)
is the LAMMPS-bundled copy in ``src/nlohmann/``.  LibTorch / PyTorch and
fairchem-core are user-installed and are not shipped here.

This package does **not** redistribute UMA model weights.  Checkpoints
such as ``uma-s-1p2.pt`` (Hugging Face ``facebook/UMA``) and exported
TorchScript artifacts remain under the FAIR Chemistry License, which is
separate from LAMMPS GPL-2 and from FairChem's MIT software license.
Users must obtain and accept those terms themselves.  See
``src/ML-UMA/LICENSE``.

As an example, a two-type NaCl system uses:

.. code-block:: LAMMPS

   pair_style uma precision double
   pair_coeff * * /path/to/uma-s-1p2-omat-f64 Na Cl
   newton off

----------

See the :doc:`pair_coeff <pair_coeff>` page for alternate ways to specify
the path for the artifact directory.

Precision
"""""""""

``precision double`` (default) and ``precision single`` are both
supported.  The artifact dtype must match: export with
``UMA_EXPORT_DTYPE=float32`` (or ``float64``) and run with the same
``precision`` value.  LAMMPS host buffers (positions and forces) stay
FP64 in either case; only the model inference dtype changes.  Do not
enable TF32, mixed precision, or ``torch.compile`` for this style.

The *devices* keyword selects same-node graph-parallel **fork** workers
(one MPI rank, N devices).  Multi-node / multi-rank runs use **one MPI
rank per GPU** with ``devices 1`` (the default).  Combining ``devices`` >
1 with more than one MPI rank is an error.

The *ac*, *virial*, *decomp*, and *neigh* keywords are the only runtime
API.  Process environment variables are not read for these knobs.

Optional performance settings
"""""""""""""""""""""""""""""

The following settings are off by default.  With none of them set, the
exported artifact and the energies and forces are those of the default
path.  They are read from the process environment, not from pair_style
keywords, and the export-time ones are written into the artifact
manifest.  On Intel GPUs with an XPU build, each one reproduces the
default path to FP64 round-off: on the NaCl and ZIF-8 test cells the
potential energy changes by less than 1e-9 eV.

Export time (``export_blocks_xpu.py``):

* ``UMA_NITRO_FUSED`` is a comma list of fused-operator names chosen
  from ``f1``, ``f2``, ``f3``, ``f4``, ``f5``.  The artifact then calls
  the matching SYCL kernels.  LAMMPS refuses an artifact that names an
  operator the build did not link.
* ``UMA_NITRO_FUSED_LAYERS`` is ``all`` or a list of layer indices, and
  requires ``UMA_NITRO_FUSED``.
* ``UMA_NITRO_MERGE_MOLE=1`` folds the mixture-of-experts coefficients
  into the weights at export.  It requires ``EXPORT_ATOMS``, since the
  folded artifact is valid only for that composition, charge, and spin.
  LAMMPS refuses to load it for a different one.

Run time:

* ``UMA_NITRO_N1=1`` builds the neighbor graph with a device cell list
  instead of on the host.  ``UMA_NITRO_N1B=1`` also runs the candidate
  pair search on the device (XPU only).  ``UMA_NITRO_N1_CELL_CAP``
  sets the cell occupancy limit; a run that exceeds it stops with an
  error.

On the NaCl test cell, 12 tiles, ``UMA_NITRO_FUSED=f1,f2,f4,f5`` with
``UMA_NITRO_FUSED_LAYERS=all`` and ``UMA_NITRO_MERGE_MOLE=1`` took the
step time from 826 ms to 662 ms.

Artifact cleanup
""""""""""""""""

An exported artifact is large (the weights of the traced model, once per
MPI rank in a graph-parallel export) and is valid only for the atom count
and world size it was traced for, so it is often single-use.  With
*cleanup yes* the files are removed when LAMMPS destroys the pair style:
at the end of the input script, on a later *pair_style* command, or on
*clear*.  The artifact has been fully loaded into memory by then, so a
running simulation is never affected.

Only the files the exporters write are removed: ``metadata.json``,
``model_traced.pt``, ``model_block_*.pt``, ``model_chunk_*.pt``,
``model_edgedeg_chunk.pt``, ``model_mp_*.pt`` and the ``*_report.json``
files.  The ``w{W}/r{R}/`` directories and the artifact directory are
removed only if that leaves them empty.  Any other file, such as logs or
files you added, is kept.  Symbolic links are never followed, and a
directory without ``metadata.json`` is left alone.

Nothing is removed if the artifact failed to load, if LAMMPS stops with an
error, or if the job is killed, so a failed run keeps its artifact for
inspection.  With more than one MPI rank, each rank removes its own
``w{W}/r{R}`` directory and rank 0 then removes the shared files.  A
failure to delete is reported as a count in the log and does not stop
LAMMPS.

Do not use *cleanup yes* on an artifact directory that other jobs share or
that you want to reuse.  Within one input script, an artifact is gone after
a later *pair_style* or *clear* command, so a second *pair_coeff* that names
the same directory fails to load.  Put *cleanup yes* only on the last
*pair_style uma* command that uses the artifact.

Mixing, shift, table, tail correction, restart, rRESPA info
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

This pair style does not support the :doc:`pair_modify <pair_modify>`
mix, shift, table, and tail options.

This pair style does not write its information to :doc:`binary restart
files <restart>`, since it is stored in the artifact directory.  Thus,
you need to re-specify the pair_style and pair_coeff commands in an
input script that reads a restart file.

This pair style can only be used via the *pair* keyword of the
:doc:`run_style respa <run_style>` command.  It does not support the
*inner*, *middle*, *outer* keywords.

Restrictions
""""""""""""

This pair style is part of the ML-UMA package.  It is only enabled if
LAMMPS was built with that package.  See the :doc:`Build package
<Build_package>` page for more info.  Building ML-UMA requires CMake and
LibTorch; see the :ref:`ML-UMA extras <ml-uma>` notes.

This pair style requires :doc:`newton <newton>` pair to be *off*, and
requires atom IDs.

The pair style does not implement ``single()`` and does not yet support
per-atom energy or per-atom virial.

A global virial is not computed on the default energy/force path.  With
*virial auto* (the default), a barostat (for example :doc:`fix npt
<fix_nh>`) auto-enables a strain-gradient virial on a single tile and on
the graph-parallel path, provided *ac off*.  *decomp spatial* does not
compute a virial; a barostat is refused there.  *ac chunk/block/full* is
incompatible with the virial; use NVE/NVT or *ac off*.

Related commands
""""""""""""""""

:doc:`pair_style pace <pair_pace>`, :doc:`pair_style uf3 <pair_uf3>`,
:doc:`pair_style quip <pair_quip>`

Default
"""""""

precision = double, devices = 1, virial = auto, ac = off, decomp = graph, neigh = lammps, cleanup = no

----------

.. _Wood25:

**(Wood25)** Wood, Dzamba, Fu, Gao, Shuaibi, et al., arXiv:2506.23971 (2025).
