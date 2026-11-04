# Spatial domain decomposition (experimental)

`UMA_DD=1` selects a spatial domain-decomposition path in `pair_style uma`
(each MPI rank owns a LAMMPS subdomain). The production multi-rank path is
**graph-parallel over MPI** (`nprocs > 1`, one device per rank), not this DD
mode.

As of the last measurement on NaCl N=32, the DD path did **not** match the
graph-parallel oracle (force cosine ~0.80). Do not use `UMA_DD=1` for
production MD until that gap is closed.

See `in.dd_sp` and `make_data.py` for a single-point skeleton. Enable DD with
`UMA_DD=1` in the environment; a LAMMPS-style keyword for this switch is listed
in `RELEASE.md`.
