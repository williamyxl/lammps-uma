#pragma once

#include <map>
#include <string>
#include <vector>

#include <torch/torch.h>

namespace uma {

struct ArtifactMetadata {
  /// P4'.1 schema version. metadata_version >= 2 carries the version/provenance
  /// fields below. A version-1 (or absent-version) artifact is REJECTED at load
  /// unless UMA_ALLOW_LEGACY_METADATA=1 (which keeps the pre-P4'.1 lenient
  /// behavior for old artifacts). 0 => field absent in the file.
  int metadata_version = 0;
  std::string fairchem_version;
  std::string torch_version;
  std::string exporter_git_sha;
  std::string checkpoint_sha256;
  /// P4'.3: the edge-chunk size the artifact was traced with. edge_pad_cap must be
  /// a multiple of this (validated at load). 0 => absent.
  int edge_ac_chunk = 0;
  std::string model_name;
  std::string task_name;
  std::string export_format;
  double cutoff = 6.0;
  int max_neighbors = 300;
  double normalizer_mean = 0.0;
  double normalizer_rmsd = 1.0;
  torch::ScalarType compute_dtype = torch::kFloat32;
  torch::Tensor element_references;  // [num_elements] or empty
  /// Optional path to scientific UMA checkpoint (eager GP for devices>1).
  std::string checkpoint_path;
  /// P2.1 edge-cap padding: the fixed traced edge capacity (a multiple of
  /// edge_ac_chunk) and the dummy pad atom index. The runtime pads its per-step
  /// edge_index up to edge_pad_cap on atom edge_pad_atom (self-loops beyond
  /// cutoff -> zero contribution) so the traced per-chunk loop count is invariant
  /// to per-step edge drift. 0 => padding disabled (legacy drift-prone path).
  int edge_pad_cap = 0;
  int edge_pad_atom = 0;
  /// DD k=4: per-node feature width (sph_feature_size * sphere_channels). LAMMPS
  /// must size its forward/reverse comm buffer to this many doubles/atom before
  /// the run (via comm_forward/comm_reverse in init_style). 0 => not a DD artifact.
  int dd_halo_width = 0;
  /// H4/H-11 (audit PART H): number of message-passing layers (blocks). The DD
  /// receptive field is num_layers * cutoff; init_style validates the ghost shell
  /// (comm->cutghostuser) is at least that deep so ghosts near the rim have a
  /// complete neighbour set. The exporter writes "num_layers"; 0 => absent.
  int num_layers = 0;
  /// H4/H-11: DD halo depth k the artifact was exported with (exporter "dd_k").
  /// For the shipped per-layer halo, dd_k == num_layers. 0 => absent / not DD.
  int dd_k = 0;
  /// Step 22 (N5.3). Comma list of fused ops this artifact was exported with.
  /// Empty means the stock graph. A name that is not linked is refused at load.
  std::string nitro_fused;
  /// "all" or a comma list of layer indices. Empty when nitro_fused is empty.
  std::string nitro_fused_layers;
  /// Step 30 (N4-a). True when the MOLE expert coefficients were folded at export for
  /// one composition. The runtime refuses any other reduced composition, charge or spin.
  bool nitro_merge_mole = false;
  std::map<int, long long> merge_composition;  // atomic number -> atom count at export
  int merge_charge = 0;
  int merge_spin = 0;
};

ArtifactMetadata load_artifact_metadata(const std::string& metadata_path);

}  // namespace uma
