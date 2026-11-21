#include "uma/metadata.h"
#include "uma/runtime_config.h"

#include <ATen/core/dispatch/Dispatcher.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "json.h"

namespace uma {
namespace {

using json = LAMMPS_NS::json;

std::string read_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Failed to open: " + path);
  }
  return std::string((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
}

bool env_flag(const char* name) {
  const char* e = uma::runtime_get(name);
  return e && e[0] == '1' && e[1] == '\0';
}

// P4'.2: real JSON accessors (replace the hand-rolled substring scanners which
// had no escape handling, no nesting, and a magic pos+24 offset). Missing
// required keys throw with the artifact path + key named.
const json& require(const json& j, const char* key, const std::string& path) {
  auto it = j.find(key);
  if (it == j.end()) {
    throw std::runtime_error("metadata.json (" + path + "): missing required key '" +
                             std::string(key) + "'");
  }
  return *it;
}

// Null-tolerant optional-string read. nlohmann's j.value("k", default)
// substitutes the default only when the key is absent; if the key is present
// but JSON null it throws type_error.302. Exporters emit null for unset
// provenance, so a null optional string must read as empty.
std::string opt_string(const json& j, const char* key) {
  auto it = j.find(key);
  if (it == j.end() || it->is_null() || !it->is_string()) return std::string();
  return it->get<std::string>();
}

torch::ScalarType parse_compute_dtype(const json& j, const std::string& path) {
  // base_precision_dtype lives under inference_settings. P4'.2: on any parse
  // difficulty THROW (the old code silently returned kFloat32, which would run a
  // float64 artifact in float32 -> wrong physics with no diagnostic).
  auto is_it = j.find("inference_settings");
  if (is_it == j.end() || !is_it->is_object()) {
    throw std::runtime_error("metadata.json (" + path +
                             "): missing inference_settings (cannot determine "
                             "base_precision_dtype)");
  }
  auto dt_it = is_it->find("base_precision_dtype");
  if (dt_it == is_it->end() || !dt_it->is_string()) {
    throw std::runtime_error("metadata.json (" + path +
                             "): missing/!string inference_settings."
                             "base_precision_dtype");
  }
  const std::string value = dt_it->get<std::string>();
  if (value.find("float64") != std::string::npos) return torch::kFloat64;
  if (value.find("float32") != std::string::npos) return torch::kFloat32;
  throw std::runtime_error("metadata.json (" + path +
                           "): unrecognized base_precision_dtype '" + value + "'");
}

torch::Tensor parse_double_array(const json& obj, const char* key) {
  auto it = obj.find(key);
  if (it == obj.end() || it->is_null()) return {};
  if (!it->is_array()) {
    throw std::runtime_error(std::string("metadata.json: key '") + key +
                             "' is not an array");
  }
  std::vector<double> values = it->get<std::vector<double>>();
  if (values.empty()) return {};
  return torch::tensor(values, torch::kFloat64);
}

}  // namespace

ArtifactMetadata load_artifact_metadata(const std::string& metadata_path) {
  const std::string text = read_file(metadata_path);
  json j;
  try {
    j = json::parse(text);
  } catch (const json::parse_error& e) {
    throw std::runtime_error("metadata.json (" + metadata_path +
                             "): JSON parse error: " + e.what());
  }

  ArtifactMetadata meta;

  // ---- P4'.1: schema version + provenance --------------------------------
  const bool allow_legacy = env_flag("UMA_ALLOW_LEGACY_METADATA");
  meta.metadata_version = j.value("metadata_version", 0);
  if (meta.metadata_version < 2 && !allow_legacy) {
    throw std::runtime_error(
        "metadata.json (" + metadata_path + "): metadata_version=" +
        std::to_string(meta.metadata_version) +
        " is pre-P4'.1 (expected >= 2). Re-export with the current exporter, or "
        "set UMA_ALLOW_LEGACY_METADATA=1 to load an old artifact at your own risk.");
  }
  if (meta.metadata_version >= 2 && j.contains("metadata_version") &&
      !j["metadata_version"].is_number_integer()) {
    throw std::runtime_error("metadata.json (" + metadata_path +
                             "): metadata_version must be an integer");
  }
  // opt_string (not j.value): null-tolerant, so a provenance field written as
  // JSON null reads empty instead of throwing (see opt_string above).
  meta.fairchem_version = opt_string(j, "fairchem_version");
  meta.torch_version = opt_string(j, "torch_version");
  meta.exporter_git_sha = opt_string(j, "exporter_git_sha");
  meta.checkpoint_sha256 = opt_string(j, "checkpoint_sha256");

  // ---- required core fields ----------------------------------------------
  meta.model_name = require(j, "model_name", metadata_path).get<std::string>();
  meta.task_name = require(j, "task_name", metadata_path).get<std::string>();
  meta.export_format = require(j, "export_format", metadata_path).get<std::string>();
  meta.cutoff = require(j, "cutoff", metadata_path).get<double>();
  meta.max_neighbors = require(j, "max_neighbors", metadata_path).get<int>();

  const json& et = require(j, "energy_task", metadata_path);
  meta.normalizer_mean = require(et, "normalizer_mean", metadata_path).get<double>();
  meta.normalizer_rmsd = require(et, "normalizer_rmsd", metadata_path).get<double>();
  meta.compute_dtype = parse_compute_dtype(j, metadata_path);
  meta.element_references = parse_double_array(et, "element_references");

  // ---- optional fields ----------------------------------------------------
  meta.checkpoint_path = opt_string(j, "checkpoint_path");
  meta.edge_ac_chunk = j.value("edge_ac_chunk", 0);
  meta.edge_pad_cap = j.value("edge_pad_cap", 0);
  meta.edge_pad_atom = j.value("edge_pad_atom", 0);
  meta.dd_halo_width = j.value("dd_halo_width", 0);
  // H4/H-11 (audit PART H): num_layers/dd_k for the DD ghost-shell depth check.
  meta.num_layers = j.value("num_layers", 0);
  meta.dd_k = j.value("dd_k", 0);

  // ---- P4'.3: read back what the exporter wrote and validate it ----------
  // edge_pad_cap must be a positive multiple of edge_ac_chunk when both are set
  // (the padding invariant the traced chunk loop relies on). A mismatch here is a
  // corrupt/hand-edited artifact -> hard error instead of a step-1 crash.
  if (meta.edge_pad_cap > 0 && meta.edge_ac_chunk > 0 &&
      (meta.edge_pad_cap % meta.edge_ac_chunk) != 0) {
    throw std::runtime_error(
        "metadata.json (" + metadata_path + "): edge_pad_cap (" +
        std::to_string(meta.edge_pad_cap) + ") is not a multiple of edge_ac_chunk (" +
        std::to_string(meta.edge_ac_chunk) + ")");
  }
  // world/rank sanity (present on GP artifacts). If present they must be coherent.
  if (j.contains("world") && j.contains("rank")) {
    const int world = j.value("world", 1);
    const int rank = j.value("rank", 0);
    if (world < 1 || rank < 0 || rank >= world) {
      throw std::runtime_error(
          "metadata.json (" + metadata_path + "): incoherent world/rank (world=" +
          std::to_string(world) + ", rank=" + std::to_string(rank) + ")");
    }
  }

  // Step 22 (N5.3). Absent or empty means the stock graph. A listed op must
  // have its schema linked into this binary.
  meta.nitro_fused = opt_string(j, "nitro_fused");
  meta.nitro_fused_layers = opt_string(j, "nitro_fused_layers");
  if (!meta.nitro_fused.empty()) {
    std::string cur;
    auto check_one = [&](const std::string& tok) {
      if (tok.empty()) return;
      const std::string qual = "uma_n5::" + tok;
      try {
        (void)c10::Dispatcher::singleton().findSchemaOrThrow(qual.c_str(), "");
      } catch (const std::exception&) {
        throw std::runtime_error("N53_REFUSE op=" + tok + " is not linked (" +
                                 metadata_path + ")");
      }
    };
    for (char c : meta.nitro_fused) {
      if (c == ',') {
        check_one(cur);
        cur.clear();
      } else if (c != ' ') {
        cur.push_back(c);
      }
    }
    check_one(cur);
  }
  std::cerr << "N53_FUSED requested=" << meta.nitro_fused << "\n" << std::flush;

  // Step 30 (N4-a). A folded artifact is valid for one composition only.
  if (j.contains("nitro_merge_mole") && j["nitro_merge_mole"].is_object()) {
    const auto& m = j["nitro_merge_mole"];
    meta.nitro_merge_mole = true;
    if (!m.contains("composition") || !m["composition"].is_object() ||
        m["composition"].empty()) {
      throw std::runtime_error("N4_REFUSE metadata.json (" + metadata_path +
                               "): nitro_merge_mole has no composition");
    }
    for (auto it = m["composition"].begin(); it != m["composition"].end(); ++it) {
      meta.merge_composition[std::stoi(it.key())] = it.value().get<long long>();
    }
    meta.merge_charge = m.value("charge", 0);
    meta.merge_spin = m.value("spin", 0);
    std::cerr << "N4_MERGE_MOLE composition_elements=" << meta.merge_composition.size()
              << " charge=" << meta.merge_charge << " spin=" << meta.merge_spin << "\n"
              << std::flush;
  }

  return meta;
}

}  // namespace uma
