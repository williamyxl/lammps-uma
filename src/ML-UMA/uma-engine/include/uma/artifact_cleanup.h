#pragma once

#include <string>

namespace uma {

struct CleanupResult {
  int files_removed = 0;
  int dirs_removed = 0;
  int failures = 0;
  bool skipped = false;
  std::string reason;
};

// True for a file name the exporters write into an artifact directory.
bool is_artifact_file_name(const std::string &name);

// Remove the files of one artifact directory that the exporters wrote, then the
// directory itself if that left it empty. Never recurses, never follows
// symlinks, never touches a file that is not an exporter output. A directory
// without metadata.json is not an artifact and is skipped. Does not throw.
CleanupResult cleanup_artifact_dir(const std::string &dir) noexcept;

// Per-rank directories of a graph-parallel artifact: <root>/w<world>/r<rank>.
std::string rank_artifact_dir(const std::string &root, int world, int rank);

// Remove <root>/w<world> when empty, then the root files and root if empty.
// Call after every rank has removed its own rank directory.
CleanupResult cleanup_artifact_root(const std::string &root, int world) noexcept;

}  // namespace uma
