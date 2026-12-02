#include "uma/artifact_cleanup.h"

#include <cctype>
#include <filesystem>
#include <string>
#include <system_error>

namespace fs = std::filesystem;

namespace uma {
namespace {

bool all_digits(const std::string &s, std::size_t from, std::size_t to)
{
  if (to <= from) return false;
  for (std::size_t i = from; i < to; ++i)
    if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
  return true;
}

bool starts_with(const std::string &s, const char *p)
{
  return s.compare(0, std::char_traits<char>::length(p), p) == 0;
}

bool ends_with(const std::string &s, const char *p)
{
  const std::size_t n = std::char_traits<char>::length(p);
  return s.size() >= n && s.compare(s.size() - n, n, p) == 0;
}

bool is_real_dir(const fs::path &p)
{
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(p, ec);
  return !ec && fs::is_directory(st);
}

void remove_files(const fs::path &dir, CleanupResult &r)
{
  std::error_code ec;
  fs::directory_iterator it(dir, ec);
  if (ec) {
    ++r.failures;
    return;
  }
  for (const fs::directory_iterator end; it != end; it.increment(ec)) {
    if (ec) {
      ++r.failures;
      return;
    }
    std::error_code sec;
    const fs::file_status st = it->symlink_status(sec);
    if (sec || !fs::is_regular_file(st)) continue;
    if (!is_artifact_file_name(it->path().filename().string())) continue;
    std::error_code rec;
    if (fs::remove(it->path(), rec) && !rec)
      ++r.files_removed;
    else
      ++r.failures;
  }
}

void remove_if_empty(const fs::path &dir, CleanupResult &r)
{
  std::error_code ec;
  if (!is_real_dir(dir) || !fs::is_empty(dir, ec) || ec) return;
  if (fs::remove(dir, ec) && !ec)
    ++r.dirs_removed;
  else
    ++r.failures;
}

}  // namespace

bool is_artifact_file_name(const std::string &name)
{
  static const char *kExact[] = {
      "metadata.json",       "model_traced.pt",        "model_edgedeg_chunk.pt",
      "export_report.json",  "block_export_report.json", "shard_export_report.json",
      "model_mp_export.json",
  };
  for (const char *e : kExact)
    if (name == e) return true;
  for (const char *p : {"model_block_", "model_chunk_"})
    if (starts_with(name, p) && ends_with(name, ".pt") &&
        all_digits(name, std::char_traits<char>::length(p), name.size() - 3))
      return true;
  if (starts_with(name, "model_mp_w") && ends_with(name, ".pt")) return true;
  return false;
}

CleanupResult cleanup_artifact_dir(const std::string &dir) noexcept
{
  CleanupResult r;
  try {
    const fs::path p(dir);
    if (dir.empty() || !is_real_dir(p)) {
      r.skipped = true;
      r.reason = "not a directory";
      return r;
    }
    std::error_code ec;
    if (!fs::is_regular_file(fs::symlink_status(p / "metadata.json", ec)) || ec) {
      r.skipped = true;
      r.reason = "no metadata.json";
      return r;
    }
    remove_files(p, r);
    remove_if_empty(p, r);
  } catch (...) {
    ++r.failures;
  }
  return r;
}

std::string rank_artifact_dir(const std::string &root, int world, int rank)
{
  return root + "/w" + std::to_string(world) + "/r" + std::to_string(rank);
}

CleanupResult cleanup_artifact_root(const std::string &root, int world) noexcept
{
  CleanupResult r;
  try {
    const fs::path p(root);
    if (root.empty() || !is_real_dir(p)) {
      r.skipped = true;
      r.reason = "not a directory";
      return r;
    }
    remove_if_empty(p / ("w" + std::to_string(world)), r);
    std::error_code ec;
    if (fs::is_regular_file(fs::symlink_status(p / "metadata.json", ec)) && !ec) {
      remove_files(p, r);
      remove_if_empty(p, r);
    }
  } catch (...) {
    ++r.failures;
  }
  return r;
}

}  // namespace uma
