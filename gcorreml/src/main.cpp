// gcorreml: entry. The LD folder (--eigen) decides the model [PI's call]: when it holds off-diagonal
// blocks H_<i>_<j>.bin the full cross-block LD fit runs (gcorreml_full), otherwise the
// diagonal-block fit (gcorreml_block). The choice and its reason are printed.
#include <filesystem>
#include <regex>
#include "run_block.hpp"
#include "run_full.hpp"

int main(int argc, char** argv) {
  std::string dir;
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--eigen") dir = argv[i + 1];
  if (dir.empty()) return gcorreml_block::run(argc, argv);  // prints the usage
  const std::regex h("H_[0-9]+_[0-9]+\\.bin");
  std::string found;
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator(dir, ec))
    if (std::regex_match(e.path().filename().string(), h)) { found = e.path().filename().string(); break; }
  if (!found.empty()) {
    std::cerr << "gcorreml: " << dir << " holds cross-block LD (" << found << ") -> gcorreml_full\n";
    return gcorreml_full::run(argc, argv);
  }
  std::cerr << "gcorreml: " << dir << " holds no H_<i>_<j>.bin -> gcorreml_block (diagonal LD blocks only)\n";
  return gcorreml_block::run(argc, argv);
}
