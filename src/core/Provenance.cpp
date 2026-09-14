// SPDX-License-Identifier: BSD-3-Clause
#include <slako/core/Provenance.hpp>

#include <unistd.h>
#include <ctime>
#include <fstream>
#include <sstream>
#include <cstdlib>

#include <Kokkos_Core.hpp>

#include <slako/engine/Runner.hpp>

namespace slako {
namespace {

std::string read_cpu_model() {
  std::ifstream f("/proc/cpuinfo");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("model name", 0) == 0) {
      const auto pos = line.find(':');
      if (pos != std::string::npos) return line.substr(pos + 2);
    }
  return "unknown";
}

std::string utc_now() {
  const std::time_t t = std::time(nullptr);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
  return buf;
}

std::string host() {
  char buf[256];
  return (gethostname(buf, sizeof(buf)) == 0) ? buf : "unknown";
}

}  // namespace

const Provenance& Provenance::capture() {
  static const Provenance p = [] {
    Provenance x;
    x.slako_version = SLAKO_VERSION;
    x.git_sha = SLAKO_GIT_SHA;
    x.build_type = SLAKO_BUILD_TYPE;
    x.cxx_compiler = SLAKO_CXX_COMPILER;
    x.cxx_flags = SLAKO_CXX_FLAGS;
    x.kokkos_version = SLAKO_KOKKOS_VERSION;
    x.kokkos_kernels_version = SLAKO_KOKKOSKERNELS_VERSION;
    x.exec_space = Kokkos::DefaultExecutionSpace::name();
    x.concurrency = Kokkos::DefaultExecutionSpace().concurrency();
    x.cpu_model = read_cpu_model();
    x.hostname = host();
    x.timestamp_utc = utc_now();
#ifdef _SC_LEVEL3_CACHE_SIZE
    // glibc-specific: not declared on non-Linux libcs (e.g. macOS). llc_bytes
    // is documented as "0 when undeterminable" precisely for this case.
    x.llc_bytes = static_cast<double>(sysconf(_SC_LEVEL3_CACHE_SIZE));
#else
    x.llc_bytes = 0.0;
#endif
    x.flush_bytes = static_cast<double>(flush_buffer_bytes());
    x.omp_proc_bind = getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "(unset)";
    x.omp_places    = getenv("OMP_PLACES")    ? getenv("OMP_PLACES")    : "(unset)";
    x.omp_num_threads = getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "(unset)";
    return x;
  }();
  return p;
}

std::map<std::string, std::string> Provenance::as_map() const {
  return {{"slako_version", slako_version},
          {"git_sha", git_sha},
          {"build_type", build_type},
          {"cxx_compiler", cxx_compiler},
          {"cxx_flags", cxx_flags},
          {"kokkos_version", kokkos_version},
          {"kokkos_kernels_version", kokkos_kernels_version},
          {"exec_space", exec_space},
          {"cpu_model", cpu_model},
          {"hostname", hostname},
          {"timestamp_utc", timestamp_utc},
          {"concurrency", std::to_string(concurrency)},
          {"omp_num_threads", omp_num_threads},
          {"omp_proc_bind", omp_proc_bind},
          {"omp_places", omp_places},
          {"llc_bytes", std::to_string(llc_bytes)},
          {"flush_bytes", std::to_string(flush_bytes)}};
}

void print_provenance(std::ostream& os, const Provenance& p) {
  for (const auto& kv : p.as_map()) os << kv.first << ": " << kv.second << '\n';
}

}  // namespace slako