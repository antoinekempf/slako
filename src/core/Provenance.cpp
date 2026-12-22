// SPDX-License-Identifier: CeCILL-B
#include <slako/core/Provenance.hpp>

#include <slako_git_sha.h>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <istream>
#include <sstream>

#include <Kokkos_Core.hpp>

#include <slako/engine/Runner.hpp>

namespace slako {
namespace {

// First value of `key:` in a "key : value" listing, or "" when absent.
std::string field_value(std::istream& in, const std::string& key) {
  std::string line;
  while (std::getline(in, line))
    if (line.rfind(key, 0) == 0) {
      const auto pos = line.find(':');
      if (pos != std::string::npos && pos + 2 <= line.size()) return line.substr(pos + 2);
    }
  return "";
}

std::string read_cpu_model() {
#ifdef __APPLE__
  char buf[256];
  size_t len = sizeof(buf);
  if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0) return buf;
  return "unknown";
#else
  // x86 Linux: /proc/cpuinfo carries a "model name". aarch64 Linux does not
  // (only "CPU part" codes), so fall back to lscpu, which resolves a name.
  std::ifstream f("/proc/cpuinfo");
  std::string name = field_value(f, "model name");
  if (!name.empty()) return name;

  if (FILE* p = popen("lscpu 2>/dev/null", "r")) {
    std::string out;
    char chunk[256];
    while (fgets(chunk, sizeof(chunk), p)) out += chunk;
    pclose(p);
    std::istringstream is(out);
    name = field_value(is, "Model name");
    // lscpu pads after the colon: strip leading blanks.
    name.erase(0, name.find_first_not_of(' '));
    if (!name.empty()) return name;
  }
  return "unknown";
#endif
}

std::string utc_now() {
  const std::time_t t = std::time(nullptr);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
  return buf;
}

// Name of the device Kokkos uses, "none" on a host build.
std::string read_gpu_model() {
#if defined(KOKKOS_ENABLE_HIP)
  hipDeviceProp_t prop;
  if (hipGetDeviceProperties(&prop, Kokkos::HIP().hip_device()) != hipSuccess)
    return "unknown";
  return std::string(prop.name) + " (" + prop.gcnArchName + ")";
#elif defined(KOKKOS_ENABLE_CUDA)
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, Kokkos::Cuda().cuda_device()) != cudaSuccess)
    return "unknown";
  return prop.name;
#elif defined(KOKKOS_ENABLE_SYCL)
  return "unknown";
#else
  return "none";
#endif
}

std::string env_or_unset(const char* name) {
  const char* v = std::getenv(name);
  return v ? v : "(unset)";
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
    x.gpu_model = read_gpu_model();
    x.hsa_xnack = env_or_unset("HSA_XNACK");
    x.timestamp_utc = utc_now();
#ifdef _SC_LEVEL3_CACHE_SIZE
    // glibc-specific: not declared on non-Linux libcs (e.g. macOS). llc_bytes
    // is documented as "0 when undeterminable" precisely for this case.
    x.llc_bytes = static_cast<double>(sysconf(_SC_LEVEL3_CACHE_SIZE));
#else
    x.llc_bytes = 0.0;
#endif
    x.flush_bytes = static_cast<double>(flush_buffer_bytes());
    x.omp_proc_bind = env_or_unset("OMP_PROC_BIND");
    x.omp_places = env_or_unset("OMP_PLACES");
    x.omp_num_threads = env_or_unset("OMP_NUM_THREADS");
    x.slurm_job_id = env_or_unset("SLURM_JOB_ID");
    x.slurm_partition = env_or_unset("SLURM_JOB_PARTITION");
    x.slurm_cpus_per_task = env_or_unset("SLURM_CPUS_PER_TASK");
    x.slurm_ntasks = env_or_unset("SLURM_NTASKS");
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
          {"gpu_model", gpu_model},
          {"hsa_xnack", hsa_xnack},
          {"timestamp_utc", timestamp_utc},
          {"concurrency", std::to_string(concurrency)},
          {"omp_num_threads", omp_num_threads},
          {"omp_proc_bind", omp_proc_bind},
          {"omp_places", omp_places},
          {"slurm_job_id", slurm_job_id},
          {"slurm_partition", slurm_partition},
          {"slurm_cpus_per_task", slurm_cpus_per_task},
          {"slurm_ntasks", slurm_ntasks},
          {"llc_bytes", std::to_string(llc_bytes)},
          {"flush_bytes", std::to_string(flush_bytes)}};
}

void print_provenance(std::ostream& os, const Provenance& p) {
  for (const auto& kv : p.as_map()) os << kv.first << ": " << kv.second << '\n';
}

}  // namespace slako