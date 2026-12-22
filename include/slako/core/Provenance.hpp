// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <map>
#include <ostream>
#include <string>

namespace slako {

// Everything someone else needs to reproduce a record. This is the difference
// between "a number posted in an issue" and "a number a Kokkos developer can
// act on".
//
// Captured once per process and embedded in EVERY output line, not in a
// header: a result file must survive being cat'd together with one from
// another machine.
struct Provenance {
  std::string slako_version, git_sha, build_type;
  std::string cxx_compiler, cxx_flags;
  std::string kokkos_version, kokkos_kernels_version;
  // No hostname on purpose: result files are meant to be shared, and a machine
  // name identifies the site. cpu_model and exec_space say what is needed.
  std::string exec_space, cpu_model, timestamp_utc;
  // The GPU the kernels ran on, "none" for a host build: exec_space alone reads "HIP" on
  // an MI250X and on an MI300A. hsa_xnack because page migration changes AMD timings.
  std::string gpu_model, hsa_xnack;
  // OpenMP placement is not visible through Kokkos but changes results by
  // large factors on a dual-socket machine. Two runs at the same thread count,
  // one pinned and one not, must not be indistinguishable in the archive.
  std::string omp_num_threads, omp_proc_bind, omp_places;
  // Batch-job context, "(unset)" outside SLURM. Only fields that say how the
  // resources were requested; node names and the cluster name are left out for
  // the same reason as the hostname.
  std::string slurm_job_id, slurm_partition, slurm_cpus_per_task, slurm_ntasks;
  int concurrency = 0;   // threads as seen by Kokkos
  double llc_bytes = 0;  // 0 when undeterminable
  double flush_bytes = 0;

  static const Provenance& capture();
  std::map<std::string, std::string> as_map() const;
};

void print_provenance(std::ostream&, const Provenance&);

}  // namespace slako