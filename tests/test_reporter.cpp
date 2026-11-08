// SPDX-License-Identifier: CeCILL-B
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include <Kokkos_Core.hpp>
#include <slako/engine/Reporter.hpp>

namespace {

slako::RunRecord record() {
  slako::RunRecord r;
  r.experiment = "t";
  r.matrix_id = "m";
  r.kernel = "spmv";
  r.cost = {2.0e6, 1.0e6, 2.0e6};
  for (double s : {0.001, 0.002, 0.003, 0.010}) r.samples.add(s);  // median 0.0025
  return r;
}

std::string written(const std::string& path, const std::string& statistic) {
  std::remove(path.c_str());
  {
    auto rep = slako::make_jsonl_reporter(path, statistic);
    rep->write(record());
  }
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

int main(int argc, char** argv) {
  // Provenance::capture() asks Kokkos which execution space is in use.
  Kokkos::ScopeGuard guard(argc, argv);
  // measure.statistic must reach the output: it used to be validated and then
  // ignored, so asking for `min` silently reported the median.
  const std::string med = written("test_reporter_median.jsonl", "median");
  const std::string min = written("test_reporter_min.jsonl", "min");
  assert(med.find("\"statistic\":\"median\"") != std::string::npos);
  assert(med.find("\"time_s\":0.0025") != std::string::npos);
  assert(min.find("\"statistic\":\"min\"") != std::string::npos);
  assert(min.find("\"time_s\":0.001") != std::string::npos);
  // The derived rate follows the chosen statistic: 2e6 flops / 1 ms = 2 GFLOP/s.
  assert(min.find("\"gflops\":2.0") != std::string::npos);

  // The console table agrees with the file.
  std::ostringstream os;
  slako::make_console_reporter(os, "min")->write(record());
  assert(os.str().find("1.000") != std::string::npos);  // 1 ms
  assert(os.str().find("2.500") == std::string::npos);

  // One row must tell apart two points that differ only by kernel or ordering.
  auto a = record(), b = record();
  a.kernel = "spmv";
  b.kernel = "spmv_simd";
  a.config = {{"reorder", "natural"}};
  b.config = {{"reorder", "rcm"}};
  std::ostringstream tab;
  auto rep = slako::make_console_reporter(tab);
  rep->write(a);
  rep->write(b);
  assert(tab.str().find("spmv_simd") != std::string::npos);
  assert(tab.str().find("natural") != std::string::npos);
  assert(tab.str().find("rcm") != std::string::npos);

  std::remove("test_reporter_median.jsonl");
  std::remove("test_reporter_min.jsonl");
  std::cout << "reporter: ok\n";
  return 0;
}
