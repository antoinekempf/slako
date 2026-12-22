// SPDX-License-Identifier: CeCILL-B
#include <slako/core/Types.hpp>

#include <algorithm>
#include <map>

namespace slako {
namespace {

template <class E>
const std::map<E, std::string>& table();

template <>
const std::map<Format, std::string>& table() {
  static const std::map<Format, std::string> t{{Format::Csr, "csr"},
                                               {Format::Bsr, "bsr"},
                                               {Format::Sell, "sell"},
                                               {Format::Ell, "ell"},
                                               {Format::Bell, "bell"}};
  return t;
}

template <>
const std::map<Arith, std::string>& table() {
  static const std::map<Arith, std::string> t{
      {Arith::Fp64, "fp64"}, {Arith::Fp32, "fp32"}, {Arith::Mixed, "mixed"}};
  return t;
}

template <>
const std::map<VectorLayout, std::string>& table() {
  static const std::map<VectorLayout, std::string> t{{VectorLayout::Left, "left"},
                                                     {VectorLayout::Right, "right"}};
  return t;
}

template <>
const std::map<Schedule, std::string>& table() {
  static const std::map<Schedule, std::string> t{{Schedule::Static, "static"},
                                                 {Schedule::Dynamic, "dynamic"},
                                                 {Schedule::Balanced, "balanced"}};
  return t;
}

template <>
const std::map<IndexType, std::string>& table() {
  static const std::map<IndexType, std::string> t{{IndexType::Int32, "int32"},
                                                  {IndexType::Int64, "int64"}};
  return t;
}

template <>
const std::map<Reorder, std::string>& table() {
  static const std::map<Reorder, std::string> t{{Reorder::Natural, "natural"},
                                                {Reorder::Rcm, "rcm"},
                                                {Reorder::Random, "random"},
                                                {Reorder::Degree, "degree"}};
  return t;
}

template <>
const std::map<SpmvAlgo, std::string>& table() {
  static const std::map<SpmvAlgo, std::string> t{
      {SpmvAlgo::Default, "default"},
      {SpmvAlgo::FastSetup, "fast_setup"},
      {SpmvAlgo::Native, "native"},
      {SpmvAlgo::NativeMergePath, "native_merge_path"}};
  return t;
}

template <class E>
std::string enum_to_string(E e) {
  auto it = table<E>().find(e);
  return it == table<E>().end() ? "unknown" : it->second;
}

template <class E>
bool string_to_enum(const std::string& s, E& out) {
  for (const auto& kv : table<E>())
    if (kv.second == s) {
      out = kv.first;
      return true;
    }
  return false;
}

}  // namespace

std::string to_string(Format f) { return enum_to_string(f); }
std::string to_string(Arith a) { return enum_to_string(a); }
std::string to_string(IndexType i) { return enum_to_string(i); }
std::string to_string(VectorLayout l) { return enum_to_string(l); }
std::string to_string(Schedule s) { return enum_to_string(s); }
std::string to_string(Reorder r) { return enum_to_string(r); }
std::string to_string(SpmvAlgo a) { return enum_to_string(a); }

bool from_string(const std::string& s, Format& o) { return string_to_enum(s, o); }
bool from_string(const std::string& s, Arith& o) { return string_to_enum(s, o); }
bool from_string(const std::string& s, IndexType& o) { return string_to_enum(s, o); }
bool from_string(const std::string& s, VectorLayout& o) { return string_to_enum(s, o); }
bool from_string(const std::string& s, Schedule& o) { return string_to_enum(s, o); }
bool from_string(const std::string& s, Reorder& o) { return string_to_enum(s, o); }
bool from_string(const std::string& s, SpmvAlgo& o) { return string_to_enum(s, o); }

std::vector<std::string> accepted_values(const std::string& axis) {
  std::vector<std::string> v;
  auto collect = [&v](const auto& t) {
    for (const auto& kv : t) v.push_back(kv.second);
  };
  if (axis == "format")
    collect(table<Format>());
  else if (axis == "arith")
    collect(table<Arith>());
  else if (axis == "index_type")
    collect(table<IndexType>());
  else if (axis == "vector_layout")
    collect(table<VectorLayout>());
  else if (axis == "schedule")
    collect(table<Schedule>());
  else if (axis == "reorder")
    collect(table<Reorder>());
  else if (axis == "spmv_algorithm")
    collect(table<SpmvAlgo>());
  std::sort(v.begin(), v.end());
  return v;
}

}  // namespace slako