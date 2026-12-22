// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace slako {

template <class Base, class... Args>
class Registry {
 public:
  using creator_t = std::function<std::unique_ptr<Base>(Args...)>;

  static Registry& instance() {
    static Registry r;
    return r;
  }

  // Throws on a duplicate key rather than silently keeping the first
  // registration: a collision (copy-pasted SLAKO_REGISTER line, typo'd key)
  // must fail loudly at static-init time, not produce a registry entry that
  // quietly points at the wrong implementation.
  bool add(std::string key, std::string description, creator_t c) {
    const bool inserted =
        entries_.emplace(key, Entry{std::move(description), std::move(c)}).second;
    if (!inserted)
      throw std::runtime_error("slako: duplicate registration for '" + key + "'");
    return true;
  }

  std::unique_ptr<Base> create(const std::string& key, Args... args) const {
    auto it = entries_.find(key);
    if (it == entries_.end())
      throw std::runtime_error("slako: '" + key + "' is not registered. " + available());
    return it->second.creator(args...);
  }

  bool has(const std::string& key) const { return entries_.count(key) > 0; }

  std::vector<std::string> keys() const {
    std::vector<std::string> k;
    for (const auto& e : entries_) k.push_back(e.first);
    return k;
  }

  std::string available() const {
    std::string s = "Available: ";
    for (const auto& e : entries_) s += e.first + " (" + e.second.description + ") ";
    return s;
  }

 private:
  struct Entry {
    std::string description;
    creator_t creator;
  };
  std::map<std::string, Entry> entries_;
};

}  // namespace slako

#define SLAKO_CONCAT_(a, b) a##b
#define SLAKO_CONCAT(a, b) SLAKO_CONCAT_(a, b)
// The lambda is wrapped in a function named after the line rather than handed to add()
// directly: compiling for HIP, clang gives every lambda written at namespace scope in a
// file the same symbol, so all the names of the file would create the class registered
// last -- silently, with records labelled with the wrong kernel.
#define SLAKO_REGISTER(REGISTRY_T, KEY, DESC, LAMBDA)                                 \
  namespace {                                                                         \
  typename REGISTRY_T::creator_t::result_type SLAKO_CONCAT(slako_make_, __LINE__)() { \
    return (LAMBDA)();                                                                \
  }                                                                                   \
  const bool SLAKO_CONCAT(slako_reg_, __LINE__) =                                     \
      REGISTRY_T::instance().add(KEY, DESC, &SLAKO_CONCAT(slako_make_, __LINE__));    \
  }
