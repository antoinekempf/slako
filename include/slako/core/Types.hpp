// SPDX-License-Identifier: CeCILL-B
#pragma once
#include <string>
#include <vector>

namespace slako {

using ordinal_t = int;
using size_type = int;
using scalar_t = double;

enum class Format { Csr, Bsr };

enum class Arith { Fp64 };

enum class Reorder { Natural, Rcm };

enum class SpmvAlgo { Default, FastSetup, Native, NativeMergePath };

std::string to_string(Format);
std::string to_string(Arith);
std::string to_string(Reorder);
std::string to_string(SpmvAlgo);

bool from_string(const std::string&, Format&);
bool from_string(const std::string&, Arith&);
bool from_string(const std::string&, Reorder&);
bool from_string(const std::string&, SpmvAlgo&);

std::vector<std::string> accepted_values(const std::string& axis);

}  // namespace slako