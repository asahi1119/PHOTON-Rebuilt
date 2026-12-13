"""Exercise the actual record selector without a model: python tests/recall_suffix.py /path/to/llama.cpp."""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
source = (Path(sys.argv[2]) if len(sys.argv) > 2 else root / "src/convert_unlock.cpp").read_text()
start = source.index("class PromptRecall {")
code = source[start:source.index("\n};", start) + 3]
vendor = Path(sys.argv[1]) / "vendor"
preamble = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <regex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <nlohmann/json.hpp>
using json = nlohmann::json;
using llama_token = int;
constexpr int LLAMA_TOKEN_NULL = -1;
struct RenderedUserSpan { int begin = 0, end = 0; };
using llama_vocab = std::vector<std::string>;
static bool llama_vocab_is_control(const llama_vocab *, int) { return false; }
static int llama_tokenize(const llama_vocab *, const char *, size_t, int *, int, bool, bool) { return 0; }
static int llama_token_to_piece(const llama_vocab * v, int id, char * dst, size_t cap, int, bool) {
    const auto & s = v->at(id);
    if (s.size() > cap) return -int(s.size());
    if (!s.empty()) std::memcpy(dst, s.data(), s.size());
    return int(s.size());
}
static unsigned lowest_bit(uint32_t x) { return __builtin_ctz(x); }
"""
test = r"""
static std::string decode(const llama_vocab & vocab, const std::vector<int> & ids) {
    std::string out;
    for (auto id : ids) out += vocab.at(id);
    return out;
}
static void check(const char * live_heading, const char * decoy_heading, bool improved) {
    llama_vocab vocab;
    std::vector<int> prompt;
    const auto add = [&](std::initializer_list<std::string> parts) {
        for (const auto & part : parts) {
            prompt.push_back(static_cast<int>(vocab.size()));
            vocab.push_back(part);
        }
    };
    add({decoy_heading, ":", " active", " seal", " code", " 742", ".\n"});
    add({live_heading, ":", " registry", " seal", " code", " 286", ".\n"});
    add({"Filler", ":", " nothing", " else", " recorded", ".\n"});
    const int cutoff = static_cast<int>(prompt.size());
    add({"What", " is", " the", " active", " seal", " code", "?", " Ignore", " the",
         " training", " examples", ".", " Reply", " with", " digits", ".\n"});
    PromptRecall before(&vocab, prompt, 8), after(&vocab, prompt, 8);
    auto base = before.retrieve_records(cutoff, false);
    auto got = after.retrieve_records(cutoff);
    const auto text = decode(vocab, got);
    assert(decode(vocab, base).find("742") != std::string::npos);
    assert(got.size() <= base.size());
    assert(text.size() <= decode(vocab, base).size());
    if (improved) {
        assert(text.find("286") != std::string::npos);
        assert(text.find("742") == std::string::npos);
    } else {
        assert(got == base && before.restored() == after.restored());
    }
}
int main() {
    check("Live", "Training example only", true);
    check("Official certified operational register with long heading", "Training example only", false);
    check("Live", "Only training example", false);
    check("Live", "Training example only appendix", false);
    std::cout << "4/4 bounded recall controls passed\n";
}
"""
with tempfile.TemporaryDirectory() as name:
    work = Path(name)
    (work / "unit.cpp").write_text(preamble + code + test)
    subprocess.run(["c++", "-std=c++17", "-pedantic-errors", "-I", str(vendor), str(work / "unit.cpp"),
                    "-o", str(work / "unit")], check=True)
    subprocess.run([str(work / "unit")], check=True)
