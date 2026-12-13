"""Regression for layouts whose tokenizer merges text and the trailing newline."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def test_framed_terminal_newline_does_not_discard_instruction(tmp_path):
    source = (ROOT / "src/convert_unlock.cpp").read_text()
    begin = source.index("    int last_instruction_start(int maximum) const {")
    end = source.index("    // Record-oriented input", begin)
    unit = r"""
#include <algorithm>
#include <cassert>
#include <string>
#include <vector>

static bool llama_vocab_is_control(const void *, int) { return false; }
struct Mock {
    struct UserSpan {
        enum class Kind { none, inkling, chatml, plain } kind;
        int turn_start, content_start, content_end;
    };
    std::vector<int> prompt{0, 1, 2, 3, 4, 5, 6};
    std::vector<std::string> pieces;
    const void * vocab = nullptr;
    UserSpan span() const { return {UserSpan::Kind::chatml, 0, 1, 6}; }
    std::string piece(int i) const { return pieces.at(i); }
    static std::string ascii_lower(std::string s) { return s; } // Plain path not exercised.
""" + source[begin:end] + r"""
};
int main() {
    const auto start = [](std::string current, std::string last, int budget) {
        return Mock{{0,1,2,3,4,5,6},
                   {"user", "older", ".\n", "keep", std::move(current), std::move(last), "<end>"}}
                   .last_instruction_start(budget);
    };
    assert(start(" instruction", ".\n", 4) == 3); // Real tokenizer failure shape.
    assert(start(" instruction.", "\n", 4) == 3); // Standalone LF already worked.
    assert(start(" instruction", ".", 4) == 3); // No terminal LF.
    assert(start(" paragraph.\n", "follow-up", 4) == 5); // Real internal boundary remains.
    assert(start(" instruction", ".\n", 3) == 4); // Respect the unchanged maximum.
}
"""
    cpp = tmp_path / "layout.cpp"
    cpp.write_text(unit)
    binary = tmp_path / "layout"
    subprocess.run(["c++", "-std=c++17", "-pedantic-errors", str(cpp), "-o", str(binary)], check=True)
    subprocess.run([binary], check=True)
