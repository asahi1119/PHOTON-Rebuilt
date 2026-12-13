"""Check the archive/exact-window split without downloading a model."""
import os
from pathlib import Path
import shlex
import subprocess

SRC = Path(__file__).resolve().parents[1] / "src" / "convert_unlock.cpp"


def test_record_bridge_requires_tokens_on_both_sides(tmp_path):
    source = SRC.read_text(encoding="utf-8")
    loop = source.split("int bridge = cutoff;", 1)[1].split("const bool focused_reference", 1)[0]
    policy = source.split("const auto excluded = [&](const Record & record) {", 1)[1].split("};", 1)[0]
    probe = tmp_path / "bridge.cpp"
    probe.write_text(
        """
#include <cassert>
#include <vector>
struct Record { int start, end; bool excluded; bool suffix_excluded = false; };
static int restore(int cutoff, std::vector<Record> records, bool suffix_policy = false) {
    const int limit = 32;
    int remaining = 4 * limit;
    int bridge = cutoff;
    const auto excluded = [&](const Record & record) {
"""
        + policy
        + "};\n"
        + loop
        + """
    assert(4 * limit - remaining == cutoff - bridge);
    return bridge;
}
int main() {
    assert(restore(10, {{10, 26, false}}) == 10);
    assert(restore(11, {{10, 26, false}}) == 10);
    assert(restore(25, {{10, 26, false}}) == 10);
    assert(restore(26, {{10, 26, false}}) == 26);
    assert(restore(25, {{10, 26, true}}) == 25);
    assert(restore(25, {{10, 26, false, true}}, true) == 25);
    assert(restore(25, {{10, 26, false, true}}, false) == 10);
    assert(restore(40, {{1, 55, false}}) == 40);
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "bridge"
    subprocess.run(
        [*shlex.split(os.environ.get("CXX", "c++")), "-std=c++17", str(probe), "-o", str(binary)],
        check=True,
    )
    subprocess.run([binary], check=True)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        test_record_bridge_requires_tokens_on_both_sides(Path(directory))
