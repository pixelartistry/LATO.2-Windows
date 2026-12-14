"""Source fixes so the CUDA extensions compile with MSVC + nvcc on Windows. Safe to run twice.

  python patch_ext.py <folder with the FlexGEMM and TRELLIS.2 clones>

o_voxel (TRELLIS.2)
  - narrowing conversions in braced initialiser lists (MSVC treats them as errors)
  - the GNU-only 'd' suffix on floating point literals
  - nvcc + MSVC cannot parse torch/extension.h of torch 2.11 ("'std': ambiguous symbol" in compiled_autograd.h);
    the CUDA translation units only need ATen, so they get a lighter include
FlexGEMM
  - a dependent template call that MSVC only accepts with the 'template' keyword
"""
import sys
from pathlib import Path

EXT = Path(sys.argv[1]).resolve()
OV = EXT / "TRELLIS.2" / "o-voxel" / "src"
FG = EXT / "FlexGEMM" / "flex_gemm" / "kernels" / "cuda" / "spconv"

EDITS = {
    OV / "io/svo.cpp": [("{svo.size()}", "{(int64_t)svo.size()}"), ("{codes.size()}", "{(int64_t)codes.size()}")],
    OV / "io/filter_neighbor.cpp": [("torch::zeros({N, C}", "torch::zeros({(int64_t)N, (int64_t)C}")],
    OV / "io/filter_parent.cpp": [("torch::zeros({N_leaf, C}", "torch::zeros({(int64_t)N_leaf, (int64_t)C}")],
    OV / "convert/flexible_dual_grid.cpp": [("1e-6d", "1e-6"), ("0.0d", "0.0")],
    FG / "sparse_neighbor_map.cu": [("expanded_keys.data_ptr<T>(),", "expanded_keys.template data_ptr<T>(),")],
}
LITE = '''#pragma once
#ifdef __CUDACC__
// nvcc cannot parse torch 2.11's full <torch/extension.h> (compiled_autograd.h); the CUDA files only need ATen.
#include <ATen/ATen.h>
namespace torch {
using namespace at;
constexpr auto kUInt8 = at::kByte;
constexpr auto kInt8 = at::kChar;
constexpr auto kInt16 = at::kShort;
constexpr auto kInt32 = at::kInt;
constexpr auto kInt64 = at::kLong;
constexpr auto kFloat16 = at::kHalf;
constexpr auto kFloat32 = at::kFloat;
constexpr auto kFloat64 = at::kDouble;
}
#else
#include <torch/extension.h>
#endif
'''
LITE_USERS = ["hash/api.h", "hash/hash.cu", "serialize/api.cu", "serialize/api.h", "rasterize/api.h"]


def main():
    for path, reps in EDITS.items():
        text = path.read_text(encoding="utf-8")
        for old, new in reps:
            n = text.count(old)
            text = text.replace(old, new)
            print(f"{path.relative_to(EXT)}: {old!r} x{n}")
        path.write_text(text, encoding="utf-8")
    (OV / "torch_lite.h").write_text(LITE, encoding="utf-8")
    for rel in LITE_USERS:
        path = OV / rel
        text = path.read_text(encoding="utf-8")
        n = text.count("#include <torch/extension.h>")
        path.write_text(text.replace("#include <torch/extension.h>", '#include "../torch_lite.h"'), encoding="utf-8")
        print(f"{path.relative_to(EXT)}: torch_lite include x{n}")


if __name__ == "__main__":
    main()
