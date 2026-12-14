# LATO.2 on Windows

This is a fork of [LoHhhha/LATO.2](https://github.com/LoHhhha/LATO.2) that installs and runs on Windows with an NVIDIA GPU.
The model, the weights and the method are the work of the LATO.2 authors. This fork only adds what Windows needs:
an installer, a few source fixes and a one-line command for mesh-to-mesh retopology.

LATO.2 turns a dense mesh (for example the output of an image-to-3D model) into a low-poly mesh with a vertex count you choose.

![LATO.2 retopology of a 300k-triangle character at about 8.5k triangles](windows/example_retopo.jpg)

*A 300k-triangle AI-generated character, retopologised with a target of 5,000 vertices and then repaired in Blender (8,557 triangles).*

## What you need

- Windows 10 or 11, 64-bit
- An NVIDIA GPU with a current driver. Tested on an RTX 5080 (16 GB).
- [uv](https://docs.astral.sh/uv/) and [Git for Windows](https://git-scm.com/download/win)
- About 12 GB of free disk space (Python environment, weights, DINOv2)

You do not need Visual Studio, the CUDA Toolkit or conda for the normal install.

## Install

```bat
winget install --id=astral-sh.uv -e
git clone https://github.com/pixelartistry/LATO.2-Windows.git
cd LATO.2-Windows
.\install_windows.bat
```

The installer:

1. creates `.venv` with Python 3.10,
2. installs PyTorch 2.11.0 for CUDA 12.8 and the Python packages in `windows\requirements.txt`,
3. downloads four prebuilt CUDA extension wheels (nvdiffrast, CuMesh, FlexGEMM, o_voxel) from this repo's release page,
4. downloads the LATO.2 checkpoints (about 3.3 GB) from [Hugging Face](https://huggingface.co/0x4c48/LATO.2) into `ckpt\`,
5. runs an import test.

The first retopology run also downloads DINOv2 (about 1.2 GB) into `ckpt\dinov2`.

### Building the extensions yourself

The prebuilt wheels only fit Python 3.10 with PyTorch 2.11.0 + cu128. To compile them on your machine instead:

```bat
.\install_windows.bat build
```

This needs Visual Studio 2022 Build Tools (C++ workload) and CUDA Toolkit 12.8. The sources are cloned into `windows\_ext`,
patched by `windows\patch_ext.py` and built into `windows\_wheels`.

## Use

```bat
.\retopo.bat <mesh file or folder> [vertex count] [output folder]
```

```bat
.\retopo.bat assets\example_mesh\spaceman.glb 2000
.\retopo.bat D:\models\my_character.glb 5000 D:\models\retopo
```

- Vertex count: default 2000, LATO.2 accepts 200 to 5000.
- Output folder: default `outputs\retopo`.
- Result: `<name>_pred.obj` (the low-poly mesh), plus `<name>_render.png` (the reference image LATO.2 rendered) and the log `retopo.log`.

`retopo.bat` wraps `scripts\e2e_inference.py`. All options of the original scripts are described in the
[original readme](readme.md). If you call those scripts directly on Windows, set `ATTN_BACKEND=xformers` and
`--num_workers 0`, and note that the process does not exit by itself after the line `done:` (press Ctrl+C).

## What to expect

Measured on an RTX 5080 with a 300k-triangle character:

| Target vertices | Result | Open holes | Time |
|---|---|---|---|
| 2,500 | 2,786 vertices, 5,499 triangles | 4 | 95 s |
| 5,000 | 4,565 vertices, 8,990 triangles | 9 | 71 s |

- The output is triangles, not quads.
- The vertex count is a target, not an exact number.
- The mesh usually has a few small holes and loose islands. They can be fixed in Blender (fill holes, delete loose parts,
  recalculate normals).
- The output has no UVs or textures. Bake them from the dense mesh afterwards.

## What this fork changes

| File | Change |
|---|---|
| `dataset/mesh_render.py` | Open3D has no headless `OffscreenRenderer` on Windows. The reference image is rendered through a hidden window instead, and the object mask comes from the background colour because the depth readback hangs. |
| `modules/sparse/attention/sdpa_ops.py` (new) and the three attention files next to it | The sparse attention runs on PyTorch's own `scaled_dot_product_attention`. flash-attn has no Windows wheel and xformers 0.0.35 has no attention kernel for RTX 50 cards. |
| `windows/patch_ext.py` | Compile fixes for o_voxel (TRELLIS.2) and FlexGEMM with MSVC + nvcc. Only used by `install_windows.bat build`. |
| `install_windows.bat`, `windows/install.py`, `retopo.bat`, `windows/retopo.py` | Installer and run wrapper. |

Linux behaviour is unchanged: the renderer patch only applies on Windows.

## Tested and not tested

- Tested: mesh-to-mesh retopology (`e2e_inference.py`) on Windows 11, RTX 5080, driver for CUDA 12.8.
- Not tested: image-to-mesh (`image_e2e_inference.py`), the single-stage scripts, training, other GPU generations, AMD and Intel GPUs.

## Licences and credits

- LATO.2 code: MIT, © LATO.2 authors. See [LICENSE](LICENSE). Please cite their work, see the [original readme](readme.md).
- LATO.2 weights: see the [model page](https://huggingface.co/0x4c48/LATO.2) for their terms.
- The release wheels are builds of these projects:
  - [nvdiffrast](https://github.com/NVlabs/nvdiffrast) 0.4.0, Nvidia Source Code License (1-Way Commercial): **research and evaluation use only**. The licence text is inside the wheel.
  - [CuMesh](https://github.com/JeffreyXiang/CuMesh), MIT
  - [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM), MIT
  - o_voxel from [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), MIT
- DINOv2: Apache 2.0, Meta.

Windows port by [PixelArtistry](https://pixel-artistry.com).
