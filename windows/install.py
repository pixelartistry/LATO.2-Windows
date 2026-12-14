"""Windows installer for LATO.2. Run it through install_windows.bat, not directly.

  install_windows.bat          install with the prebuilt CUDA extension wheels from the GitHub release
  install_windows.bat build    compile the four CUDA extensions yourself (needs VS 2022 Build Tools + CUDA Toolkit 12.8)

Set LATO2_WHEEL_DIR to a folder with the four wheels to install from there instead of downloading them.
"""
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIN = ROOT / "windows"
EXT = WIN / "_ext"
WHEELS = WIN / "_wheels"
PY = sys.executable

TORCH = ["torch==2.11.0", "torchvision==0.26.0", "--index-url", "https://download.pytorch.org/whl/cu128"]
SCATTER = ["torch-scatter==2.1.2", "-f", "https://data.pyg.org/whl/torch-2.11.0+cu128.html", "--only-binary", "torch-scatter"]
RELEASE = "https://github.com/pixelartistry/LATO.2-Windows/releases/download/v1.0-win"
WHEEL_FILES = [
    "nvdiffrast-0.4.0-cp310-cp310-win_amd64.whl",
    "cumesh-0.0.1-cp310-cp310-win_amd64.whl",
    "flex_gemm-1.0.0-cp310-cp310-win_amd64.whl",
    "o_voxel-0.0.1-cp310-cp310-win_amd64.whl",
]
# name, git url, commit or tag, folder to build inside the clone
SOURCES = [
    ("nvdiffrast", "https://github.com/NVlabs/nvdiffrast.git", "v0.4.0", "."),
    ("CuMesh", "https://github.com/JeffreyXiang/CuMesh.git", "12289e1", "."),
    ("FlexGEMM", "https://github.com/JeffreyXiang/FlexGEMM.git", "6dd94a8", "."),
    ("TRELLIS.2", "https://github.com/microsoft/TRELLIS.2.git", "75fbf01", "o-voxel"),
]


def run(cmd, **kw):
    print(">", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def uv_install(*args):
    run(["uv", "pip", "install", "--python", PY, *args])


def step(text):
    print(f"\n=== {text}", flush=True)


def clone(name, url, rev, sub):
    dst = EXT / name
    if not dst.exists():
        if name == "TRELLIS.2":  # only the o-voxel folder is needed
            run(["git", "clone", "-q", "--filter=blob:none", "--sparse", "--no-checkout", url, dst])
            run(["git", "-C", dst, "sparse-checkout", "set", "o-voxel"])
        else:
            run(["git", "clone", "-q", "--no-checkout", url, dst])
        run(["git", "-C", dst, "checkout", "-q", rev])
        run(["git", "-C", dst, "submodule", "update", "--init", "--recursive", "--depth", "1"])
    return dst / sub


def build_wheels():
    if not os.environ.get("VSCMD_VER"):
        sys.exit("The MSVC environment is not set. Start this through: install_windows.bat build")
    cuda = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not cuda or not (Path(cuda) / "bin" / "nvcc.exe").exists():
        sys.exit("CUDA Toolkit not found (CUDA_PATH is not set or has no bin\\nvcc.exe). Install CUDA Toolkit 12.8.")
    env = dict(os.environ, CUDA_HOME=cuda, CUDA_PATH=cuda, DISTUTILS_USE_SDK="1")
    EXT.mkdir(exist_ok=True)
    WHEELS.mkdir(exist_ok=True)
    srcs = [clone(*s) for s in SOURCES]
    run([PY, WIN / "patch_ext.py", EXT])
    for src, wheel in zip(srcs, WHEEL_FILES):
        if list(WHEELS.glob(wheel.split("-")[0] + "-*.whl")):
            print("already built:", wheel.split("-")[0])
            continue
        step(f"building {src}")
        run([PY, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps", "-w", WHEELS, src], env=env)


def fetch_wheels():
    local = os.environ.get("LATO2_WHEEL_DIR")
    if local:
        return Path(local)
    WHEELS.mkdir(exist_ok=True)
    for f in WHEEL_FILES:
        dst = WHEELS / f
        if not dst.exists():
            print("downloading", f, flush=True)
            urllib.request.urlretrieve(f"{RELEASE}/{f}", dst)
    return WHEELS


def main():
    build = len(sys.argv) > 1 and sys.argv[1].lower() == "build"
    if sys.version_info[:2] != (3, 10):
        sys.exit("This install needs Python 3.10 (the prebuilt wheels are cp310).")

    step("PyTorch 2.11.0 + CUDA 12.8")
    uv_install(*TORCH)
    step("Python packages")
    uv_install("-r", WIN / "requirements.txt")
    uv_install(*SCATTER)

    step("CUDA extensions (nvdiffrast, CuMesh, FlexGEMM, o_voxel)")
    if build:
        build_wheels()
        wheel_dir = WHEELS
    else:
        wheel_dir = fetch_wheels()
    wheels = []
    for f in WHEEL_FILES:
        hit = sorted(wheel_dir.glob(f.split("-")[0] + "-*.whl"))
        if not hit:
            sys.exit(f"Wheel missing in {wheel_dir}: {f}")
        wheels.append(hit[-1])
    uv_install("--no-deps", "--reinstall", *wheels)

    step("Checkpoints (about 3.3 GB from Hugging Face)")
    if (ROOT / "ckpt" / "vflow.pt").exists():
        print("ckpt\\vflow.pt is there, skipping the download")
    else:
        run([PY, ROOT / "scripts" / "ckpt_download.py"], cwd=ROOT)

    step("Import test")
    code = ("import torch, o_voxel, flex_gemm, cumesh, spconv, torch_scatter, nvdiffrast.torch, open3d;"
            "print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|',"
            " torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')")
    run([PY, "-c", code], cwd=ROOT)
    print("\nInstall finished. Try:  .\\retopo.bat assets\\example_mesh\\spaceman.glb 2000")


if __name__ == "__main__":
    main()
