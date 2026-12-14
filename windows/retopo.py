"""LATO.2 mesh-to-mesh retopology on Windows: a wrapper around scripts/e2e_inference.py.

  python windows/retopo.py <mesh file or folder> [vert_num] [out_dir]

It sets the environment this Windows build needs and ends the Python process once the result is written.
(On Windows the render window that LATO.2 uses for its reference image keeps the process alive after "done:".)
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MESH_EXT = {".glb", ".gltf", ".obj", ".ply", ".stl", ".off"}
TIMEOUT_PER_MESH = 1800  # seconds


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1]).resolve()
    vert_num = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    out = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else ROOT / "outputs" / "retopo"
    if src.is_dir():
        meshes = sorted(p for p in src.iterdir() if p.suffix.lower() in MESH_EXT)
    else:
        meshes = [src] if src.exists() else []
    if not meshes:
        sys.exit(f"No mesh found at {src}")
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lato2_in_") as tmp:
        for m in meshes:
            shutil.copy2(m, Path(tmp) / m.name)
        # ATTN_BACKEND=xformers selects the code path that this build routes to torch's own attention (sdpa_ops.py).
        env = dict(os.environ, PYTHONUTF8="1", ATTN_BACKEND="xformers", XFORMERS_DISABLED="1")
        log = out / "retopo.log"
        cmd = [sys.executable, "-u", "scripts/e2e_inference.py", "--mesh_dir", tmp, "--out_dir", str(out),
               "--vert_num", str(vert_num), "--num_workers", "0"]
        print(f"LATO.2: {len(meshes)} mesh(es), target {vert_num} vertices -> {out}", flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            seen = 0
            finished = False
            while p.poll() is None and time.time() - t0 < TIMEOUT_PER_MESH * len(meshes):
                time.sleep(2)
                lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
                for line in lines[seen:]:
                    if "] done:" in line or "FAILED" in line or "Traceback" in line:
                        print(line.split("] ", 1)[-1][:200], flush=True)
                seen = len(lines)
                if any("] done:" in l for l in lines):  # the summary line at the very end
                    finished = True
                    break
            if p.poll() is None:
                time.sleep(2)
                p.kill()

    made = [m for m in meshes if (out / f"{m.stem}_pred.obj").exists()]
    print(f"{len(made)} of {len(meshes)} done in {round(time.time() - t0)} s. Log: {log}")
    for m in made:
        print("  ", out / f"{m.stem}_pred.obj")
    if len(made) < len(meshes):
        if not finished:
            print(log.read_text(encoding="utf-8", errors="replace")[-1500:])
        sys.exit(1)


if __name__ == "__main__":
    main()
