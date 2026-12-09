"""Check that every gfx803 patch folder applies at its pinned upstream commit, by fetching only the files the patches
touch (GitHub contents API, raw) into a scratch git tree and running the folders' own driver scripts in order.
usage: python3 -I check-gfx803-apply.py [--set next] <patches repo> <scratch dir>
  --set next: each folder's next/ set (patches, series, BASE) instead of the current one
  REF_ROCM_SYSTEMS / REF_ROCM_LIBRARIES / REF_PYTORCH / REF_TRITON: another upstream commit or branch than BASE"""
import os, re, subprocess, sys

args = sys.argv[1:]
SET = ""
if args[:2] == ["--set", "next"]:
    SET, args = "/next", args[2:]
repo, scratch = args[0], args[1]

def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)

def targets(patch, prefix=""):
    t = open(patch, errors="replace").read()
    return sorted({prefix + m for m in re.findall(r"^\+\+\+ b/(\S+)", t, re.M)})

def fetch(gh_repo, ref, path, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    r = run(["gh", "api", "-H", "Accept: application/vnd.github.raw", f"repos/{gh_repo}/contents/{path}?ref={ref}"])
    if r.returncode != 0:
        return False  # a file the patch creates
    open(dest, "w").write(r.stdout)
    return True

def tree(name, gh_repo, ref, paths):
    root = os.path.join(scratch, name)
    run(["rm", "-rf", root]); os.makedirs(root)
    missing = [p for p in paths if not fetch(gh_repo, ref, p, os.path.join(root, p))]
    run(["git", "init", "-q"], cwd=root); run(["git", "add", "-A"], cwd=root)
    run(["git", "-c", "user.name=x", "-c", "user.email=x@x", "commit", "-q", "-m", "base"], cwd=root)
    return root, missing

def driver_run(drv, arg, label, shell="sh"):
    r = run([shell, drv, arg])
    ok = r.returncode == 0
    print(f"  {'ok  ' if ok else 'FAIL'} {label}" + ("" if ok else f"\n{(r.stdout + r.stderr)[-600:]}"))
    return ok

fails = 0
_over = {'ROCm/rocm-systems/BASE': 'REF_ROCM_SYSTEMS', 'ROCm/rocm-libraries/BASE': 'REF_ROCM_LIBRARIES',
         'ROCm/pytorch/BASE': 'REF_PYTORCH', 'triton-lang/triton/BASE': 'REF_TRITON'}
def base(f):  # f: "<folder>/BASE"; the set's BASE unless an override names another ref
    folder = os.path.dirname(f)
    return os.environ.get(_over.get(f, ''), '') or open(os.path.join(repo, folder + SET, "BASE")).read().split()[0]

# ROCm/rocm-systems: drivers take the repository root
d = os.path.join(repo, "ROCm/rocm-systems" + SET, "patches")
series = open(os.path.join(repo, "ROCm/rocm-systems" + SET, "series")).read().split()
paths = sorted({p for s in series for p in targets(f"{d}/{s}.patch")})
root, missing = tree("rocm-systems", "ROCm/rocm-systems", base("ROCm/rocm-systems/BASE"), paths)
print(f"ROCm/rocm-systems at {base('ROCm/rocm-systems/BASE')[:9]}: {len(paths)} files ({len(missing)} new)")
for s in series:
    fails += not driver_run(f"{d}/{s}.sh", root, s)

# ROCm/rocm-libraries: small-gemm is relative to projects/rocblas, the others to the repository root
d = os.path.join(repo, "ROCm/rocm-libraries" + SET, "patches")
paths = targets(f"{d}/wgm-miscompute-source.patch") + targets(f"{d}/tensile-gfx803-fp16-nond16.patch") \
    + targets(f"{d}/small-gemm-assembly-miscompute.patch", "projects/rocblas/")
paths = sorted(set(paths))
ref = base("ROCm/rocm-libraries/BASE")
root, missing = tree("rocm-libraries", "ROCm/rocm-libraries", ref, paths)
print(f"ROCm/rocm-libraries at {ref[:9]}: {len(paths)} files ({len(missing)} new)")
fails += not driver_run(f"{d}/wgm-miscompute-source.sh", root, "wgm-miscompute-source")
fails += not driver_run(f"{d}/small-gemm-assembly-miscompute.sh", os.path.join(root, "projects/rocblas"), "small-gemm-assembly-miscompute")
fails += not driver_run(f"{d}/tensile-gfx803-fp16-nond16.sh", root, "tensile-gfx803-fp16-nond16")

# ROCm/pytorch
d = os.path.join(repo, "ROCm/pytorch" + SET, "patches")
paths = sorted(set(targets(f"{d}/gfx803-c10-warp-size-wave64.patch") + targets(f"{d}/gfx803-int8-gemm-rocblas.patch") + ["c10/macros/Macros.h"]))
ref = base("ROCm/pytorch/BASE")
root, missing = tree("pytorch", "ROCm/pytorch", ref, paths)
print(f"ROCm/pytorch at {ref[:9]}: {len(paths)} files ({len(missing)} new)")
fails += not driver_run(f"{d}/apply-gfx803-c10-warp-size-wave64.sh", root, "gfx803-c10-warp-size-wave64", "bash")
fails += not driver_run(f"{d}/apply-gfx803-int8-gemm-rocblas.sh", root, "gfx803-int8-gemm-rocblas", "bash")

# triton-lang/triton: the order of triton.sh
d = os.path.join(repo, "triton-lang/triton" + SET, "patches")
order = ["gfx803-isa-family", "gfx803-dpp-broadcast-warpreduce", "fold-true-cmpi-while-nested-in-for-hang", "gfx803-vdot-gate"]
paths = sorted({p for o in order for p in targets(f"{d}/{o}.patch")})
ref = base("triton-lang/triton/BASE")
root, missing = tree("triton", "triton-lang/triton", ref, paths)
print(f"triton-lang/triton at {ref[:9]}: {len(paths)} files ({len(missing)} new)")
for o in order:
    fails += not driver_run(f"{d}/apply-{o}.sh", root, o, "bash")

print("ALL APPLY" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
