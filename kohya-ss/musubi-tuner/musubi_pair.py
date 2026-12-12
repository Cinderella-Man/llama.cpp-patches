"""Run a musubi-tuner training script as one job on an NVIDIA card and an AMD card, under VRAMShare's run-pair.sh.

    run-pair.sh musubi_pair.py [--amd-site DIR] [ENV:NAME=VALUE ...] <musubi script> <its arguments>

run-pair.sh starts this file twice: with the CUDA PyTorch on the NVIDIA card, and with AMD's ROCm PyTorch image on the
AMD card. Before musubi's script runs, this file:
- puts the musubi checkout the script lives in first on the import path, so both cards run that checkout;
- with --amd-site, adds that folder of Python packages on the AMD card (musubi's other packages, installed next to the
  image's PyTorch);
- sets each ENV:NAME=VALUE on both cards (run-pair.sh passes no other variables into the AMD container).
"""
import os
import runpy
import site
import sys

args = sys.argv[1:]
amd_site = None
while args and (args[0] == "--amd-site" or args[0].startswith("ENV:")):
    if args[0] == "--amd-site":
        amd_site, args = args[1], args[2:]
    else:
        name, value = args.pop(0)[4:].split("=", 1)
        os.environ[name] = value
if not args:
    sys.exit(__doc__)

import torch  # noqa: E402  (the image's or the venv's PyTorch)

if torch.version.hip and amd_site:
    site.addsitedir(amd_site)
script = os.path.abspath(args[0])
sys.path.insert(0, os.path.dirname(os.path.dirname(script)))  # .../src, so `import musubi_tuner` is this checkout
sys.argv = [script] + args[1:]
runpy.run_path(script, run_name="__main__")
