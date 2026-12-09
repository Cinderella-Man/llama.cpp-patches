#!/bin/sh
# Ours: install our PyTorch and Triton wheels, pin them for everything after, then vLLM (no deps) and its common
# requirements from PyPI (the only unpinned part: recorded in /opt/pip-freeze.txt), then the gfx803 kernels.
set -eu
VENV="${VIRTUAL_ENV:?VIRTUAL_ENV is required}"
"$VENV/bin/pip" install --no-cache-dir numpy /tmp/torch/*.whl /tmp/triton/*.whl
"$VENV/bin/python3" -c "import importlib.metadata as m; print('\n'.join(f'{p}=={m.version(p)}' for p in ('torch', 'triton')))" > /opt/pip-constraints.txt
cat /opt/pip-constraints.txt
export PIP_CONSTRAINT=/opt/pip-constraints.txt
"$VENV/bin/pip" install --no-cache-dir --no-deps /tmp/vllm/*.whl
"$VENV/bin/pip" install --no-cache-dir -r /tmp/vllm-requirements-common.txt
site="$("$VENV/bin/python3" -c "import vllm, os; print(os.path.dirname(vllm.__file__))")"
cp /tmp/vllm-kernels/model_executor/layers/*.so "$site/model_executor/layers/"
cp /tmp/vllm-kernels/v1/attention/ops/*.so "$site/v1/attention/ops/"
rm -rf /tmp/torch /tmp/triton /tmp/vllm /tmp/vllm-kernels /tmp/vllm-requirements-common.txt
"$VENV/bin/pip" freeze > /opt/pip-freeze.txt
"$VENV/bin/python3" -c "import torch, triton, vllm; print('torch', torch.__version__, 'hip', torch.version.hip, '| triton', triton.__version__, '| vllm', vllm.__version__)"
