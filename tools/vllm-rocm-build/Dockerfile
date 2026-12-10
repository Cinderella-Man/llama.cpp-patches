# vLLM 0.35.0 for an AMD chip that AMD's vLLM image leaves out (an RX 6000: gfx1030), built inside that image from
# vLLM's release with this repository's patches. build.sh prepares the context:
#   vllm-src/        vLLM v0.35.0 with the patches applied
#   wheels/          AMD's PyTorch kernel packages for the chip (the image has none for gfx1030)
#   extra/           Python packages vLLM 0.35 needs newer than the image's; empty: fetched from PyPI here
#   triton_kernels/  empty: vLLM's build fetches it; a copy for a build without network
FROM rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0
ARG GFX=gfx1030
ARG MAX_JOBS=16
COPY wheels/ /tmp/wheels/
COPY extra/ /tmp/extra/
RUN python3 -m pip install --no-index --no-deps --no-cache-dir /tmp/wheels/*.whl \
 && if ls /tmp/extra/*.whl > /dev/null 2>&1; then \
      python3 -m pip install --no-index --no-deps --no-cache-dir /tmp/extra/*.whl; \
    else \
      python3 -m pip install --no-deps --no-cache-dir compressed-tensors==0.20.1 xgrammar==0.2.9 orjson==3.13.0; \
    fi \
 && rm -rf /tmp/wheels /tmp/extra
COPY triton_kernels/ /triton_kernels/
COPY vllm-src/ /vllm-src/
RUN cd /vllm-src \
 && if [ -n "$(ls -A /triton_kernels)" ]; then export TRITON_KERNELS_SRC_DIR=/triton_kernels; fi \
 && PYTORCH_ROCM_ARCH=$GFX VLLM_TARGET_DEVICE=rocm MAX_JOBS=$MAX_JOBS VLLM_VERSION_OVERRIDE=0.35.0+$GFX \
    python3 -m pip wheel --no-build-isolation --no-deps --no-cache-dir -w /wheels . \
 && python3 -m pip uninstall -y vllm \
 && python3 -m pip install --no-deps --no-cache-dir /wheels/*.whl \
 && rm -rf /vllm-src /triton_kernels
ENTRYPOINT []
CMD ["/bin/bash"]
