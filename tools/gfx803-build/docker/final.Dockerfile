# Ours (gfx803 build from reviewed patches): the runtime image. /opt/rocm = AMD's base + our patched ROCr/CLR +
# our patched rocBLAS; a venv with our PyTorch, Triton and vLLM wheels and the three gfx803 vLLM kernels.
# Left out against Schaka/rocm-gfx803's final: the SGEMM LD_PRELOAD shim, MIOpen, rocSOLVER, MIGraphX, ONNX Runtime,
# torchvision, torchaudio. Runs as root like the base image; give it only the devices it needs.
FROM python-base
ARG GFX803_LINE
COPY --from=rocblas /opt/rocm /opt/rocm
RUN --mount=type=bind,source=scripts/gfx803-line.sh,target=/gfx803-line \
    /gfx803-line verify /opt/rocm "${GFX803_LINE}"
RUN echo "/opt/rocm/lib" > /etc/ld.so.conf.d/rocm.conf && ldconfig \
    && strings "$(readlink -f /opt/rocm/lib/libamdhip64.so)" | grep -q "Image extension queries failed" \
    && echo "OK: the patched libamdhip64 is the active one"
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopenblas0 libdrm2 libdrm-amdgpu1 locales binutils \
    && rm -rf /var/lib/apt/lists/* \
    && locale-gen en_US.UTF-8 && update-locale LANG=en_US.UTF-8
ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8
ENV HSA_OVERRIDE_GFX_VERSION=8.0.3
ENV ROC_ENABLE_PRE_VEGA=1
ENV TORCH_BLAS_PREFER_HIPBLASLT=0
ENV VIRTUAL_ENV=/opt/venv
RUN uv venv $VIRTUAL_ENV --python 3.12 --seed
ENV PATH="$VIRTUAL_ENV/bin:${PATH}"
COPY --from=pytorch /wheels/*.whl /tmp/torch/
COPY --from=triton /wheels/*.whl /tmp/triton/
COPY --from=vllm /wheels/*.whl /tmp/vllm/
COPY --from=vllm /kernels /tmp/vllm-kernels
COPY vllm/requirements/common.txt /tmp/vllm-requirements-common.txt
RUN --mount=type=bind,source=scripts/build/final-ours.sh,target=/scripts/build/final-ours.sh \
    /scripts/build/final-ours.sh
# vLLM finds the ROCm platform through amdsmi; ROCm ships its Python package without an installer, so the venv gets a
# .pth pointing at it (without it vLLM runs on "UnspecifiedPlatform": "Device string must not be empty", found on the
# RX 470 2026-12-09)
RUN test -d /opt/rocm/share/amd_smi/amdsmi \
 && echo /opt/rocm/share/amd_smi > $VIRTUAL_ENV/lib/python3.12/site-packages/amdsmi-rocm.pth \
 && python3 -c "import amdsmi"
ENV PIP_CONSTRAINT=/opt/pip-constraints.txt
ENV UV_CONSTRAINT=/opt/pip-constraints.txt
ARG GFX803_SOURCE_REV GFX803_PINS
RUN --mount=type=bind,source=scripts/gfx803-line.sh,target=/gfx803-line \
    /gfx803-line stamp /opt/rocm "${GFX803_LINE}" final "${GFX803_SOURCE_REV}" "${GFX803_PINS}"
