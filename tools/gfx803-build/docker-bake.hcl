# gfx803 (Radeon RX 470-590) ROCm stack (10.1 by default; build.sh next sets the 10.2 pins) from upstream sources + the reviewed patches in
# Cinderella-Man/patches (branch gfx803). Every source pinned by commit, the base image by digest. Local only:
# nothing is pushed anywhere (tags under gfx803-local/, the final one loaded into the local Docker).
# Stages reused unchanged from Schaka/rocm-gfx803 8fdcf7b: rocr-clr, rocblas, triton, vllm (Dockerfiles and
# scripts/build/*.sh as reviewed); ours: python-base, pytorch, final.

variable "BASE_IMAGE" { default = "rocm/dev-ubuntu-26.04:10.1.0-full@sha256:4f5ed1bf6532a4b9920400401b0ad0f706af356dae61e40afefbfd6c8073f0ce" }
variable "UV_VERSION" { default = "0.13.9" }
variable "ROCM_ARCH" { default = "gfx803" }
variable "GFX803_LINE" { default = "rocm10.1" }
variable "BUILD_PARALLEL_LEVEL" { default = "20" }
variable "TENSOR_TOPK_OPT_LEVEL" { default = "-O0" }
variable "PATCHES_REV" { default = "unrecorded" }
variable "TAG_PREFIX" { default = "gfx803-local" }
variable "PYTORCH_BRANCH" { default = "release/2.14" }

variable "ROCM_SYSTEMS_SHA" { default = "7da43026e4f2ef7600433c38c820732f7a205d22" }
variable "ROCM_LIBRARIES_SHA" { default = "39d8d60365d2272a5366f76ccb3bfba24b219eaf" }
variable "PYTORCH_SHA" { default = "d70fd61bab718a3d49b053efa8058efc0566b2b0" }
variable "TRITON_REF" { default = "675c59878aa2280b31f722aaf42b825fcee21de8" }

group "default" { targets = ["final"] }

target "_common" {
  context = "."
  args = {
    ROCM_ARCH            = ROCM_ARCH
    BUILD_PARALLEL_LEVEL = BUILD_PARALLEL_LEVEL
    GFX803_LINE          = GFX803_LINE
    GFX803_SOURCE_REV    = "Cinderella-Man/patches@${PATCHES_REV} on Schaka/rocm-gfx803@8fdcf7b scripts"
    GFX803_PINS          = "ROCM_SYSTEMS=${ROCM_SYSTEMS_SHA} ROCM_LIBRARIES=${ROCM_LIBRARIES_SHA} PYTORCH=${PYTORCH_SHA} TRITON=${TRITON_REF} BASE=${BASE_IMAGE}"
  }
}

target "python-base" {
  inherits   = ["_common"]
  dockerfile = "docker/python-base.Dockerfile"
  args       = { BASE_IMAGE = BASE_IMAGE, UV_VERSION = UV_VERSION }
  tags       = ["${TAG_PREFIX}/python-base"]
}

target "rocr-clr" {
  inherits   = ["_common"]
  dockerfile = "docker/rocr-clr.Dockerfile"
  contexts   = { python-base = "target:python-base" }
  args       = { ROCM_SYSTEMS_REF = ROCM_SYSTEMS_SHA, ROCM_SYSTEMS_SHA = ROCM_SYSTEMS_SHA }
  tags       = ["${TAG_PREFIX}/rocr-clr"]
}

target "rocblas" {
  inherits   = ["_common"]
  dockerfile = "docker/rocblas.Dockerfile"
  contexts   = { python-base = "target:python-base", rocr-clr = "target:rocr-clr" }
  args       = { ROCM_LIBRARIES_REF = ROCM_LIBRARIES_SHA, ROCM_LIBRARIES_SHA = ROCM_LIBRARIES_SHA }
  tags       = ["${TAG_PREFIX}/rocblas"]
}

target "triton" {
  inherits   = ["_common"]
  dockerfile = "docker/triton.Dockerfile"
  target     = "builder"
  contexts   = { python-base = "target:python-base" }
  args       = { TRITON_REF = TRITON_REF }
  tags       = ["${TAG_PREFIX}/triton"]
}

target "pytorch" {
  inherits   = ["_common"]
  dockerfile = "docker/pytorch.Dockerfile"
  target     = "builder"
  contexts   = { python-base = "target:python-base", rocblas = "target:rocblas" }
  args       = { PYTORCH_REF = PYTORCH_BRANCH, PYTORCH_SHA = PYTORCH_SHA, TENSOR_TOPK_OPT_LEVEL = TENSOR_TOPK_OPT_LEVEL }
  tags       = ["${TAG_PREFIX}/pytorch"]
}

target "vllm" {
  inherits   = ["_common"]
  dockerfile = "docker/vllm.Dockerfile"
  target     = "builder"
  contexts   = { python-base = "target:python-base", pytorch = "target:pytorch" }
  tags       = ["${TAG_PREFIX}/vllm"]
}

target "final" {
  inherits   = ["_common"]
  dockerfile = "docker/final.Dockerfile"
  contexts = {
    python-base = "target:python-base"
    rocblas     = "target:rocblas"
    pytorch     = "target:pytorch"
    triton      = "target:triton"
    vllm        = "target:vllm"
  }
  tags   = ["${TAG_PREFIX}/${GFX803_LINE}-ours:latest"]
  output = ["type=docker"]
}
