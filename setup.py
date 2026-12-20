import os
import setuptools
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# ============================================================================
# Mars HTHPCC build adaptation (vs upstream NVIDIA/NVSHMEM build)
#
# Upstream required:
#   - NVSHMEM_DIR with headers/libs, `-rdc=true` device compilation, a
#     `-dlink` step and `libnvshmem.a` linking (for the internode /
#     low-latency IBGDA kernels).
#   - TORCH_CUDA_ARCH_LIST=9.0 (Hopper-only).
#
# This port builds the intranode-only surface (IPC/P2P communication, see
# AGENTS.md): no NVSHMEM, no relocatable device code, no device link step.
# The CUDA source set is compiled through the cu-bridge toolchain
# (nvcc -> cucc -> htcc); `-gencode` arch flags are accepted and the actual
# device target is resolved by the toolchain (native).
# ============================================================================

if __name__ == '__main__':
    cxx_flags = ['-O3', '-Wno-deprecated-declarations', '-Wno-unused-variable',
                 '-Wno-sign-compare', '-Wno-reorder', '-Wno-attributes']
    nvcc_flags = ['-O3', '-Xcompiler', '-O3']
    include_dirs = ['csrc/']
    # Mars HTHPCC: HCCL-orchestrated transport is the delivered path. The
    # upstream device-side IPC-queue kernels (intranode.cu / runtime.cu) are
    # evaluated and documented in AGENTS.md but NOT built: device-side spin
    # signaling over IPC mappings is non-viable on this hardware (see AGENTS.md
    # §5/§7 for the probe evidence).
    sources = ['csrc/deep_ep.cpp',
               'csrc/kernels/layout.cu']

    extra_compile_args = {
        'cxx': cxx_flags,
        'nvcc': nvcc_flags,
    }

    # Mars SDK runtime link (hc runtime); cu-bridge maps the CUDA runtime
    # names onto it. Explicit so the extension .so carries the dependency.
    hpcc_path = os.getenv('HPCC_PATH', '/opt/hpcc')
    library_dirs = [f'{hpcc_path}/lib']
    extra_link_args = ['-lruntime_cu']

    # Mars version identifier (PEP 440 local segment):
    #   <framework-name><framework-version>-hpcc<SDK-version>
    # The local segment encodes the UPSTREAM framework lineage (DeepEP 1.0.0
    # line) + SDK version; the package version carries the repo/port iteration
    # (1.1.0 = v1.1 iteration on the 1.0.0 line).
    # Overridable for rebuilds without touching the tree.
    version_suffix = os.getenv('DEEP_EP_MARS_VERSION_SUFFIX',
                               '+deep_ep1.0.0-hpcc3.10.2.6')

    setuptools.setup(
        name='deep_ep',
        version=f'1.1.0{version_suffix}',
        packages=setuptools.find_packages(
            include=['deep_ep']
        ),
        ext_modules=[
            CUDAExtension(
                name='deep_ep_cpp',
                include_dirs=include_dirs,
                library_dirs=library_dirs,
                sources=sources,
                extra_compile_args=extra_compile_args,
                extra_link_args=extra_link_args,
            )
        ],
        cmdclass={
            'build_ext': BuildExtension
        }
    )
