"""CUDA driver helpers shared by the raw-CUDA back ends (prep / correction kernels loaded from kda_b200/cubin)."""
import ctypes
import pathlib

CUBIN = pathlib.Path(__file__).resolve().parent / "cubin"


def arch_of(dev):
    """the cubin for the REAL device (dry runs spoof get_device_capability to (10, 0); the device name is not spoofed)"""
    import torch
    name = torch.cuda.get_device_name(dev)
    for key, arch in (("B200", "sm_100a"), ("B300", "sm_100a"), ("GB200", "sm_100a"), ("4090", "sm_89"), ("5090", "sm_120a"), ("3090", "sm_86")):
        if key in name:
            return arch
    cap = torch.cuda.get_device_capability(dev)
    return {(10, 0): "sm_100a", (10, 3): "sm_100a", (8, 9): "sm_89", (12, 0): "sm_120a", (8, 6): "sm_86"}[tuple(cap)]


def libcuda():
    return ctypes.CDLL("libcuda.so.1")


def n_sm_real(cu):
    """the REAL multiprocessor count of the current context's device (not the spoofed torch property)"""
    v, dv = ctypes.c_int(), ctypes.c_int()
    cu.cuCtxGetDevice(ctypes.byref(dv))
    cu.cuDeviceGetAttribute(ctypes.byref(v), 16, dv)
    return int(v.value)
