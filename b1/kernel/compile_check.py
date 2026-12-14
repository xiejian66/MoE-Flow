"""Offline SM89 device compilation with NVRTC, without driver initialization."""

import argparse
import ctypes as c
from ctypes.util import find_library
from pathlib import Path
import os


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--nvrtc", help="path to libnvrtc.so or nvrtc64_*.dll")
    args = cli.parse_args()
    library = args.nvrtc or find_library("nvrtc")
    if not library:
        cli.error("specify --nvrtc")
    if os.name == "nt" and args.nvrtc:
        directory = os.add_dll_directory(str(Path(library).resolve().parent))
    nvrtc = c.CDLL(library)
    prog = c.c_void_p()
    src = Path(__file__).with_name("down.cu").read_bytes()
    err = nvrtc.nvrtcCreateProgram(c.byref(prog), src, b"down.cu", 0, None, None)
    if err:
        raise RuntimeError(f"nvrtcCreateProgram {err}")
    flags = (c.c_char_p * 3)(b"--std=c++17", b"--gpu-architecture=sm_89",
                             b"--ptxas-options=-v")
    try:
        err = nvrtc.nvrtcCompileProgram(prog, len(flags), flags)
        size = c.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, c.byref(size))
        buf = c.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        print(buf.value.decode(errors="replace"))
        if err or nvrtc.nvrtcGetCUBINSize(prog, c.byref(size)) or size.value == 0:
            raise RuntimeError(f"device compilation failed {err}")
        print(f"SM89 CUBIN {size.value} bytes, no driver or GPU execution")
    finally:
        nvrtc.nvrtcDestroyProgram(c.byref(prog))
        if os.name == "nt" and args.nvrtc:
            directory.close()


if __name__ == "__main__":
    main()
