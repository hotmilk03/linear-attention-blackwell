"""Extract the sm_100 cubin(s) embedded in a CuTe-DSL JIT object (.o): python tools/elfx.py <obj.o> ...  -> <obj>.<k>.cubin"""
import pathlib
import struct
import sys


def cubins(data):
    b = data
    out = []
    i = b.find(b'\x7fELF', 1)
    while i != -1:
        if b[i + 4] == 2:                                           # ELF64: size = max(section / program-header extents)
            shoff = struct.unpack_from('<Q', b, i + 0x28)[0]
            shent, shnum = struct.unpack_from('<HH', b, i + 0x3A)
            mach = struct.unpack_from('<H', b, i + 0x12)[0]
            size = shoff + shent * shnum
            phoff = struct.unpack_from('<Q', b, i + 0x20)[0]
            phent, phnum = struct.unpack_from('<HH', b, i + 0x36)
            for k in range(shnum):
                so, ss = struct.unpack_from('<QQ', b, i + shoff + k * shent + 0x18)
                st = struct.unpack_from('<I', b, i + shoff + k * shent + 4)[0]
                if st != 8:
                    size = max(size, so + ss)
            for k in range(phnum):
                po = struct.unpack_from('<Q', b, i + phoff + k * phent + 8)[0]
                pf = struct.unpack_from('<Q', b, i + phoff + k * phent + 0x20)[0]
                size = max(size, po + pf)
            if mach == 190 and 0 < size < len(b) - i + 1:             # EM_CUDA
                out.append(b[i:i + size])
        i = b.find(b'\x7fELF', i + 4)
    return out


if __name__ == '__main__':
    for p in sys.argv[1:]:
        for k, c in enumerate(cubins(pathlib.Path(p).read_bytes())):
            o = pathlib.Path(p).with_suffix(f'.{k}.cubin')
            o.write_bytes(c)
            print(o, len(c))
