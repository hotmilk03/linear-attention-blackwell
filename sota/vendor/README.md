# Vendored third-party files (TIRx only)

| file | what | license |
|---|---|---|
| `tirx_kernels-0.1.0-py3-none-any.whl` | tirx-kernels at mlc-ai/tirx-kernels commit c4b700e7e8c390f069b369b588ecfe20215e5850, built as a wheel. FlashInfer 0.7.2.post1's `backend="tirx"` imports it. | Apache-2.0 AND BSD-3-Clause AND MIT; the license texts are inside the wheel (`*.dist-info/licenses/`) |
| `tirx_jitcache_sm100a_ffi115.tar.gz` | precompiled TIRx KDA kernels for sm_100a (tvm-ffi 0.1.15.post1, CUDA 13.0.48 headers), extracted into the FlashInfer JIT dir by `../install_tirx.sh` (the paths in its MANIFEST.json are relative to that dir) | build product of the wheel above |

Without the cache, the kernels compile on the B200 on first use, which takes minutes per shape and needs a host C compiler.
