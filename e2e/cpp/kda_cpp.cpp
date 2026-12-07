// kda_cpp: the C++ dispatch of the KDA plugin's LEAN reuse call (results/cpp/CPP.md; e2e/vllm_kda.py section "CPP").
//
// Python (vllm_kda._cpp_*) resolves a call's v3 entry / lean sub-entry / plans once and registers a "program" here: Triton launch
// descriptors (CUfunction, grid, block, smem, launch attributes, every parameter's value, the per-call parameters as patches with the
// Triton specialisation class they were compiled for), CUDA graph execs, device memcpys, in the order the LEAN path issues them, plus
// the per-call tensor checks that make the LEAN path's conversions no-ops.  Per layer call, kda_cpp::run / run_pd(handle, tensors)
// checks the tensors (any mismatch: return None before anything is launched -> the caller runs the LEAN Python path), patches the
// pointers / strides and issues the program on the current CUDA stream with the driver API (cuLaunchKernelEx / cuGraphLaunch /
// cuMemcpyDtoDAsync, resolved from libcuda.so.1 with dlopen + dlsym as Triton's launcher does: no libcuda / libcudart in DT_NEEDED).
// Not thread-safe (one vLLM worker thread drives the KDA layers); programs are dropped by Python before the graphs they name are reset.
#include <torch/library.h>
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cuda.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

namespace {

typedef CUresult (*LaunchEx_t)(const CUlaunchConfig*, CUfunction, void**, void**);
typedef CUresult (*GraphLaunch_t)(CUgraphExec, CUstream);
typedef CUresult (*IsCapturing_t)(CUstream, CUstreamCaptureStatus*);
typedef CUresult (*MemcpyDtoD_t)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*GetErrStr_t)(CUresult, const char**);

struct Drv {
  LaunchEx_t launch = nullptr;
  GraphLaunch_t graph = nullptr;
  IsCapturing_t capturing = nullptr;
  MemcpyDtoD_t memcpy = nullptr;
  GetErrStr_t errstr = nullptr;
};

Drv& drv() {
  static Drv d = [] {
    Drv r;
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    TORCH_CHECK(h != nullptr, "kda_cpp: dlopen libcuda.so.1 failed");
    r.launch = (LaunchEx_t)dlsym(h, "cuLaunchKernelEx");
    r.graph = (GraphLaunch_t)dlsym(h, "cuGraphLaunch");
    r.capturing = (IsCapturing_t)dlsym(h, "cuStreamIsCapturing");
    r.memcpy = (MemcpyDtoD_t)dlsym(h, "cuMemcpyDtoDAsync_v2");
    r.errstr = (GetErrStr_t)dlsym(h, "cuGetErrorString");
    TORCH_CHECK(r.launch && r.graph && r.capturing && r.memcpy, "kda_cpp: libcuda symbols missing");
    return r;
  }();
  return d;
}

void cu_check(CUresult r, const char* what) {
  if (r == CUDA_SUCCESS) return;
  const char* s = "?";
  if (drv().errstr) drv().errstr(r, &s);
  TORCH_CHECK(false, "kda_cpp: ", what, " failed: ", (int)r, " ", s);
}

// ---------------------------------------------------------------------------------------------------------------- tensor slots
// run()'s tensors:    0 q, 1 k, 2 v, 3 g, 4 beta, 5 A, 6 dt, 7 st                                         | slot 8: the output
// run_pd()'s tensors: the same 0-7 (q / k / v: vLLM's pre-conv rows), 8-10 the conv weights (q, k, v), 11-13 the conv-state views,
//                     14 cache indices, 15 has-initial-state                                                | slot 16: the output
// The output slot holds the `out` argument (O_ARG), the program's fixed tensor (O_FIXED) or a new [1, T, H, D] bf16 (O_NEW).
constexpr int NT = 17;
enum Check : int64_t {
  C_NONE = 0,    // not checked
  C_QKV = 1,     // bf16 [1, T, H, D], stride(2) == D, stride(3) == 1 (any token stride)
  C_G = 2,       // bf16 [1, T, H, D] contiguous
  C_BETA = 3,    // bf16 [1, T, H], stride(2) == 1
  C_VECH = 4,    // fp32 contiguous, numel H
  C_VECHD = 5,   // fp32 contiguous, numel H * D
  C_ST = 6,      // fp32 contiguous [B, H, D, D]
  C_OUT = 7,     // bf16 contiguous, numel T * H * D
  C_W = 8,       // fp32 [H * D, 4] (any strides)
  C_CS = 9,      // bf16 [slots, H * D, >= 3] (any strides)
  C_I32B = 10,   // int32 1-D, numel >= B
  C_BOOLB = 11,  // bool 1-D, numel >= B
};
enum Out : int64_t { O_ARG = 0, O_FIXED = 1, O_NEW = 2 };
enum PKind : int64_t { P_PTR = 0, P_STRIDE = 1 };

struct Patch {
  int32_t param;   // index into the launch's params; -1: check only (an int argument Triton specialised as constexpr 1)
  int32_t kind;    // P_PTR: the tensor's data_ptr + (a * stride(dim) + b) elements; P_STRIDE: tensor.stride(dim)
  int32_t tensor;
  int32_t dim;
  int32_t cls;     // P_PTR: 1 = 16-byte aligned ('D'), 0 = not; P_STRIDE: pack_inputs._ics class (1, 2, 3, 6, 7)
  int32_t width;   // 4 or 8 bytes
  int64_t a, b;
};

struct KLaunch {
  CUfunction fn = nullptr;
  uint32_t grid[3] = {1, 1, 1};
  uint32_t block = 128;
  uint32_t smem = 0;
  bool pdl = false, coop = false;
  std::vector<uint64_t> slot;
  std::vector<void*> prm;
  std::vector<Patch> patches;
};

enum AKind { A_LAUNCH = 0, A_GRAPH = 1, A_MEMCPY = 2 };
struct Act {
  int kind;
  int idx;
};
struct Memcpy {
  int dst_tensor;   // the destination: this slot's data pointer
  uint64_t src;
  uint64_t bytes;
};

struct Prog {
  int device = 0;
  int nin = 8;                 // input tensors (8: run, 16: run_pd); the output is slot nin
  int64_t T = 0, H = 0, D = 0, B = 0;
  int64_t check[NT] = {0};
  int64_t same[NT];            // -1, or a slot whose strides this slot's must equal (pack_conv's q / k / v weight and state views)
  int64_t out_mode = O_ARG;
  at::Tensor fixed_o;
  std::vector<KLaunch> L;
  std::vector<CUgraphExec> G;
  std::vector<Memcpy> M;
  std::vector<Act> seq;
  int64_t runs = 0;
};

std::vector<std::unique_ptr<Prog>> PROGS;   // handle h = index + 1
int64_t LAST = 0;                           // the last run's fallback reason (0: launched)
int64_t NFALL[64] = {0};

Prog* get(int64_t h) {
  if (h <= 0 || h > (int64_t)PROGS.size()) return nullptr;
  return PROGS[h - 1].get();
}

inline int ics(int64_t v) {   // pack_inputs._ics
  if (v == 1) return 1;
  int c = (v % 16 == 0) ? 2 : 3;
  if (!(v >= -(int64_t(1) << 31) && v < (int64_t(1) << 31))) c += 4;
  return c;
}

// tensor checks: true = acceptable (the LEAN path's conversions of this argument are no-ops)
bool ok_tensor(const Prog& p, int64_t chk, const at::Tensor& t) {
  if (chk == C_NONE) return true;
  if (!t.defined() || !t.is_cuda() || t.get_device() != p.device) return false;
  const int64_t T = p.T, H = p.H, D = p.D;
  switch (chk) {
    case C_QKV: {
      if (t.scalar_type() != at::kBFloat16 || t.dim() != 4) return false;
      auto s = t.sizes();
      auto st = t.strides();
      return s[0] == 1 && s[1] == T && s[2] == H && s[3] == D && st[2] == D && st[3] == 1;
    }
    case C_G: {
      if (t.scalar_type() != at::kBFloat16 || t.dim() != 4) return false;
      auto s = t.sizes();
      return s[0] == 1 && s[1] == T && s[2] == H && s[3] == D && t.is_contiguous();
    }
    case C_BETA: {
      if (t.scalar_type() != at::kBFloat16 || t.dim() != 3) return false;
      auto s = t.sizes();
      return s[0] == 1 && s[1] == T && s[2] == H && t.stride(2) == 1;
    }
    case C_VECH:
      return t.scalar_type() == at::kFloat && t.is_contiguous() && t.numel() == H;
    case C_VECHD:
      return t.scalar_type() == at::kFloat && t.is_contiguous() && t.numel() == H * D;
    case C_ST: {
      if (t.scalar_type() != at::kFloat || t.dim() != 4 || !t.is_contiguous()) return false;
      auto s = t.sizes();
      return s[0] == p.B && s[1] == H && s[2] == D && s[3] == D;
    }
    case C_OUT:
      return t.scalar_type() == at::kBFloat16 && t.is_contiguous() && t.numel() == T * H * D;
    case C_W:
      return t.scalar_type() == at::kFloat && t.dim() == 2 && t.size(0) == H * D && t.size(1) == 4;
    case C_CS:
      return t.scalar_type() == at::kBFloat16 && t.dim() == 3 && t.size(1) == H * D && t.size(2) >= 3;
    case C_I32B:
      return t.scalar_type() == at::kInt && t.dim() == 1 && t.numel() >= p.B;
    case C_BOOLB:
      return t.scalar_type() == at::kBool && t.dim() == 1 && t.numel() >= p.B;
  }
  return false;
}

std::optional<at::Tensor> fallback(int64_t why) {
  LAST = why;
  if (why >= 0 && why < 64) NFALL[why]++;
  return std::nullopt;
}

// ------------------------------------------------------------------------------------------------------------------ the hot path
// fallback reasons: 1 handle, 2 out argument vs the program's output mode, 3 device, 4 capturing, 5 pointer class, 6 stride class,
// 7 stride groups, 19 the `out` layout, 20 + slot: that tensor's check
std::optional<at::Tensor> run_impl(int64_t h, int nin, const at::Tensor* const* t, const std::optional<at::Tensor>& out) {
  Prog* p = get(h);
  if (p == nullptr || p->nin != nin) return fallback(1);
  at::Tensor o;
  if (p->out_mode == O_ARG) {
    if (!out.has_value() || !out->defined()) return fallback(2);
    o = *out;
  } else if (out.has_value() && out->defined()) {
    return fallback(2);    // a program for out = None
  }
  for (int i = 0; i < nin; ++i)
    if (!ok_tensor(*p, p->check[i], *t[i])) return fallback(20 + i);
  for (int i = 0; i < nin; ++i)
    if (p->same[i] >= 0 && t[i]->strides() != t[p->same[i]]->strides()) return fallback(7);
  if (p->out_mode == O_ARG && !ok_tensor(*p, C_OUT, o)) return fallback(19);
  if ((int)c10::cuda::current_device() != p->device) return fallback(3);
  CUstream stream = (CUstream)c10::cuda::getCurrentCUDAStream(p->device).stream();
  CUstreamCaptureStatus cs = CU_STREAM_CAPTURE_STATUS_NONE;
  cu_check(drv().capturing(stream, &cs), "cuStreamIsCapturing");
  if (cs != CU_STREAM_CAPTURE_STATUS_NONE) return fallback(4);
  if (p->out_mode == O_NEW) {
    o = at::empty({1, p->T, p->H, p->D}, t[0]->options().dtype(at::kBFloat16));
  } else if (p->out_mode == O_FIXED) {
    o = p->fixed_o;
  }
  auto tensor_of = [&](int i) -> const at::Tensor& { return i == nin ? o : *t[i]; };
  // patch every per-call parameter and check its Triton specialisation class before anything is launched
  for (auto& L : p->L) {
    for (const auto& pt : L.patches) {
      const at::Tensor& x = tensor_of(pt.tensor);
      if (pt.kind == P_PTR) {
        uint64_t ptr = (uint64_t)x.data_ptr();
        if (pt.a != 0 || pt.b != 0) ptr += (uint64_t)((pt.a * x.stride(pt.dim) + pt.b) * (int64_t)x.element_size());
        if ((int)((ptr & 15) == 0) != pt.cls) return fallback(5);
        L.slot[pt.param] = ptr;
      } else {
        int64_t s = x.stride(pt.dim);
        if (ics(s) != pt.cls) return fallback(6);
        if (pt.param >= 0) L.slot[pt.param] = pt.width == 4 ? (uint64_t)(uint32_t)(int32_t)s : (uint64_t)s;
      }
    }
  }
  for (const auto& a : p->seq) {
    if (a.kind == A_LAUNCH) {
      KLaunch& L = p->L[a.idx];
      CUlaunchAttribute attrs[2];
      int n = 0;
      if (L.pdl) {
        attrs[n].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attrs[n].value.programmaticStreamSerializationAllowed = 1;
        ++n;
      }
      if (L.coop) {
        attrs[n].id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attrs[n].value.cooperative = 1;
        ++n;
      }
      CUlaunchConfig cfg;
      std::memset(&cfg, 0, sizeof(cfg));
      cfg.gridDimX = L.grid[0];
      cfg.gridDimY = L.grid[1];
      cfg.gridDimZ = L.grid[2];
      cfg.blockDimX = L.block;
      cfg.blockDimY = 1;
      cfg.blockDimZ = 1;
      cfg.sharedMemBytes = L.smem;
      cfg.hStream = stream;
      cfg.attrs = attrs;
      cfg.numAttrs = n;
      if (cfg.gridDimX * cfg.gridDimY * cfg.gridDimZ > 0) cu_check(drv().launch(&cfg, L.fn, L.prm.data(), nullptr), "cuLaunchKernelEx");
    } else if (a.kind == A_GRAPH) {
      cu_check(drv().graph(p->G[a.idx], stream), "cuGraphLaunch");
    } else {
      const Memcpy& m = p->M[a.idx];
      cu_check(drv().memcpy((CUdeviceptr)tensor_of(m.dst_tensor).data_ptr(), (CUdeviceptr)m.src, m.bytes, stream), "cuMemcpyDtoDAsync");
    }
  }
  p->runs++;
  LAST = 0;
  return o;
}

std::optional<at::Tensor> run(int64_t h, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& g,
                              const at::Tensor& beta, const at::Tensor& A, const at::Tensor& dt, const at::Tensor& st,
                              const std::optional<at::Tensor>& out) {
  const at::Tensor* t[8] = {&q, &k, &v, &g, &beta, &A, &dt, &st};
  return run_impl(h, 8, t, out);
}

std::optional<at::Tensor> run_pd(int64_t h, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& g,
                                 const at::Tensor& beta, const at::Tensor& A, const at::Tensor& dt, const at::Tensor& st,
                                 const at::Tensor& wq, const at::Tensor& wk, const at::Tensor& wv, const at::Tensor& cq,
                                 const at::Tensor& ck, const at::Tensor& cv, const at::Tensor& cidx, const at::Tensor& hinit) {
  const at::Tensor* t[16] = {&q, &k, &v, &g, &beta, &A, &dt, &st, &wq, &wk, &wv, &cq, &ck, &cv, &cidx, &hinit};
  return run_impl(h, 16, t, std::nullopt);
}

// --------------------------------------------------------------------------------------------------------------- registration
int64_t prog_new(int64_t device, int64_t T, int64_t H, int64_t D, int64_t B, int64_t out_mode, const std::optional<at::Tensor>& fixed_o,
                 at::IntArrayRef checks, at::IntArrayRef same) {
  drv();
  TORCH_CHECK((checks.size() == 8 || checks.size() == 16) && same.size() == checks.size(), "kda_cpp.prog_new: 8 or 16 checks / same");
  TORCH_CHECK(out_mode == O_ARG || out_mode == O_FIXED || out_mode == O_NEW, "kda_cpp.prog_new: out_mode");
  TORCH_CHECK(checks.size() == 8 || out_mode == O_NEW, "kda_cpp.prog_new: run_pd programs allocate their output");
  auto p = std::make_unique<Prog>();
  p->device = (int)device;
  p->nin = (int)checks.size();
  p->T = T, p->H = H, p->D = D, p->B = B;
  for (int i = 0; i < NT; ++i) p->same[i] = -1;
  for (int i = 0; i < p->nin; ++i) {
    TORCH_CHECK(same[i] < p->nin, "kda_cpp.prog_new: same out of range");
    p->check[i] = checks[i];
    p->same[i] = same[i];
  }
  p->out_mode = out_mode;
  if (out_mode == O_FIXED) {
    TORCH_CHECK(fixed_o.has_value() && fixed_o->defined(), "kda_cpp.prog_new: fixed output");
    p->fixed_o = *fixed_o;
  }
  for (size_t i = 0; i < PROGS.size(); ++i)
    if (!PROGS[i]) {
      PROGS[i] = std::move(p);
      return (int64_t)i + 1;
    }
  PROGS.push_back(std::move(p));
  return (int64_t)PROGS.size();
}

void prog_launch(int64_t h, int64_t fn, at::IntArrayRef grid, int64_t block, int64_t smem, int64_t nctas, int64_t pdl, int64_t coop,
                 at::IntArrayRef slots, at::IntArrayRef patches) {
  Prog* p = get(h);
  TORCH_CHECK(p != nullptr, "kda_cpp.prog_launch: bad handle");
  TORCH_CHECK(grid.size() == 3 && patches.size() % 8 == 0, "kda_cpp.prog_launch: grid / patches");
  // Triton adds the cluster attributes for num_ctas > 1 and CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE above 228 KiB: refused
  TORCH_CHECK(nctas == 1, "kda_cpp.prog_launch: clusters (num_ctas > 1) not supported");
  TORCH_CHECK(smem <= 228 * 1024, "kda_cpp.prog_launch: shared memory > 228 KiB not supported");
  KLaunch L;
  L.fn = (CUfunction)(uintptr_t)fn;
  for (int i = 0; i < 3; ++i) L.grid[i] = (uint32_t)grid[i];
  L.block = (uint32_t)block;
  L.smem = (uint32_t)smem;
  L.pdl = pdl != 0;
  L.coop = coop != 0;
  L.slot.assign(slots.begin(), slots.end());
  for (size_t i = 0; i < patches.size(); i += 8) {
    Patch pt{(int32_t)patches[i], (int32_t)patches[i + 1], (int32_t)patches[i + 2], (int32_t)patches[i + 3], (int32_t)patches[i + 4],
             (int32_t)patches[i + 5], patches[i + 6], patches[i + 7]};
    TORCH_CHECK(pt.param < (int32_t)L.slot.size() && pt.tensor >= 0 && pt.tensor <= p->nin, "kda_cpp.prog_launch: patch out of range");
    TORCH_CHECK(pt.kind == P_PTR ? pt.param >= 0 : (pt.kind == P_STRIDE), "kda_cpp.prog_launch: patch kind");
    L.patches.push_back(pt);
  }
  p->L.push_back(std::move(L));
  KLaunch& M = p->L.back();
  M.prm.resize(M.slot.size());
  for (size_t i = 0; i < M.slot.size(); ++i) M.prm[i] = &M.slot[i];
  p->seq.push_back(Act{A_LAUNCH, (int)p->L.size() - 1});
}

void prog_graph(int64_t h, int64_t exec) {
  Prog* p = get(h);
  TORCH_CHECK(p != nullptr && exec != 0, "kda_cpp.prog_graph: bad handle / exec");
  p->G.push_back((CUgraphExec)(uintptr_t)exec);
  p->seq.push_back(Act{A_GRAPH, (int)p->G.size() - 1});
}

void prog_memcpy(int64_t h, int64_t dst_tensor, int64_t src, int64_t bytes) {
  Prog* p = get(h);
  TORCH_CHECK(p != nullptr && dst_tensor >= 0 && dst_tensor <= p->nin && src != 0 && bytes > 0, "kda_cpp.prog_memcpy: arguments");
  p->M.push_back(Memcpy{(int)dst_tensor, (uint64_t)src, (uint64_t)bytes});
  p->seq.push_back(Act{A_MEMCPY, (int)p->M.size() - 1});
}

void prog_free(int64_t h) {
  if (h > 0 && h <= (int64_t)PROGS.size()) PROGS[h - 1].reset();
}

void prog_clear() { PROGS.clear(); }

int64_t prog_runs(int64_t h) {
  Prog* p = get(h);
  return p ? p->runs : -1;
}

int64_t last_status() { return LAST; }

std::vector<int64_t> fallbacks() { return std::vector<int64_t>(NFALL, NFALL + 64); }

int64_t abi_version() { return 2; }

}  // namespace

TORCH_LIBRARY(kda_cpp, m) {
  m.def("run(int h, Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor A, Tensor dt, Tensor st, Tensor? out) -> Tensor?", &run);
  m.def("run_pd(int h, Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor A, Tensor dt, Tensor st, Tensor wq, Tensor wk, "
        "Tensor wv, Tensor cq, Tensor ck, Tensor cv, Tensor cidx, Tensor hinit) -> Tensor?", &run_pd);
  m.def("prog_new(int device, int T, int H, int D, int B, int out_mode, Tensor? fixed_o, int[] checks, int[] same) -> int", &prog_new);
  m.def("prog_launch(int h, int fn, int[] grid, int block, int smem, int nctas, int pdl, int coop, int[] slots, int[] patches) -> ()",
        &prog_launch);
  m.def("prog_graph(int h, int exec) -> ()", &prog_graph);
  m.def("prog_memcpy(int h, int dst_tensor, int src, int bytes) -> ()", &prog_memcpy);
  m.def("prog_free(int h) -> ()", &prog_free);
  m.def("prog_clear() -> ()", &prog_clear);
  m.def("prog_runs(int h) -> int", &prog_runs);
  m.def("last_status() -> int", &last_status);
  m.def("fallbacks() -> int[]", &fallbacks);
  m.def("abi_version() -> int", &abi_version);
}
