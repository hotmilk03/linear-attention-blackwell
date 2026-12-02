"""ncu raw CSV (`ncu -i rep.ncu-rep --page raw --csv [--print-nvtx-rename kernel]`) -> per-arm metric table (pure python; no GPU).

Row -> arm assignment, first that applies:
  nvtx   kernel names prefixed `kda:<i>:<arm>/` (tools/ncu.py wraps each profiled call in that NVTX range; ncu ran with --nvtx and was
         exported with --print-nvtx-rename kernel)
  map    a --count map (tools/ncu.py --count) whose every arm recorded > 0 kernels: rows taken in launch order, n_kernels per arm, names checked
  name   the arm order of the ncu log ('NCU RUN OK <arm>' lines) and kernel names: each profiled call = [ring-reset Fill kernel] + main kernel(s)
         (the persistent `_pkd`; TIRx front + chain) + trailing back-end kernels; a Fill row, or a second main row, opens the next arm
Per arm: the main kernel's metrics (the longest `_pkd`; TIRx: the chain kernel, durations summed), other kernels listed with durations.
Deltas: vs a named base arm (--base), or vs the previous arm of the same sub-ladder (--delta prev)."""
import csv
import json
import re

NCU_METRICS = ("gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,sm__cycles_elapsed.max,sm__cycles_active.avg,sm__cycles_active.max,"
               "sm__cycles_active.sum,sm__pipe_tc_cycles_active.avg,sm__pipe_tc_cycles_active.max,sm__pipe_tc_cycles_active.sum,"
               "sm__inst_executed_pipe_tc.sum,smsp__inst_executed.sum,smsp__inst_executed.max,smsp__issue_active.avg.pct_of_peak_sustained_active,"
               "smsp__issue_active.max.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,"
               "launch__grid_size,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,"
               "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum,"
               "smsp__sass_inst_executed_op_shared_ld.sum,smsp__sass_inst_executed_op_shared_st.sum")
NCU_SECTIONS = ("SpeedOfLight", "WarpStateStats", "SchedulerStats", "InstructionStats", "MemoryWorkloadAnalysis_Tables")
NCU_FLAGS = ("--profile-from-start", "off", "--clock-control", "none", "--cache-control", "none", "--nvtx")
# the raw metrics a table reads (NCU_KEYS of the abln round); ncu_arm_metrics derives the columns below from them
NCU_KEYS = [("gpu__time_duration.sum", "kernel us"), ("sm__cycles_elapsed.avg.per_second", "clock GHz"),
            ("sm__pipe_tc_cycles_active.max", "TC busy max-SM (cyc)"), ("sm__pipe_tc_cycles_active.sum", "TC busy sum"),
            ("sm__cycles_active.max", "active max-SM (cyc)"), ("sm__cycles_active.sum", "active sum"),
            ("smsp__inst_executed.sum", "instr (warp)"), ("smsp__inst_executed.max", "instr max-SMSP"),
            ("smsp__issue_active.max.pct_of_peak_sustained_active", "issue max-SMSP %"),
            ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", "smem ld bank conflicts"),
            ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum", "smem st bank conflicts"),
            ("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum", "smem ld wavefronts"),
            ("smsp__sass_inst_executed_op_shared_ld.sum", "smem ld instr"),
            ("memory_l1_wavefronts_shared", "smem wavefronts"), ("memory_l1_wavefronts_shared_ideal", "smem wavefronts ideal"),
            ("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio", "stall long_sb"),
            ("smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio", "stall barrier"),
            ("smsp__average_warps_issue_stalled_wait_per_issue_active.ratio", "stall wait"),
            ("lts__t_sector_hit_rate.pct", "L2 hit %"), ("dram__bytes_read.sum", "DRAM rd MB")]
NCU_COLS = [("dur_us", "main µs", "{:.1f}"), ("total_us", "call µs", "{:.1f}"), ("ghz", "SM GHz", "{:.3f}"),
            ("tc_chain_pct", "TC busy chain-SM %", "{:.1f}"), ("tc_gpu_pct", "TC busy GPU %", "{:.1f}"), ("inst_M", "warp instr (M)", "{:.1f}"),
            ("issue_max_pct", "max-SMSP issue %", "{:.1f}"), ("bank_ld_M", "smem ld bank confl. (M)", "{:.2f}"),
            ("wf_req_ld", "smem ld wf / req", "{:.2f}"), ("wf_req_st", "smem st wf / req", "{:.2f}"), ("stall_lsb", "stall long_sb", "{:.2f}"),
            ("stall_bar", "stall barrier", "{:.2f}"), ("l2_hit", "L2 hit %", "{:.1f}")]
DELTA_PCT = ("dur_us", "total_us", "inst_M", "bank_ld_M")
NVTX = re.compile(r"^kda:(\d+):([^/]+)/(.*)$")


def _f(r, col, k):
    try:
        return float(r[col[k]].replace(",", "")) if k in col and r[col[k]] not in ("", "n/a") else None
    except ValueError:
        return None


def kind(name):
    n = name.lower()
    if "_pkd" in n or "kda_front_kernel" in n or "kda_chain_kernel" in n:
        return "main"
    if n.startswith("cp_"):
        return "cp"
    if "fillfunctor" in n or "elementwise" in n:
        return "fill"
    return "other"


def read_raw(path):
    """raw CSV -> (col {header: index}, data rows); an NVTX prefix is split off the kernel name into the extra field '_nvtx' = (i, arm)"""
    rows = list(csv.reader(open(path, newline="", encoding="utf-8", errors="replace")))
    rows = [r for r in rows if r and not r[0].startswith("==")]
    if len(rows) < 3:
        return {}, []
    col = {h: i for i, h in enumerate(rows[0])}
    data = [list(r) for r in rows[2:] if len(r) == len(rows[0])]
    kn = col["Kernel Name"]
    col["_nvtx"] = len(rows[0])
    for r in data:
        m = NVTX.match(r[kn])
        if m:
            r[kn] = m.group(3)
            r.append((int(m.group(1)), m.group(2)))
        else:
            r.append(None)
    return col, data


def log_arms(path):
    """'NCU RUN OK <arm>' lines of an ncu log, in order, and the metrics ncu refused"""
    arms, refused = [], set()
    for line in open(path, errors="replace"):
        m = re.search(r"NCU RUN OK (\S+)", line)
        if m:
            arms.append(m.group(1))
        m = re.search(r"Unable to access the following \d+ metrics: (.*)", line)
        if m:
            refused |= {x.strip().rstrip(".") for x in m.group(1).split(",")}
        if "Failed to find metric" in line:
            refused.add(line.strip()[:120])
    return arms, sorted(refused)


def segment_nvtx(data, col):
    """rows by their NVTX range; an arm profiled twice keeps both calls apart (the second as '<arm>#<i>')"""
    out, name = {}, {}
    for r in data:
        t = r[col["_nvtx"]]
        if t is None:
            continue
        if t not in name:
            name[t] = t[1] if t[1] not in name.values() else f"{t[1]}#{t[0]}"
        out.setdefault(name[t], []).append(r)
    return out, []


def segment_map(data, col, mp):
    """rows in launch order, n_kernels per arm of the map (names checked on the first 30 characters)"""
    out, notes, i = {}, [], 0
    for e in mp:
        n = int(e.get("n_kernels") or 0)
        out[e["arm"]] = data[i:i + n]
        got = [_norm(r[col["Kernel Name"]])[:30] for r in out[e["arm"]]]
        want = [_norm(k)[:30] for k in e.get("kernels", [])]
        if got != want:
            notes.append(f"{e['arm']}: map kernels {[w[:24] for w in want]} != rows {[g[:24] for g in got]}")
        i += n
    if i != len(data):
        notes.append(f"map covers {i} kernels, the CSV has {len(data)}")
    return out, notes


def segment_name(data, col, arms):
    """the abln rule: a Fill row opens the next arm's call (or the first), a main row opens it when the current arm has its main kernel
    already (TIRx: its chain kernel follows its front kernel)"""
    out, notes = {}, []
    i, cur, have_main = -1, None, False
    for r in data:
        nm = r[col["Kernel Name"]]
        k = kind(nm)
        tirx = "kda_chain_kernel" in nm.lower()
        if (k == "fill" and (cur is None or have_main)) or (k == "main" and (cur is None or (have_main and not tirx))):
            i += 1
            if i >= len(arms):
                notes.append(f"extra kernel {nm[:40]} (ID {r[col['ID']]}) beyond the profiled arms: dropped")
                continue
            cur, have_main = arms[i], False
            out[cur] = []
        out[cur].append(r)
        if k == "main":
            have_main = True
    for a in arms:
        if a not in out or not any(kind(r[col["Kernel Name"]]) == "main" for r in out.get(a, [])):
            notes.append(f"{a}: no main kernel assigned")
    return out, notes


def _norm(n):
    return re.sub(r"at::native::", "at::", n)[:60]


def map_check(seg, col, mp, method="name"):
    """the abln cross-check of a name / nvtx assignment against a --count map"""
    notes = []
    for e in mp:
        if method != "name" and e["arm"] not in seg:
            continue
        got = [_norm(r[col["Kernel Name"]]) for r in seg.get(e["arm"], [])]
        want = [_norm(k) for k in e.get("kernels", [])]
        if want and [w[:30] for w in want] != [x[:30] for x in got]:
            notes.append(f"{e['arm']}: map kernels {[w[:24] for w in want]} != assigned {[x[:24] for x in got]}")
        elif not want and got:
            notes.append(f"{e['arm']}: map recorded 0 kernels (profiler warm-up); assigned {len(got)} by name")
    return notes


def segment(data, col, arms=None, mp=None):
    """-> ({arm: rows}, notes, method)"""
    if any(r[col["_nvtx"]] is not None for r in data):
        seg, notes = segment_nvtx(data, col)
        return seg, notes + (map_check(seg, col, mp, "nvtx") if mp else []), "nvtx"
    if mp and all(int(e.get("n_kernels") or 0) > 0 for e in mp):
        seg, notes = segment_map(data, col, mp)
        return seg, notes, "map"
    if not arms and mp:
        arms = [e["arm"] for e in mp]
    seg, notes = segment_name(data, col, arms or [])
    return seg, notes + (map_check(seg, col, mp) if mp else []), "name"


def arm_metrics(rs, col):
    """main-kernel metrics (ncu's units: gpu__time_duration us, sm__cycles_elapsed.avg.per_second GHz); other kernels listed"""
    mains = [r for r in rs if kind(r[col["Kernel Name"]]) == "main"]
    if not mains:                                   # e.g. a SOTA arm without a known main kernel: every non-Fill kernel counts
        mains = [r for r in rs if kind(r[col["Kernel Name"]]) != "fill"]
    aux = [(r[col["Kernel Name"]][:28], _f(r, col, "gpu__time_duration.sum")) for r in rs if r not in mains]
    m = dict(kernels=[r[col["Kernel Name"]][:40] for r in rs], aux=aux)
    if not mains:
        return m
    r = max(mains, key=lambda x: _f(x, col, "gpu__time_duration.sum") or 0)
    g = lambda k: _f(r, col, k)  # noqa: E731
    m["dur_us"] = sum(_f(x, col, "gpu__time_duration.sum") or 0 for x in mains)
    m["dur_parts"] = [(x[col["Kernel Name"]][:20], _f(x, col, "gpu__time_duration.sum")) for x in mains] if len(mains) > 1 else None
    m["total_us"] = m["dur_us"] + sum(v or 0 for n, v in aux if not n.lower().startswith("void at"))
    m["grid"] = g("launch__grid_size")
    m["ghz"] = g("sm__cycles_elapsed.avg.per_second")
    el = g("sm__cycles_elapsed.max")
    tcm, acm = g("sm__pipe_tc_cycles_active.max"), g("sm__cycles_active.max")
    m["tc_chain_pct"] = 100 * tcm / acm if (tcm and acm) else None
    m["tc_gpu_pct"] = g("sm__pipe_tc_cycles_active.avg.pct_of_peak_sustained_elapsed")
    m["tc_inst"] = g("sm__inst_executed_pipe_tc.sum")
    m["inst_M"] = (g("smsp__inst_executed.sum") or 0) / 1e6 or None
    m["inst_max_smsp_k"] = (g("smsp__inst_executed.max") or 0) / 1e3 or None
    m["issue_max_pct"] = 100 * g("smsp__inst_executed.max") / el if (g("smsp__inst_executed.max") and el) else None
    m["bank_ld_M"] = (g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum") or 0) / 1e6
    m["bank_st_M"] = (g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum") or 0) / 1e6
    wl, il = g("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"), g("smsp__sass_inst_executed_op_shared_ld.sum")
    ws = g("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum")
    is_ = (g("smsp__sass_inst_executed_op_shared_st.sum") or 0) + (g("smsp__inst_executed_op_shared_stsm.sum") or 0)
    m["wf_req_ld"] = wl / il if (wl and il and il >= 1e4) else None      # a ratio over < 1e4 instructions is not shown
    m["wf_req_st"] = ws / is_ if (ws and is_ and is_ >= 1e4) else None
    m["stall_lsb"] = g("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio")
    m["stall_bar"] = g("smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio")
    m["l2_hit"] = g("lts__t_sector_hit_rate.pct")
    m["dram_rd_MB"] = g("dram__bytes_read.sum")
    m["raw"] = {k: g(k) for k, _ in NCU_KEYS}
    return m


def cell(k, fm, v, ref):
    c = "" if v is None else fm.format(v)
    if ref and v is not None and ref.get(k) is not None:
        if k in DELTA_PCT and ref[k] and ref[k] >= (0.01 if k == "bank_ld_M" else 0):
            c += f" ({100 * (v / ref[k] - 1):+.0f}%)"
        elif k not in DELTA_PCT and k != "ghz":
            c += f" ({v - ref[k]:+.1f})" if abs(v - ref[k]) >= 0.05 else ""
    return c


def aux_cell(m):
    aux = ", ".join(f"{n.split('(')[0][:14]} {v:.1f}" for n, v in (m.get("aux") or []) if v is not None)
    if m.get("dur_parts"):
        aux = ", ".join(f"{n} {v:.1f}" for n, v in m["dur_parts"]) + ("; " + aux if aux else "")
    return aux


def table(per, order, base=None, ladders=None, labels=None):
    """markdown rows: [(label, arm, cells..., other kernels)]; Δ vs `base` (an arm), or with base None vs the previous arm of the same
    sub-ladder (ladders: {arm: sub-ladder name}; one ladder when None)"""
    rows, prev, prev_lad = [], None, None
    ref_b = per.get(base) if base else None
    for arm in order:
        lb = (labels or {}).get(arm, arm)
        m = per.get(arm)
        if not m:
            rows.append([lb, arm, "(not profiled)"])
            continue
        lad = (ladders or {}).get(arm)
        if lad != prev_lad:
            prev = None
        ref = ref_b if base else prev
        if base and arm == base:
            ref = None
        rows.append([lb, arm] + [cell(k, fm, m.get(k), ref) for k, _, fm in NCU_COLS] + [aux_cell(m)])
        prev, prev_lad = m, lad
    return rows


def md(rows):
    head = ["stage", "arm"] + [lb for _, lb, _ in NCU_COLS] + ["other kernels (µs)"]
    L = ["| " + " | ".join(head) + " |", "|---|---|" + "---:|" * len(NCU_COLS) + "---|"]
    for r in rows:
        L.append("| " + " | ".join(r) + " |" if len(r) > 3 else f"| {r[0]} | {r[1]} | {r[2]} |")
    return "\n".join(L)


def parse(raw, log=None, mp=None, arms=None):
    """raw CSV (+ ncu log, + --count map) -> dict(arms {arm: metrics}, order, notes, method, refused)"""
    col, data = read_raw(raw)
    la, refused = log_arms(log) if log else ([], [])
    mpa = json.loads(open(mp).read()).get("arms", []) if mp else None
    seg, notes, method = segment(data, col, arms or la, mpa)
    order = list(seg) if method == "nvtx" else [a for a in (arms or la or [e["arm"] for e in (mpa or [])]) if a in seg]
    per = {a: arm_metrics(rs, col) for a, rs in seg.items()}
    return dict(arms=per, order=order, notes=notes, method=method, refused=refused)
