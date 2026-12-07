"""opshare report: tables from e2e/opshare.py's jsonl files (pure Python; python3 -I e2e/opshare_report.py <dir or jsonl> ...).

Per model / TP: the module census and the linear-attention backend vLLM picked; TTFT per scenario and mode; the per-class split of the
profiled prefill as % of TTFT (unprofiled median; gap = TTFT - GPU busy) and as % of GPU busy; ours vs vllm (Kimi): where the TTFT change
comes from; the range-vs-name cross-check; the hook census check; the frozen $0 estimates next to the measured chunk8k values."""
import glob
import json
import os
import statistics
import sys

CL = ("la_op", "la_rest", "attn", "ffn", "comm", "layer_other", "model_other", "outside")
SHOW = (("la_op", "LA op"), ("la_rest", "LA rest"), ("LA", "LA layer"), ("attn", "full attn"), ("ffn", "MoE/FFN"), ("comm", "comm"),
        ("other", "other"), ("gap", "gap/idle"))
# frozen $0 estimates (PREREG §3): fractions of TTFT at 8K unless the key says busy
EST = {
    "kimi48": dict(op=(0.05, 0.06), layer=(0.13, 0.20)),
    "qwen35_27b": dict(op=(0.03, 0.09), layer=(0.23, 0.33)),
    "qwen35_35b_a3b": dict(op=(0.03, 0.09), layer=(0.23, 0.33)),
    "qwen3_next_80b_a3b": dict(op=(0.03, 0.09), layer=(0.23, 0.33)),
    "qwen35_9b": dict(op=(0.03, 0.09), layer=(0.23, 0.33)),
    "qwen35_4b": dict(op=(0.03, 0.09), layer=(0.23, 0.33)),
    "qwen35_2b": dict(op_busy=(0.10, 0.20)),
    "qwen35_0p8b": dict(op_busy=(0.10, 0.20)),
}


def load(paths):
    recs = []
    for p in paths:
        files = sorted(glob.glob(os.path.join(p, "**", "*.jsonl"), recursive=True)) if os.path.isdir(p) else [p]
        for f in files:
            if f.endswith("_rows.jsonl"):
                continue
            for line in open(f):
                line = line.strip()
                if line.startswith("{"):
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    r["_file"] = os.path.basename(f)
                    recs.append(r)
    return recs


def split(d, busy=None, ttft=None):
    """class ms dict -> the shown groups (ms)"""
    g = {k: d.get(k, 0.0) for k in CL}
    out = dict(la_op=g["la_op"], la_rest=g["la_rest"], LA=g["la_op"] + g["la_rest"], attn=g["attn"], ffn=g["ffn"], comm=g["comm"],
               other=g["layer_other"] + g["model_other"] + g["outside"])
    if ttft is not None and busy is not None:
        out["gap"] = ttft - busy
    return out


def pct(x, den):
    return f"{100 * x / den:5.1f}" if den else "  -  "


def main():
    recs = load(sys.argv[1:] or ["."])
    keys = []
    for r in recs:
        k = (r.get("label"), r.get("tp"))
        if k not in keys:
            keys.append(k)
    print("# opshare report\n")
    est_rows = []
    for lab, tp in keys:
        R = [r for r in recs if r.get("label") == lab and r.get("tp") == tp]
        meta = next((r for r in R if r["kind"] == "meta" and r.get("rank", 0) == 0), None)
        print(f"## {lab} TP{tp}\n")
        if meta:
            d = meta.get("desc", {})
            print(f"- {meta.get('gpu')} x{tp}, torch {meta.get('torch')}, vllm {meta.get('vllm')}, flashinfer {meta.get('flashinfer')}; "
                  f"boot {meta.get('boot_s')} s; eager {meta.get('eager')}; max_num_batched_tokens {meta.get('chunk')}")
            print(f"- {d.get('model_class')}: {d.get('n_layers')} layers = LA {d.get('la')} {d.get('la_cls')} + full attn {d.get('attn')} "
                  f"{d.get('attn_cls')}; FFN {d.get('ffn')} {d.get('ffn_cls')} {('MoE method ' + d['moe_method']) if d.get('moe_method') else ''}")
            print(f"- linear-attention prefill backend: {d.get('la_backend')}; op functions wrapped: {meta.get('wrapped')}; "
                  f"ninja on PATH at start: {meta.get('path_ninja')}")
        sc = [r for r in R if r["kind"] == "scen" and r.get("rank", 0) == 0]
        modes = meta.get("modes", ["vllm"]) if meta else ["vllm"]
        if sc:
            nv = [m for m in modes if m != "vllm"]
            sx = lambda m: "" if m == "ours" else "_" + m.replace(":", "_")    # noqa: E731
            print("\n| scenario | T | B | " + " | ".join(f"TTFT {m} (ms)" for m in modes)
                  + "".join(f" | {m} ÷ vllm | check {m} o / state" for m in nv) + " |")
            print("|---|---:|---:|" + "---:|" * len(modes) + "---:|---|" * len(nv))
            for r in sc:
                line = f"| {r['scen']} | {r['T']} | {len(r['lens'])} | " + " | ".join(f"{r.get('ms_' + m, float('nan')):.2f}" for m in modes)
                for m in nv:
                    ch = r.get("check_o_rel_max" + sx(m))
                    rt = r.get(f"ratio_{m.replace(':', '_')}_vllm")
                    line += f" | {rt:.3f}" if rt else " | -"
                    line += f" | {ch:.1e} / {r.get('check_state_rel_max' + sx(m), 0):.1e}" if ch is not None else " | -"
                print(line + " |")
            for r in sc:
                for k in ("fallbacks", "fallbacks_nocp"):
                    if r.get(k):
                        print(f"- {r['scen']}: {k} {r[k]} errors {r.get('errors' + k[9:])}")
                if r.get("nocp_map"):
                    print(f"- {r['scen']}: ours:nocp arms {r['nocp_map']}")
        stp = [r for r in R if r["kind"] == "step" and r.get("rank", 0) == 0]
        if stp:
            nv = [m for m in modes if m != "vllm"]
            print(f"\nStep rows (e2e/fair0_scen.py): ONE engine step k per call, median over reps; budget {stp[0].get('budget')}; "
                  "comp = n decodes + pieces tokens@ctx/prompt (ctx > 0: h0)\n")
            print("| row | k | valid | comp (want; actual == want?) | " + " | ".join(f"{m} step ms" for m in modes)
                  + "".join(f" | {m} ÷ vllm" for m in nv) + " | reps |")
            print("|---|---:|---|---|" + "---:|" * len(modes) + "---:|" * len(nv) + "---|")
            for r in stp:
                w = r.get("comp_want") or {}
                pc = " + ".join(f"{t}@{c}/{p}" for t, c, p in w.get("pieces", []))
                comp = (f"{w.get('n_dec')}d + " if w.get("n_dec") else "") + pc + f" [{w.get('tok')}]"
                line = (f"| {r['row']} | {r['k']} | {'yes' if r.get('valid') else '**INVALID**'} | {comp}; "
                        f"{'ok' if r.get('comp_ok') else 'MISMATCH'} | ")
                line += " | ".join(f"{r['ms_' + m]:.2f}" if r.get("ms_" + m) is not None else "-" for m in modes)
                for m in nv:
                    rt = r.get(f"ratio_{m.replace(':', '_')}_vllm")
                    line += f" | {rt:.3f}" if rt else " | -"
                print(line + " | " + "/".join(str(r.get("reps_" + m, 0)) for m in modes) + " |")
            for r in stp:
                if r.get("invalid"):
                    print(f"- {r['row']} INVALID: " + "; ".join(r["invalid"][:4]))
                ok = r.get("kda_lens_ok") or {}
                if ok and not all(ok.values()):
                    print(f"- {r['row']}: KDA call lens differ from fair0_scen's prediction for {[m for m, v in ok.items() if not v]}")
                if r.get("glm_stats"):
                    print(f"- {r['row']} glm (step k, summed over reps): {r['glm_stats']}")
        pr = [r for r in R if r["kind"] == "prof"]
        if not pr:
            print("\n(no profiled calls)\n")
            continue
        print("\nPer class, % of TTFT (the unprofiled median; gap = TTFT − GPU busy) / % of GPU busy; step rows: % of the measured step's "
              "median time and its own profile. "
              + ("Ranks averaged." if tp > 1 else ""))
        print("\n| scenario | mode | TTFT | busy | prof call | " + " | ".join(n for _, n in SHOW) + " |")
        print("|---|---|---:|---:|---:|" + "---|" * len(SHOW))
        by = {}
        for r in pr:
            by.setdefault((r["scen"], r["mode"]), []).append(r)
        for (s, m), rs in by.items():
            tt = rs[0].get("ttft_ms") or float("nan")
            busy = statistics.mean(r["busy_ms"] for r in rs)
            cls = {c: statistics.mean(r["ms"][c] for r in rs) for c in CL}
            g = split(cls, busy, tt)
            cells = []
            for k, _ in SHOW:
                v = g.get(k)
                cells.append("-" if v is None else f"{pct(v, tt)} / {pct(v, busy) if k != 'gap' else '  '}".rstrip(" /"))
            sl = f"{s} (step {rs[0].get('k')})" if rs[0].get("step") else s
            print(f"| {sl} | {m} | {tt:.2f} | {busy:.2f} | {statistics.mean(r['prof_call_ms'] for r in rs):.2f} | " + " | ".join(cells) + " |")
            if s in ("chunk8k",):
                est_rows.append((lab, tp, m, g, tt, busy))
        for om in [m for m in dict.fromkeys(r["mode"] for r in pr) if m != "vllm"]:
            if not any(r.get("mode") == "vllm" for r in pr):
                break
            print(f"\n{om} − vllm (ms; class sums of the profiled call, TTFT from the timed reps):\n")
            print("| scenario | ΔTTFT | Δbusy | " + " | ".join(f"Δ{n}" for k, n in SHOW if k != "gap") + " |")
            print("|---|---:|---:|" + "---:|" * (len(SHOW) - 1))
            for s in dict.fromkeys(r["scen"] for r in pr):
                a = [r for r in pr if r["scen"] == s and r["mode"] == om]
                b = [r for r in pr if r["scen"] == s and r["mode"] == "vllm"]
                if not a or not b:
                    continue
                ga = split({c: statistics.mean(r["ms"][c] for r in a) for c in CL})
                gb = split({c: statistics.mean(r["ms"][c] for r in b) for c in CL})
                dt = (a[0].get("ttft_ms") or 0) - (b[0].get("ttft_ms") or 0)
                db = statistics.mean(r["busy_ms"] for r in a) - statistics.mean(r["busy_ms"] for r in b)
                print(f"| {s} | {dt:+.2f} | {db:+.2f} | " + " | ".join(f"{ga[k] - gb[k]:+.2f}" for k, _ in SHOW if k != "gap") + " |")
        # census + cross-check
        d = meta.get("desc", {}) if meta else {}
        print("\nChecks (per profiled call): ranges opened vs the census; op by range vs by kernel-name family; activities without a launch.\n")
        for r in pr:
            rc = r.get("ranges", {})
            ok = (rc.get("opshare::la_mod", 0) == d.get("la") and rc.get("opshare::attn", 0) == d.get("attn")
                  and rc.get("opshare::ffn", 0) == d.get("ffn") and rc.get("opshare::la_op", 0) >= d.get("la", 0))
            x = r.get("xcheck", {})
            print(f"- r{r.get('rank', 0)} {r['scen']} {r['mode']}: census {'OK' if ok else 'MISMATCH'} {rc}; op range {x.get('op_by_range_ms')} "
                  f"ms vs name {x.get('op_by_name_ms')} ms; no-launch {r.get('n_nolaunch')}/{r.get('n_gpu')}; comm from {r.get('comm_from')}")
            for side in ("range_only", "name_only"):
                for n, v, k in (x.get(side) or [])[:3]:
                    print(f"    {side}: {v:.3f} ms x{k} {n}")
        print("\nTop kernels per class (first profiled call):\n")
        r0 = pr[0]
        for c in CL:
            for n, v, k in r0["top"].get(c, [])[:4]:
                print(f"- {r0['scen']} {r0['mode']} {c}: {v:.3f} ms x{k} {n}")
        print()
    if est_rows:
        print("## Frozen $0 estimates vs measured (chunk8k)\n")
        print("| model | TP | mode | LA op % TTFT (est) | LA layer % TTFT (est) | LA op % busy (est) |")
        print("|---|---:|---|---|---|---|")
        for lab, tp, m, g, tt, busy in est_rows:
            e = EST.get(lab, {})
            f = lambda k: f"{e[k][0] * 100:.0f}–{e[k][1] * 100:.0f}" if k in e else "-"   # noqa: E731
            print(f"| {lab} | {tp} | {m} | {pct(g['la_op'], tt)} ({f('op')}) | {pct(g['LA'], tt)} ({f('layer')}) | "
                  f"{pct(g['la_op'], busy)} ({f('op_busy')}) |")


if __name__ == "__main__":
    main()
