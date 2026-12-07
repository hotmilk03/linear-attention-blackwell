"""Tables of an e2e sweep output dir (g0.jsonl, sub.jsonl): python e2e/summarize.py DIR
G0:  per shape, each backend's us and ours / best-FlashInfer.
SUB: per (model, TP, call), each backend's op / layer us, KDA share of the sublayer, and
     ours vs the best other backend: op ratio and the sublayer-level ratio (what the swap buys the sublayer)."""
import collections
import json
import pathlib
import sys


def rows(p):
    p = pathlib.Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.startswith("{")] if p.exists() else []


def main(d):
    d = pathlib.Path(d)
    G = rows(d / "g0.jsonl")
    if G:
        print("== G0: GDN points (us; ours = our KDA kernel with the gate broadcast; GVA q/k repeated)")
        by = collections.OrderedDict()
        for r in G:
            by.setdefault(r["shape"], {})[r["backend"]] = r
        for sh, R in by.items():
            t = {b: r["us"] for b, r in R.items() if "us" in r}
            fi = {b: v for b, v in t.items() if b.startswith("fi:")}
            best = min(fi.items(), key=lambda x: x[1]) if fi else None
            ratio = f"{t['ours'] / best[1]:.3f} vs {best[0]}" if best and "ours" in t else "-"
            err = {b: (r.get("error") or "")[:60] for b, r in R.items() if "error" in r}
            print(f"  {sh:16s} " + "  ".join(f"{b} {v:8.1f}" for b, v in t.items()) + f"   ours/bestFI {ratio}" + (f"  ERR {err}" if err else ""))
    S = rows(d / "sub.jsonl")
    if S:
        print("== SUB: KDA sublayers (op / layer us; share = op / layer; ours vs best other)")
        by = collections.OrderedDict()
        for r in S:
            by.setdefault((r["model"], r["tp"], r["H"], r["call"]), {})[r["backend"]] = r
        for (m, tp, H, c), R in by.items():
            ok = {b: r for b, r in R.items() if "op_us" in r}
            line = f"  {m:12s} tp{tp:<2d} H{H:<3d} {c:10s} "
            line += "  ".join(f"{b}[{r['gate']}{'*pad' if r.get('padded') else ''}{'!miss%d' % r['cute_misses'] if r.get('cute_misses') else ''}]"
                              f" {r['op_us']:.1f}/{r['layer_us']:.1f} ({r['share']:.2f})"
                              for b, r in ok.items())
            if "ours" in ok:
                oth = {b: r for b, r in ok.items() if b != "ours"}
                if oth:
                    bb, br = min(oth.items(), key=lambda x: x[1]["op_us"])
                    o = ok["ours"]
                    line += f"   | ours/{bb}: op {o['op_us'] / br['op_us']:.3f}, layer {o['layer_us'] / br['layer_us']:.3f}"
            bad = {b: (r.get("error") or r.get("unsupported") or "")[:50] for b, r in R.items() if "op_us" not in r}
            print(line + (f"   ({bad})" if bad else ""))


if __name__ == "__main__":
    main(sys.argv[1])
