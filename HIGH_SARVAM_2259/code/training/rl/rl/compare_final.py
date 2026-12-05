"""Paired test-set comparison of the RL pick against v2_best (and base), from run_eval.py per-record files.

    python -m rl.compare_final --rl eval/test/per_record_results.jsonl \
        [--v2 inputs/per_record_results_65_dep40.jsonl] [--base inputs/per_record_results_base.jsonl] \
        [--out eval/test] [--label rl] [--n-boot 2000]

Per metric: means of both runs, paired difference (A - B) with a 95% paired bootstrap CI over clip ids, on the
overall set and on the real / synthetic slices; latency medians and p90; clips with long pauses and with an
output/reference length ratio < 0.8 (the v10 failure); per-clip win rates. Writes final_comparison.json/.md.
Judge failures (t3_judge_fail / i1_judge_fail) are excluded per metric, pairwise. Base was run in "batched" Stage A
mode, so its latency numbers are not strictly comparable (flagged in the output).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# name -> (field or callable, higher_is_better, kind) ; kind "mean" = mean of per-clip values,
# "ratio" = sum(num)/sum(den) over clips (pooled), bootstrapped as a ratio of sums.
METRICS = {
    "metricx (T1, lower=better)": ("t1_metricx", False, "mean"),
    "chrF++ sentence mean (T2)": ("t2_chrf_sentence", True, "mean"),
    "MQM per 100 words (T3, lower=better)": ("t3_mqm_per100", False, "mean"),
    "T3 critical-error rate": ("t3_has_critical", False, "mean"),
    "intent pass rate (I1)": ("i1_pass", True, "mean"),
    "NLI contradiction rate (I2)": (("i2_contradictions", "i2_pairs"), False, "ratio"),
    "negation flip rate (I3)": (("i3_flips", "i3_neg_ref_sents"), False, "ratio"),
    "entity recall (E)": (("e_matched", "e_ref_n"), True, "ratio"),
    "UTMOS (A1)": ("a1_utmos", True, "mean"),
    "DNSMOS ovrl (A2)": ("a2_dnsmos_ovrl", True, "mean"),
    "long pauses per clip (A3)": ("a3_long_pauses", False, "mean"),
    "start offset s": ("start_offset", False, "mean"),
    "L3 context lag s": ("l3_ctx_lag", False, "mean"),
    "end offset s (L2)": ("l2_end_offset", False, "mean"),
    "LAAL s (L1)": ("l1_laal", False, "mean"),
    "length ratio hyp/ref words": ("_len_ratio", None, "mean"),
}
JUDGE_FAIL = {"t3_mqm_per100": "t3_judge_fail", "t3_has_critical": "t3_judge_fail", "i1_pass": "i1_judge_fail"}
LATENCY = ["start_offset", "l3_ctx_lag", "l2_end_offset", "l1_laal"]
# RL_FINAL_EVAL §6: RL worse than v2_best beyond the CI on any of these contradicts val
CONTRADICTION_KEYS = ["chrF++ sentence mean (T2)", "negation flip rate (I3)", "entity recall (E)", "UTMOS (A1)"]


def load(path) -> dict:
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            ref = len((r.get("ref_lex") or "").split())
            hyp = len((r.get("hyp_lex") or "").split())
            r["_len_ratio"] = hyp / ref if ref else None
            out[r["id"]] = r
    return out


def _val(r, field):
    if field in JUDGE_FAIL and r.get(JUDGE_FAIL[field]):
        return None
    v = r.get(field)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return float(v)


def _pairs(a, b, ids, spec, kind):
    """Arrays for the pairwise-valid clips: mean -> (x, y); ratio -> (xn, xd, yn, yd)."""
    if kind == "mean":
        xs, ys = [], []
        for i in ids:
            x, y = _val(a[i], spec), _val(b[i], spec)
            if x is not None and y is not None:
                xs.append(x); ys.append(y)
        return np.array(xs), np.array(ys)
    num, den = spec
    rows = [(a[i].get(num), a[i].get(den), b[i].get(num), b[i].get(den)) for i in ids]
    rows = [r for r in rows if None not in r]
    arr = np.array(rows, dtype=float).reshape(-1, 4)
    return tuple(arr[:, k] for k in range(4))


def _stat(arrs, kind, idx=None):
    if idx is not None:
        arrs = tuple(x[idx] for x in arrs)
    if kind == "mean":
        x, y = arrs
        return x.mean(), y.mean()
    xn, xd, yn, yd = arrs
    return (xn.sum() / xd.sum() if xd.sum() else np.nan), (yn.sum() / yd.sum() if yd.sum() else np.nan)


def compare(a: dict, b: dict, ids: list, n_boot: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for name, (spec, hib, kind) in METRICS.items():
        arrs = _pairs(a, b, ids, spec, kind)
        n = len(arrs[0])
        if n == 0:
            continue
        ma, mb = _stat(arrs, kind)
        boots = np.empty(n_boot)
        for k in range(n_boot):
            idx = rng.integers(0, n, n)
            xa, xb = _stat(arrs, kind, idx)
            boots[k] = xa - xb
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        d = ma - mb
        entry = dict(n=n, a=round(float(ma), 4), b=round(float(mb), 4), diff=round(float(d), 4),
                     ci95=[round(float(lo), 4), round(float(hi), 4)], higher_is_better=hib)
        if hib is not None:
            better = (lo > 0) if hib else (hi < 0)
            worse = (hi < 0) if hib else (lo > 0)
            entry["verdict"] = "A better" if better else "A worse" if worse else "n.s."
        if kind == "mean" and hib is not None:
            x, y = arrs
            gain = (x - y) if hib else (y - x)
            entry["win_rate"] = dict(win=round(float((gain > 1e-9).mean()), 4), loss=round(float((gain < -1e-9).mean()), 4),
                                     tie=round(float((np.abs(gain) <= 1e-9).mean()), 4))
        out[name] = entry
    return out


def latency_table(runs: dict, ids: list) -> dict:
    t = {}
    for f in LATENCY:
        t[f] = {}
        for label, run in runs.items():
            v = np.array([run[i][f] for i in ids if run[i].get(f) is not None], dtype=float)
            if len(v):
                t[f][label] = dict(median=round(float(np.median(v)), 3), p90=round(float(np.percentile(v, 90)), 3),
                                   mean=round(float(v.mean()), 3), n=len(v))
    return t


def failure_counts(run: dict, ids: list) -> dict:
    lr = [run[i]["_len_ratio"] for i in ids if run[i]["_len_ratio"] is not None]
    lp = [run[i].get("a3_long_pauses") for i in ids if run[i].get("a3_long_pauses") is not None]
    return dict(clips=len(ids), long_pause_clips=int(sum(1 for x in lp if x > 0)),
                length_ratio_lt_0_8=int(sum(1 for x in lr if x < 0.8)),
                empty_output=int(sum(1 for i in ids if not (run[i].get("hyp_lex") or "").strip())))


def slices(a: dict, b: dict, ids: list) -> dict:
    s = {"overall": ids}
    for name in ("real", "synthetic"):
        sub = [i for i in ids if a[i].get("slice") == name]
        if sub:
            s[name] = sub
    return s


def run(rl_path, v9_path, base_path, out_dir, label="rl", n_boot=2000) -> dict:
    rl = load(rl_path)
    refs = {"v2_best": load(v9_path)}
    if base_path and Path(base_path).is_file():
        refs["base"] = load(base_path)
    result = {"a": label, "rl_file": str(rl_path), "n_rl": len(rl), "comparisons": {}}
    for ref_name, ref in refs.items():
        ids = sorted(set(rl) & set(ref))
        comp = {"n_shared": len(ids), "slices": {}}
        if ref_name == "base":
            modes = {r.get("stage_a_mode") for r in ref.values()}
            comp["note"] = (f"base Stage A mode {sorted(map(str, modes))}: its latency is not strictly comparable "
                            "with calibrated-rebuild runs")
        for sl, sids in slices(rl, ref, ids).items():
            comp["slices"][sl] = dict(n=len(sids), metrics=compare(rl, ref, sids, n_boot))
        comp["latency"] = latency_table({label: rl, ref_name: ref}, ids)
        comp["failures"] = {label: failure_counts(rl, ids), ref_name: failure_counts(ref, ids)}
        result["comparisons"][ref_name] = comp
    v2 = result["comparisons"]["v2_best"]["slices"]["overall"]["metrics"]
    bad = [k for k in CONTRADICTION_KEYS if v9.get(k, {}).get("verdict") == "A worse"]
    result["contradicts_val"] = bad
    result["headline"] = (f"{label} is WORSE than v2_best beyond the 95% CI on: {', '.join(bad)}. "
                          "This contradicts the validation result; the user decides what to submit."
                          if bad else f"{label} is not worse than v2_best beyond the CI on chrF++, flips, "
                          "entity recall or UTMOS.")
    from .safety import check_write
    out = check_write(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "final_comparison.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out / "final_comparison.md").write_text(markdown(result), encoding="utf-8")
    return result


def markdown(res: dict) -> str:
    a = res["a"]
    lines = [f"# Final test comparison: {a}", "", f"**{res['headline']}**", ""]
    for ref, comp in res["comparisons"].items():
        lines += [f"## {a} vs {ref} ({comp['n_shared']} shared test ids)", ""]
        if comp.get("note"):
            lines += [f"> {comp['note']}", ""]
        for sl, d in comp["slices"].items():
            lines += [f"### {sl} (n={d['n']})", "", f"| metric | {a} | {ref} | diff | 95% CI | verdict | win/loss |",
                      "|---|---|---|---|---|---|---|"]
            for name, m in d["metrics"].items():
                wr = m.get("win_rate")
                wl = f"{wr['win']:.0%}/{wr['loss']:.0%}" if wr else ""
                lines.append(f"| {name} | {m['a']} | {m['b']} | {m['diff']:+} | [{m['ci95'][0]}, {m['ci95'][1]}] | "
                             f"{m.get('verdict', '')} | {wl} |")
            lines.append("")
        lines += ["### latency (s)", "", f"| metric | {a} median | {a} p90 | {ref} median | {ref} p90 |", "|---|---|---|---|---|"]
        for f, d in comp["latency"].items():
            x, y = d.get(a, {}), d.get(ref, {})
            lines.append(f"| {f} | {x.get('median')} | {x.get('p90')} | {y.get('median')} | {y.get('p90')} |")
        lines += ["", "### failure counts", "", "| run | clips | long-pause clips | length ratio < 0.8 | empty output |",
                  "|---|---|---|---|---|"]
        for k, f in comp["failures"].items():
            lines.append(f"| {k} | {f['clips']} | {f['long_pause_clips']} | {f['length_ratio_lt_0_8']} | {f['empty_output']} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--rl", required=True)
    ap.add_argument("--v9", default=str(root / "inputs/per_record_results_65_dep40.jsonl"))
    ap.add_argument("--base", default=str(root / "inputs/per_record_results_base.jsonl"))
    ap.add_argument("--out", default=str(root / "eval/test"))
    ap.add_argument("--label", default="rl")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    res = run(a.rl, a.v9, a.base, a.out, a.label, a.n_boot)
    print(res["headline"])
    for ref, comp in res["comparisons"].items():
        m = comp["slices"]["overall"]["metrics"]
        print(f"{a.label} vs {ref} (n={comp['n_shared']}): " + "; ".join(
            f"{k.split(' (')[0]} {v['diff']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]" for k, v in m.items()))


if __name__ == "__main__":
    main()
