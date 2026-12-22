"""Task 3: report tables, built only from CSVs written by code.
Reads  {ROOT}/results/{metrla,beijing}.csv               (run_baselines.py)
       {ROOT}/results/chronos2_{dataset}[_diff].csv       (chronos2_zeroshot.ipynb)
       {ROOT}/results/graph_{dataset}[_diff|_lambda].csv, graph_stats.csv   (chronos2_graph.ipynb, Part 2)
Writes {OUT}/baselines.tex, {OUT}/chronos2.tex, {OUT}/graph.tex (if Part 2 results exist), {OUT}/summary.md
Usage: python make_tables.py [--root ROOT] [--out tables] [--suffix _quick]
ROOT defaults to $STFM_ROOT, else ./work. LaTeX needs \\usepackage{booktabs}."""
import os, re, argparse
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.environ.get("STFM_ROOT") or "./work")
ap.add_argument("--out", default="tables")
ap.add_argument("--suffix", default="", help="read chronos2_*{suffix}.csv, e.g. _quick")
args = ap.parse_args()
RES = os.path.join(args.root, "results")
os.makedirs(args.out, exist_ok=True)

DATASETS = ["metrla", "beijing"]
TITLE = {"metrla": ("METR-LA (speed, mph)", "METR-LA (speed, mph)"),
         "beijing": (r"Beijing PM2.5 ($\mu$g/m$^3$)", "Beijing PM2.5 (µg/m³)")}
DIG = {"metrla": 2, "beijing": 1}
STEP_MIN = {"metrla": 5, "beijing": 60}
BASELINES = [("last", "Persistence"), ("ha", "Historical average"), ("dlinear", "DLinear"),
             ("gcgru", "GC-GRU (distance graph)")]
TRAINED = {"dlinear", "gcgru"}
CHRONOS = [("persistence", "Persistence"), ("chronos2_uni", "Chronos-2 univariate"),
           ("chronos2_multi", "Chronos-2 multivariate")]
PM = {"tex": r" $\pm$ ", "md": " ± "}

def horizon_cols(df):
    return sorted([c for c in df.columns if re.fullmatch(r"MAE@\d+", c) and df[c].notna().any()],
                  key=lambda c: int(c.split("@")[1]))

def hlabel(ds, col, fmt):
    m = int(col.split("@")[1]) * STEP_MIN[ds]
    t = f"{m} min" if m < 60 else f"{m // 60} h"
    return f"@{t}" if fmt == "md" else f"@{t.replace(' ', '~')}"

def metric_cols(ds, df):
    return ["MAE"] + horizon_cols(df) + (["MAE_spike"] if ds == "beijing" else [])

def header(ds, cols, fmt):
    lab = {"MAE": "MAE", "MAE_spike": "MAE spike" if fmt == "md" else r"MAE$_{\mathrm{spike}}$"}
    return [lab.get(c) or ("MAE " + hlabel(ds, c, fmt)) for c in cols]

def tex_table(rows, head, align, panel_title):
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule",
             r"\multicolumn{%d}{l}{\textbf{%s}} \\" % (len(head), panel_title), r"\midrule",
             " & ".join(head) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "MIDRULE" else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)

def md_table(rows, head):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows if r != "MIDRULE"]
    return "\n".join(out)

def read(path):
    if not os.path.exists(path):
        print(f"MISSING: {path} -> that table panel is skipped"); return None
    return pd.read_csv(path)

# ---------------- baselines: mean ± std over seeds ----------------
def baseline_rows(ds, df, fmt):
    d = DIG[ds]
    if "drop_k" in df: df = df[df["drop_k"] == 0]
    df = df[df.model.isin([m for m, _ in BASELINES])]
    cols = metric_cols(ds, df)
    g = df.groupby(["model", "graph", "frac"])[cols]
    mean, std, n = g.mean(), g.std(), g.count()["MAE"]
    rows = []
    for model, name in BASELINES:
        for key in [k for k in mean.index if k[0] == model]:
            if fmt == "tex" and model in TRAINED and n[key] < 3:
                print(f"WARNING {ds}: {model} frac={key[2]} has {n[key]} seed(s), expected 3")
            cells = []
            for c in cols:
                mu, sd = mean.loc[key, c], std.loc[key, c]
                cells.append(f"{mu:.{d}f}" + (PM[fmt] + f"{sd:.{d}f}" if model in TRAINED and n[key] > 1 else ""))
            frac = f"{key[2] * 100:g}" + ("\\%" if fmt == "tex" else "%") if model in TRAINED else "--"
            rows.append([name, frac] + cells + ([str(n[key])] if fmt == "md" else []))
    seeds = sorted(df[df.model.isin(TRAINED)].seed.unique().tolist())
    return rows, ["Model", "Train data"] + header(ds, cols, fmt) + (["Seeds"] if fmt == "md" else []), seeds

def chronos_rows(ds, res, diff, fmt):
    # the plan's table: iid bootstrap CIs, paired Δ row
    d = DIG[ds]; cols = metric_cols(ds, res); r = res.set_index("model")
    rows = []
    for model, name in CHRONOS:
        if model not in r.index:
            if fmt == "tex": print(f"WARNING {ds}: no row for {model}")
            continue
        x = r.loc[model]
        cells = [f"{x['MAE']:.{d}f} [{x['MAE_ci_low']:.{d}f}, {x['MAE_ci_high']:.{d}f}]"]
        cells += [f"{x[c]:.{d}f}" for c in cols[1:]]
        rows.append([name] + cells)
    if diff is not None and len(diff):
        x = diff.iloc[0]
        delta = r"$\Delta$ MAE (uni $-$ multi)" if fmt == "tex" else "Δ MAE (uni − multi)"
        rows += ["MIDRULE", [delta, f"{signed(x['MAE_diff'], d, fmt)} [{signed(x['ci_low'], d, fmt)}, {signed(x['ci_high'], d, fmt)}]"]
                 + [""] * (len(cols) - 1)]
    head = ["Model", "MAE [95% CI]" if fmt == "md" else r"MAE [95\% CI]"] + header(ds, cols, fmt)[1:]
    n_anchors = int(r["n_anchors"].iloc[0]); stride = int(r["anchor_stride"].iloc[0]) if "anchor_stride" in r else 1
    return rows, head, n_anchors, stride

def signed(v, d, fmt):
    s = f"{v:.{d}f}"
    if float(s) == 0: s = s.lstrip("-")                 # no "−0.00"
    return s.replace("-", "$-$" if fmt == "tex" else "−")

def robustness_md(ds, res, diff, sens):
    """Extra check beyond the plan (summary.md only): block-bootstrap CIs, per-horizon Δ, block-length sensitivity."""
    if diff is None or "ci_low_block" not in diff: return []
    d = DIG[ds]; x = diff.iloc[0]; r = res.set_index("model"); bh = int(x["block_hours"])
    f = lambda v: signed(v, d, "md")
    hs = sorted([c.split("@")[1] for c in diff.columns if c.startswith("MAE_diff@")], key=int)
    rows = [["Δ MAE (uni − multi)", f"{f(x['MAE_diff'])} [{f(x['ci_low'])}, {f(x['ci_high'])}]",
             f"[{f(x['ci_low_block'])}, {f(x['ci_high_block'])}]"]]
    rows += [[f"Δ MAE {hlabel(ds, 'MAE@' + h, 'md')}", f(x[f"MAE_diff@{h}"]), f"[{f(x[f'ci_low_block@{h}'])}, {f(x[f'ci_high_block@{h}'])}]"] for h in hs]
    rows += [[f"MAE {name}", f"{r.loc[m, 'MAE']:.{d}f} [{r.loc[m, 'MAE_ci_low']:.{d}f}, {r.loc[m, 'MAE_ci_high']:.{d}f}]",
              f"[{r.loc[m, 'MAE_ci_low_block']:.{d}f}, {r.loc[m, 'MAE_ci_high_block']:.{d}f}]"]
             for m, name in CHRONOS if m in r.index and "MAE_ci_low_block" in r]
    out = [f"### Robustness check (beyond the plan): {TITLE[ds][1]}", "",
           f"_Neighbouring test windows overlap, so the plan's bootstrap (single windows) can give CIs that are too narrow. "
           f"A moving-block bootstrap resamples {bh} h blocks of consecutive windows instead (1000 resamples, paired). "
           "It changes no number in the tables above._", "",
           md_table(rows, ["Quantity", "Estimate [plan's 95% CI]", f"{bh} h block-bootstrap 95% CI"]), ""]
    if sens is not None:
        g = lambda v: f"{v:.{d + 1}f}"
        srows = [["single windows (plan)" if b == "iid" else f"{h} h blocks", str(n), f"[{g(lo)}, {g(hi)}]", f"[{g(ml)}, {g(mh)}]"]
                 for b, h, n, lo, hi, ml, mh in sens[["bootstrap", "block_hours", "n_blocks", "diff_ci_low", "diff_ci_high",
                                                      "multi_MAE_ci_low", "multi_MAE_ci_high"]].itertuples(index=False)]
        out += ["Sensitivity to the block length:", "",
                md_table(srows, ["Resampling unit", "Blocks", "Δ MAE 95% CI", "Multivariate MAE 95% CI"]), ""]
    return out

tex_b, tex_c, md = [], [], ["# Results summary", "", "Generated by `make_tables.py` from the results CSVs.", ""]
b_seeds, c_notes, robust = set(), [], []
for ds in DATASETS:
    df = read(os.path.join(RES, f"{ds}.csv"))
    if df is not None:
        rows, head, seeds = baseline_rows(ds, df, "tex")
        b_seeds.update(seeds)
        tex_b.append(tex_table(rows, head, "ll" + "r" * (len(head) - 2), TITLE[ds][0]))
        rows_md, head_md, _ = baseline_rows(ds, df, "md")
        md += [f"## Baselines: {TITLE[ds][1]}", "", md_table(rows_md, head_md), ""]
    res = read(os.path.join(RES, f"chronos2_{ds}{args.suffix}.csv"))
    diff = read(os.path.join(RES, f"chronos2_{ds}_diff{args.suffix}.csv"))
    if res is not None:
        rows, head, n_a, stride = chronos_rows(ds, res, diff, "tex")
        tex_c.append(tex_table(rows, head, "l" + "r" * (len(head) - 1), TITLE[ds][0]))
        rows_md, head_md, _, _ = chronos_rows(ds, res, diff, "md")
        note = f"{TITLE[ds][1]}: {n_a} test windows" + (f" (every {stride}th test anchor)" if stride > 1 else " (all test anchors)")
        c_notes.append(note.replace("µg/m³", r"$\mu$g/m$^3$"))
        md += [f"## Chronos-2 zero-shot: {TITLE[ds][1]}", "", f"_{note}; 95% CI from 1000 bootstrap resamples of test windows; Δ is a paired bootstrap._", "",
               md_table(rows_md, head_md), ""]
        sens_path = os.path.join(RES, f"chronos2_{ds}_ci_sensitivity{args.suffix}.csv")
        robust += robustness_md(ds, res, diff, pd.read_csv(sens_path) if os.path.exists(sens_path) else None)
if robust:
    md += ["## Robustness checks (beyond the plan)", ""] + robust

def wrap(tables, caption, label):
    body = "\n\n\\vspace{6pt}\n\n".join(tables)
    return ("% Generated by make_tables.py from results CSVs. Needs \\usepackage{booktabs}.\n"
            "\\begin{table*}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n" + body +
            f"\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table*}}\n")

# ---------------- Part 2: graph-guided mixing (chronos2_graph.ipynb) ----------------
# (row key, label, {dataset: (graph, mode)})
GRAPH_ROWS = [("uni", "Chronos-2 univariate", None), ("multi", "Chronos-2 multivariate (all-to-all)", None),
              ("random", "+ random graph (mean ± std, 3 seeds)", {"metrla": ("random", "soft"), "beijing": ("random", "soft")}),
              ("main", "+ road / distance graph (soft)", {"metrla": ("road", "soft"), "beijing": ("dist", "soft")}),
              ("wind", "+ wind graph (soft)", {"beijing": ("wind", "soft")}),
              ("hard", "+ hard mask (road / wind graph)", {"metrla": ("road", "hard"), "beijing": ("wind", "hard")}),
              ("topk", "+ top-8 road graph (soft)", {"metrla": ("topk", "soft")}),
              ("road_rev", "+ reversed road graph (soft)", {"metrla": ("road_rev", "soft")}),
              ("diffusion", "+ diffusion graph (soft)", {"metrla": ("diffusion", "soft")}),
              ("pcorr", "+ partial-correlation graph (soft)", {"metrla": ("pcorr", "soft"), "beijing": ("pcorr", "soft")})]

def graph_cells(ds, key, spec, g, gd, p1d, fmt):
    """(MAE [iid CI] or mean ± std, Δ vs multi [block CI], selected λ) for one table row, or None if not run."""
    d = DIG[ds]; f = lambda v: signed(v, d + 1, fmt)                  # Δ: one more decimal than MAE (Δs are small)
    ci = lambda lo, hi: f"[{lo:.{d}f}, {hi:.{d}f}]"
    if key in ("uni", "multi"):
        x = g[(g.graph == "none") & (g["mode"] == ("univariate" if key == "uni" else "all-to-all"))]
        if not len(x): return None
        x = x.iloc[0]; mae = f"{x['MAE']:.{d}f} {ci(x['MAE_ci_low'], x['MAE_ci_high'])}"
        if key == "multi": return mae, "--" if fmt == "tex" else "—", None
        if p1d is None or "ci_low_block" not in p1d: return mae, "", None
        y = p1d.iloc[0]                                   # Part 1: uni - multi -> multi - uni
        return mae, f"{f(-y['MAE_diff'])} [{f(-y['ci_high_block'])}, {f(-y['ci_low_block'])}]", None
    if ds not in spec: return None
    gname, mode = spec[ds]
    x = g[(g.graph == gname) & (g["mode"] == mode)]
    if not len(x): return None
    dref = gd[(gd.reference == "chronos2_multi") & (gd["mode"] == mode)
              & (gd.graph == ("random (mean)" if gname == "random" else gname))]
    delta = f"{f(dref.iloc[0]['MAE_diff'])} [{f(dref.iloc[0]['ci_low_block'])}, {f(dref.iloc[0]['ci_high_block'])}]" if len(dref) else ""
    if gname == "random":
        mae = f"{x['MAE'].mean():.{d}f}{PM[fmt]}{x['MAE'].std():.{d}f}" if len(x) > 1 else f"{x['MAE'].iloc[0]:.{d}f}"
        lam = "/".join(f"{v:g}" for v in x.sort_values("seed")["lam"]) if mode == "soft" else None
    else:
        x = x.iloc[0]; mae = f"{x['MAE']:.{d}f} {ci(x['MAE_ci_low'], x['MAE_ci_high'])}"
        lam = f"{x['lam']:g}" if mode == "soft" else None
    return mae, delta, lam

gres = {ds: read(os.path.join(RES, f"graph_{ds}{args.suffix}.csv")) for ds in DATASETS}
gdif = {ds: read(os.path.join(RES, f"graph_{ds}_diff{args.suffix}.csv")) for ds in DATASETS}
p1dif = {ds: (pd.read_csv(p) if os.path.exists(p := os.path.join(RES, f"chronos2_{ds}_diff{args.suffix}.csv")) else None)
         for ds in DATASETS}
gds = [ds for ds in DATASETS if gres[ds] is not None and gdif[ds] is not None]
if gds:
    def graph_table(fmt):
        dash = "--" if fmt == "tex" else "—"
        rows, lams = [], []
        for key, label, spec in GRAPH_ROWS:
            cells, any_run = [], False
            for ds in gds:
                c = graph_cells(ds, key, spec, gres[ds], gdif[ds], p1dif[ds], fmt)
                any_run |= c is not None
                cells += [c[0], c[1]] if c else [dash, dash]
                if c and c[2]: lams.append(f"{'METR-LA' if ds == 'metrla' else 'Beijing'} {spec[ds][0]} {c[2]}")
            if any_run:
                lab = label.replace("±", r"$\pm$") if fmt == "tex" else label
                rows.append([lab] + cells)
                if key == "multi": rows.append("MIDRULE")
        return rows, lams
    ci_h = {"tex": (r"MAE [95\% CI]", r"$\Delta$ vs multi [block CI]"), "md": ("MAE [95% CI]", "Δ vs multi [block CI]")}
    rows, lams = graph_table("tex")
    tops = " & ".join(r"\multicolumn{2}{c}{%s}" % TITLE[ds][0] for ds in gds)
    rules = " ".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(gds)))
    lines = [r"\begin{tabular}{l" + "rr" * len(gds) + "}", r"\toprule", " & " + tops + r" \\", rules,
             " & ".join(["Model"] + list(ci_h["tex"]) * len(gds)) + r" \\", r"\midrule"]
    lines += [r"\midrule" if r == "MIDRULE" else " & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    bh = int(gres[gds[0]]["block_hours"].iloc[0])
    cap = ("Chronos-2 zero-shot with graph-guided group attention. MAE with 95\\% bootstrap CI (1000 resamples of test "
           f"windows); $\\Delta$ vs multi $=$ MAE(all-to-all) $-$ MAE(row), $>0$ means the row is better, with a paired "
           f"{bh}\\,h block-bootstrap 95\\% CI. Random graph: same number of edges as the road / distance graph, "
           "mean $\\pm$ std over 3 seeds, $\\Delta$ from the per-window mean error over seeds. $\\Delta$ has one more decimal than MAE. Soft-bias $\\lambda$ chosen on "
           "validation only" + (" (" + "; ".join(lams).replace("_", "\\_") + ")" if lams else "") + ". "
           + "; ".join(c_notes) + ".")
    open(os.path.join(args.out, "graph.tex"), "w").write(wrap(["\n".join(lines)], cap, "tab:graph"))
    rows_md, lams_md = graph_table("md")
    head_md = ["Model"] + [f"{TITLE[ds][1]} {h}" for ds in gds for h in ci_h["md"]]
    md += ["## Graph-guided mixing (Part 2)", "",
           f"_MAE with the iid 95% CI; Δ vs multi = MAE(all-to-all) − MAE(row), > 0 means the row is better, paired {bh} h "
           f"block-bootstrap 95% CI; Δ has one more decimal than MAE. Selected λ (validation): {'; '.join(lams_md) or '—'}._", "",
           md_table(rows_md, head_md), ""]
    for ds in gds:
        d = DIG[ds]; f = lambda v: signed(v, d + 1, "md")
        dr = gdif[ds][gdif[ds].reference == "random"]
        if len(dr):
            md += [f"### Real graph vs random graph: {TITLE[ds][1]}", "",
                   md_table([[c.replace("MAE(random) - MAE(", "").rstrip(")"), f(x.MAE_diff), f"[{f(x.ci_low)}, {f(x.ci_high)}]",
                              f"[{f(x.ci_low_block)}, {f(x.ci_high_block)}]"]
                             for c, x in zip(dr.comparison, dr.itertuples())],
                            ["Graph run", "Δ = MAE(random) − MAE(graph)", "iid 95% CI", f"{bh} h block 95% CI"]), ""]
        lp = os.path.join(RES, f"graph_{ds}_lambda{args.suffix}.csv")
        if os.path.exists(lp):
            lt = pd.read_csv(lp)
            lt["name"] = lt.graph + lt.seed.map(lambda s: "" if pd.isna(s) else f" (seed {int(s)})")
            piv = lt[lt["mode"].fillna("") != ""].pivot_table(index="name", columns="lam", values="val_MAE", sort=False)
            ref = lt[lt["mode"].fillna("") == ""]
            sel = lt[lt.selected.astype(str) == "True"].set_index("name")["lam"]
            md += [f"### λ selection on validation: {TITLE[ds][1]}", "",
                   f"_{int(lt.n_val_anchors.iloc[0])} validation windows; original Chronos-2 (λ = 0): "
                   f"{ref.val_MAE.iloc[0]:.{d + 2}f}_" if len(ref) else "", "",
                   md_table([[n] + [f"{v:.{d + 2}f}" for v in piv.loc[n]] + [f"{sel.get(n, float('nan')):g}"] for n in piv.index],
                            ["Graph"] + [f"λ = {c:g}" for c in piv.columns] + ["selected λ"]), ""]
    # per-dataset files, so results from two Colab accounts can simply be copied into one folder
    sts = [pd.read_csv(p) for ds in gds if os.path.exists(p := os.path.join(RES, f"graph_stats_{ds}{args.suffix}.csv"))]
    if sts:
        st = pd.concat(sts, ignore_index=True)
        md += ["### Graph statistics and homophily check", "",
               "_Edges per row = incoming links (self excluded); correlation of deseasonalised training series for linked "
               "pairs vs all pairs (= random pairs). Wind: averaged over test windows._", "",
               md_table([[r.dataset, r.graph + ("" if pd.isna(r.seed) or r.seed == "" else f" (seed {int(float(r.seed))})"),
                          f"{r.n_edges:.0f}", f"{r.edges_per_row_mean:.1f} ({r.edges_per_row_min}–{r.edges_per_row_max})",
                          f"{r.corr_linked:.3f}", f"{r.corr_random_pairs:.3f}"] for r in st.itertuples()],
                        ["Dataset", "Graph", "Edges", "Edges per row mean (min–max)", "Corr. linked", "Corr. random pairs"]), ""]

if tex_b:
    seeds_txt = ", ".join(str(s) for s in sorted(b_seeds))
    cap = (f"Baselines on the test set (MAE, real units). Trained models: mean $\\pm$ std over seeds {{{seeds_txt}}}; "
           "``Train data'' is the fraction of the training period used (most recent block). Persistence and historical "
           "average are deterministic. MAE$_{\\mathrm{spike}}$: targets above the training 90th percentile.")
    open(os.path.join(args.out, "baselines.tex"), "w").write(wrap(tex_b, cap, "tab:baselines"))
if tex_c:
    cap = ("Chronos-2 zero-shot, univariate (each sensor alone) vs.\\ multivariate (all sensors of a window as one task), "
           "with Persistence on the same windows. MAE with 95\\% bootstrap CI (1000 resamples of test windows); "
           "$\\Delta$ is the paired bootstrap difference, $>0$ means multivariate is better. " + "; ".join(c_notes) + ".")
    open(os.path.join(args.out, "chronos2.tex"), "w").write(wrap(tex_c, cap, "tab:chronos2"))
open(os.path.join(args.out, "summary.md"), "w").write("\n".join(md) + "\n")
print("wrote", ", ".join(os.path.join(args.out, f) for f in (["baselines.tex"] if tex_b else [])
                         + (["chronos2.tex"] if tex_c else []) + (["graph.tex"] if gds else []) + ["summary.md"]))
