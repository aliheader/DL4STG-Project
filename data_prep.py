"""Data preparation report for the AI651 mid-project update.
Produces: results/data_summary.csv, results/data_prep.json, figures fig_*.png
Run:  python data_prep.py   (paths at top; on Kaggle point them at /kaggle/input/...)"""
import os, json
os.environ["SMOKE"] = "1"
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import stfm_adapter as M

M.METR_H5 = os.environ.get("METR_H5", "/home/claude/data/metrla/metr-la.h5")
M.METR_ADJ = os.environ.get("METR_ADJ", "/home/claude/data/metrla/adj_mx.pkl")
M.BEIJING_DIR = os.environ.get("BEIJING_DIR", "/home/claude/data/beijing")
OUT = os.path.join(M.ROOT, "results"); os.makedirs(OUT, exist_ok=True)

def longest_gap(col):
    m = np.isnan(col).astype(int)
    if not m.any(): return 0
    d = np.diff(np.r_[0, m, 0]); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return int((e - s).max())

def summarise(data, cfg, unit, step_label):
    X = data["X"]; T, N = X.shape
    sp = M.build_splits(data, cfg)
    miss_node = np.isnan(X).mean(0) * 100
    A = data["A_dist"]; offdiag = (A > 0) & ~np.eye(N, dtype=bool)
    gaps = [longest_gap(X[:, i]) for i in range(N)]
    t = data["times"]
    return {
        "dataset": data["name"], "nodes": N, "timesteps": T, "step": step_label,
        "start": str(t[0].date()), "end": str(t[-1].date()),
        "target_unit": unit,
        "missing_%": round(float(np.isnan(X).mean() * 100), 2),
        "missing_%_worst_node": round(float(miss_node.max()), 1),
        "longest_gap_steps": int(max(gaps)),
        "value_mean": round(float(np.nanmean(X)), 2), "value_p90": round(float(np.nanpercentile(X, 90)), 1),
        "value_max": round(float(np.nanmax(X)), 1),
        "graph_edges(directed, no self)": int(offdiag.sum()),
        "graph_density_%": round(float(offdiag.mean() * 100), 1),
        "avg_in_degree": round(float(offdiag.sum(1).mean()), 1),
        "context_C": cfg.C, "horizon_H": cfg.H,
        "split_steps(train/val/test)": f"{sp['tr_end']}/{int(0.8*T)-sp['tr_end']}/{T-int(0.8*T)}",
        "anchors(train/val/test)": f"{len(sp['train'])}/{len(sp['val'])}/{len(sp['test'])}",
        "train_end": str(t[sp["tr_end"]].date()), "val_end": str(t[int(0.8 * T)].date()),
    }, miss_node

metr = M.load_metrla(); bj = M.load_beijing()
s_m, miss_m = summarise(metr, M.make_cfg("metrla"), "speed (mph)", "5 min")
s_b, miss_b = summarise(bj, M.make_cfg("beijing"), "PM2.5 (ug/m3)", "1 hour")

# wind graph statistics (Beijing)
W = bj["A_wind"]; N = W.shape[1]; off = ~np.eye(N, dtype=bool)
active = (W[:, off] > 0).sum(1)                          # edges kept per hour
s_b["wind_graph_active_edges_per_hour(mean)"] = round(float(active.mean()), 1)
s_b["wind_graph_edges_per_hour(p10/p90)"] = "{:.0f}/{:.0f}".format(*np.percentile(active, [10, 90]))
s_b["station_distance_km(min/median/max)"] = "{:.1f}/{:.1f}/{:.1f}".format(
    *np.percentile(bj["D_km"][off], [0, 50, 100]))
s_b["wind_speed_mean_m/s"] = round(float(np.nanmean(bj["ws"])), 2)

summary = pd.DataFrame([s_m, s_b]).set_index("dataset").T
summary.to_csv(f"{OUT}/data_summary.csv")
json.dump({"metrla": s_m, "beijing": s_b}, open(f"{OUT}/data_prep.json", "w"), indent=1)
print(summary.to_string())

# ---------- figures ----------
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# Fig 1: one week of METR-LA for 3 sensors that are neighbours on the graph
A = metr["A_dist"]; i = int(np.argmax(((A > 0) & ~np.eye(len(A), dtype=bool)).sum(1)))
nbrs = [j for j in np.argsort(-A[i]) if j != i][:2]
wk = slice(288 * 7, 288 * 14)
fig, ax = plt.subplots(figsize=(7, 2.6))
for k, c in zip([i] + nbrs, ["#185FA5", "#D85A30", "#1D9E75"]):
    ax.plot(metr["times"][wk], metr["X"][wk, k], lw=.7, c=c, label=f"sensor {k}")
ax.set_ylabel("speed (mph)"); ax.legend(frameon=False, ncol=3, loc="lower left")
ax.set_title("METR-LA: one week, three neighbouring sensors (gaps = missing readings)", loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_metrla_week.png", dpi=180); plt.close(fig)

# Fig 2: missing data per node, both datasets
fig, axs = plt.subplots(1, 2, figsize=(7, 2.4), gridspec_kw={"width_ratios": [3, 1.3]})
axs[0].bar(range(len(miss_m)), np.sort(miss_m)[::-1], color="#888780", width=1)
axs[0].set_title("METR-LA: % missing per sensor (sorted)", loc="left"); axs[0].set_ylabel("% missing")
axs[1].bar(range(len(miss_b)), miss_b, color="#888780")
axs[1].set_xticks(range(len(miss_b))); axs[1].set_xticklabels([s[:4] for s in bj["stations"]], rotation=90)
axs[1].set_title("Beijing: per station", loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_missing.png", dpi=180); plt.close(fig)

# Fig 3: Beijing graphs: distance (static) vs wind (changes every hour)
lat, lon, Ad = bj["lat"], bj["lon"], bj["A_dist"]
spd = bj["ws"].mean(1); act = (W[:, off] > 0).sum(1)
windy = int(np.argmax(np.where(act >= np.percentile(act, 90), spd, -1)))
calm = int(np.argmin(np.where(act <= np.percentile(act, 10), spd, np.inf)))
fig, axs = plt.subplots(1, 3, figsize=(9, 3.2), sharex=True, sharey=True)
def base(ax, title):
    ax.scatter(lon, lat, s=18, c="#185FA5", zorder=3); ax.set_title(title, loc="left", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
for a_ in range(N):
    for b_ in range(a_ + 1, N):
        w = max(Ad[a_, b_], Ad[b_, a_])
        if w > 0: axs[0].plot([lon[a_], lon[b_]], [lat[a_], lat[b_]], c="#888780", lw=2 * w, zorder=1)
base(axs[0], f"Distance graph (fixed)\n{int(((Ad>0)&off).sum())} directed edges")
for ax, t, name in [(axs[1], windy, "Wind graph, windy hour"), (axs[2], calm, "Wind graph, calm hour")]:
    Wt = W[t]
    for i in range(N):
        for j in range(N):
            if i != j and Wt[i, j] > 0:      # edge j -> i
                ax.annotate("", xy=(lon[i], lat[i]), xytext=(lon[j], lat[j]),
                            arrowprops=dict(arrowstyle="-|>", color="#D85A30", lw=.4 + 2 * Wt[i, j],
                                            alpha=.35 + .65 * Wt[i, j], shrinkA=4, shrinkB=4), zorder=2)
    base(ax, f"{name}: {str(bj['times'][t])[:13]}h\n{int((Wt[off] > 0).sum())} edges, mean wind {spd[t]:.1f} m/s")
for k, s_ in enumerate(bj["stations"]):
    if s_ in ("Huairou", "Shunyi", "Dingling", "Changping", "Gucheng", "Aotizhongxin"):
        axs[0].annotate(s_, (lon[k], lat[k]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_beijing_graph.png", dpi=180); plt.close(fig)

# Fig 4: Beijing PM2.5 over time with the spike threshold
fig, ax = plt.subplots(figsize=(7, 2.4))
daily = pd.DataFrame(bj["X"], index=bj["times"]).mean(axis=1).resample("D").mean()
ax.plot(daily.index, daily.values, lw=.7, c="#534AB7")
ax.axhline(s_b["value_p90"], ls="--", c="#D85A30", lw=.8, label=f"spike threshold = train p90 ({s_b['value_p90']})")
for d, lbl in [(s_b["train_end"], "train | val"), (s_b["val_end"], "val | test")]:
    ax.axvline(pd.Timestamp(d), c="k", lw=.6); ax.text(pd.Timestamp(d), ax.get_ylim()[1] * .92, " " + lbl, fontsize=7)
ax.set_ylabel("PM2.5, daily mean over stations"); ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_beijing_pm25.png", dpi=180); plt.close(fig)
print("figures written to", OUT)
