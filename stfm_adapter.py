# %% [markdown]
# # Does a time-series foundation model need a graph?
# **AI651 project: frozen Chronos-Bolt + graph-attention adapter**
#
# Pipeline: load data → cache frozen Chronos forecasts ONCE → train a tiny graph adapter that
# corrects those forecasts using neighbouring sensors → compare with no-graph and from-scratch STGNN
# baselines, across graph types and training-data fractions (few-shot curve).
#
# **Kaggle settings:** Accelerator = GPU T4 (x1 is enough), Internet = ON, Persistence = Files.
# Run top to bottom. The Chronos cache is saved to `/kaggle/working/cache/` so later sessions skip it.
#
# Switch `DATASET` in the config cell between `"metrla"` and `"beijing"`.

# %%
# !pip install -q chronos-forecasting   # <- uncomment on Kaggle

# %%
import os, io, math, json, time, zipfile, pickle, urllib.request, random
from dataclasses import dataclass, field, asdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = os.environ.get("STFM_ROOT") or ("/kaggle/working" if os.path.exists("/kaggle") else os.path.abspath("./work"))
os.makedirs(f"{ROOT}/cache", exist_ok=True)
os.makedirs(f"{ROOT}/results", exist_ok=True)
print("device:", DEVICE, "| root:", ROOT)

# %% [markdown]
# ## 1. Config

# %%
@dataclass
class Cfg:
    dataset: str = "metrla"          # "metrla" | "beijing" | "synthetic" (local smoke test only)
    C: int = 288                     # context fed to Chronos (METR-LA: 288 = 1 day of 5-min steps)
    H: int = 12                      # forecast horizon (METR-LA: 12 = 60 min)
    L: int = 12                      # short raw history given to adapter / STGNN
    train_stride: int = 3            # subsample train anchors (Chronos cache cost)
    val_stride: int = 3
    test_stride: int = 1             # full test set
    qlevels: tuple = (0.1, 0.5, 0.9)
    chronos_model: str = "amazon/chronos-bolt-small"
    chronos_batch: int = 4096        # series per Chronos call; lower if you run out of GPU memory
    d: int = 64
    layers: int = 2
    heads: int = 4
    epochs: int = 30
    patience: int = 5
    batch: int = 64
    lr: float = 1e-3
    node_dropout: float = 0.0        # train-time station dropout (robustness experiment)
    seed: int = 0

def make_cfg(name):
    if name == "metrla":
        return Cfg(dataset="metrla", C=288, H=12, L=12)
    if name == "beijing":
        # hourly data: 1 week context, 24h horizon
        return Cfg(dataset="beijing", C=168, H=24, L=24, train_stride=2, val_stride=2, node_dropout=0.1)
    if name == "synthetic":
        return Cfg(dataset="synthetic", C=64, H=6, L=12, train_stride=2, val_stride=2, epochs=8, d=32, node_dropout=0.1)
    raise ValueError(name)

DATASET = "metrla"
cfg = make_cfg(DATASET)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# %% [markdown]
# ## 2. Data loading
# Every loader returns a dict with:
# `X` [T, N] float (NaN = missing), `times` (DatetimeIndex), `A_dist` [N, N] static distance graph,
# and optionally `A_wind` [T, N, N] (Beijing only).

# %%
def _download(url, path):
    if not os.path.exists(path):
        print("downloading", url)
        urllib.request.urlretrieve(url, path)
    return path

# ---------- METR-LA ----------
# Option A (recommended): in Kaggle "Add Data", search "METR-LA" and attach a dataset that contains
# metr-la.h5 (and ideally adj_mx.pkl). Point METR_H5 at it.
# Option B: torch-spatiotemporal (pip install torch-spatiotemporal) downloads it for you.
METR_H5 = "/kaggle/input/metr-la/metr-la.h5"
METR_ADJ = "/kaggle/input/metr-la/adj_mx.pkl"
DCRNN_ADJ_URL = "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/adj_mx.pkl"
# Public GitHub (LFS) mirror of the original DCRNN metr-la.h5; checksum = the original file's
METR_MIRROR = "https://media.githubusercontent.com/media/kevinkbc/DCRNN_PyTorch/master/data/metr-la.h5"
METR_SHA256 = "64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05"

def _read_metr_h5(path):
    try:
        return pd.read_hdf(path)
    except Exception:                                   # old PyTables "fixed" format -> read arrays directly
        import h5py
        with h5py.File(path, "r") as f:
            g = f["df"]
            cols = [c.decode() if isinstance(c, bytes) else str(c) for c in g["axis0"][:]]
            return pd.DataFrame(g["block0_values"][:], index=pd.to_datetime(g["axis1"][:]), columns=cols)

def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def load_metrla():
    if not os.path.exists(METR_H5):
        try:
            path = _download(METR_MIRROR, f"{ROOT}/metr-la.h5")
            assert _sha256(path) == METR_SHA256, "METR-LA mirror checksum mismatch"
            globals()["METR_H5"] = path
        except Exception as e:
            print("mirror download failed:", e)
    if os.path.exists(METR_H5):
        df = _read_metr_h5(METR_H5)
    else:
        try:
            from tsl.datasets import MetrLA
            ds = MetrLA(root=f"{ROOT}/metrla_tsl")
            df = ds.dataframe()
            df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        except Exception as e:
            raise RuntimeError("Attach a METR-LA Kaggle dataset (set METR_H5) or pip install "
                               "torch-spatiotemporal. Error: %r" % e)
    adj_path = METR_ADJ if os.path.exists(METR_ADJ) else _download(DCRNN_ADJ_URL, f"{ROOT}/adj_mx.pkl")
    with open(adj_path, "rb") as f:
        sensor_ids, id2ind, A = pickle.load(f, encoding="latin1")
    X = df.values.astype(np.float32)
    X[X == 0] = np.nan                       # METR-LA encodes missing speed as 0
    A = np.asarray(A, dtype=np.float32)
    assert A.shape[0] == X.shape[1], "adjacency / data node count mismatch"
    return dict(X=X, times=pd.DatetimeIndex(df.index), A_dist=A, name="metrla")

# ---------- Beijing Multi-Site Air Quality (UCI #501) ----------
BEIJING_URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
# Station coordinates are NOT in the dataset. Approximate values; double-check against a map
# (search each station name) before the final report.
BEIJING_COORDS = {
    "Aotizhongxin": (39.982, 116.397), "Changping": (40.217, 116.230), "Dingling": (40.292, 116.220),
    "Dongsi": (39.929, 116.417), "Guanyuan": (39.929, 116.339), "Gucheng": (39.914, 116.184),
    "Huairou": (40.328, 116.628), "Nongzhanguan": (39.937, 116.461), "Shunyi": (40.127, 116.655),
    "Tiantan": (39.886, 116.407), "Wanliu": (39.987, 116.287), "Wanshouxigong": (39.878, 116.352),
}
WD_DEG = {d: i * 22.5 for i, d in enumerate(
    ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])}

def haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))

def gaussian_kernel_graph(D, thresh=0.1):
    sigma = D[D > 0].std()
    A = np.exp(-(D / sigma) ** 2)
    A[A < thresh] = 0
    return A.astype(np.float32)

def wind_graph(wd_deg, wspm, lat, lon, tau_h=3.0, cone_k=4):
    """Directed, time-varying graph. Edge j->i (row i receives from column j) is strong when air
    leaving station j could reach station i within ~tau_h hours at the current wind:
        w_ij(t) = max(0, cos(angle between wind at j and the direction j->i))**cone_k * exp(-d_ij / reach_j(t)),
        cone_k=4 keeps roughly a +/-35 degree cone around the wind direction
        reach_j(t) = wind speed at j (m/s) * 3.6 * tau_h   [km]
    wd is the direction wind comes FROM, so air moves towards wd + 180. Calm hours -> almost no edges."""
    N = len(lat)
    D = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])     # D[i, j]
    dx = (lon[:, None] - lon[None, :]) * np.cos(np.deg2rad(lat.mean()))         # bearing from j to i
    dy = lat[:, None] - lat[None, :]
    bearing_ji = np.degrees(np.arctan2(dx, dy))                                     # [i, j]
    transport = (wd_deg + 180.0) % 360                                              # [T, N] per source j
    align = np.maximum(np.cos(np.deg2rad(bearing_ji[None] - transport[:, None, :])), 0) ** cone_k
    reach = np.maximum(wspm, 1e-3)[:, None, :] * 3.6 * tau_h                        # [T, 1, j] km
    W = align * np.exp(-D[None] / reach)
    W[W < 0.05] = 0                                                                 # drop negligible links
    W[:, np.arange(N), np.arange(N)] = 1.0                                          # self loop
    return W.astype(np.float32)

BEIJING_DIR = f"{ROOT}/beijing"          # any folder holding the 12 PRSA_Data_*.csv (auto-filled from GitHub)
BEIJING_MIRROR = ("https://raw.githubusercontent.com/Kjyesta30/Beijing-Multi-Site-Air-Quality/master/"
                  "Data%20Source/Original%20Data/PRSA_Data_{}_20130301-20170228.csv")

def load_beijing():
    frames = {}
    if not os.path.isdir(BEIJING_DIR) or len(os.listdir(BEIJING_DIR)) < 12:
        try:
            os.makedirs(BEIJING_DIR, exist_ok=True)
            for st in BEIJING_COORDS:
                _download(BEIJING_MIRROR.format(st), f"{BEIJING_DIR}/PRSA_Data_{st}_20130301-20170228.csv")
        except Exception as e:
            print("GitHub mirror failed, trying UCI:", e)
    csvs = [os.path.join(dp, f) for dp, _, fs in os.walk(BEIJING_DIR) for f in fs
            if f.startswith("PRSA_Data_") and f.endswith(".csv")] if os.path.isdir(BEIJING_DIR) else []
    if len(csvs) >= 12:
        for c in csvs:
            df = pd.read_csv(c); frames[df["station"].iloc[0]] = df
        return _beijing_from_frames(frames)
    zpath = _download(BEIJING_URL, f"{ROOT}/beijing.zip")
    def walk(zf):
        for n in zf.namelist():
            if n.endswith(".zip"):
                walk(zipfile.ZipFile(io.BytesIO(zf.read(n))))
            elif n.endswith(".csv") and "PRSA_Data_" in n:
                df = pd.read_csv(io.BytesIO(zf.read(n)))
                frames[df["station"].iloc[0]] = df
    walk(zipfile.ZipFile(zpath))
    return _beijing_from_frames(frames)

def _beijing_from_frames(frames):
    stations = sorted(frames)
    assert len(stations) == 12, stations
    def col(c):
        return np.stack([frames[s][c].values for s in stations], 1)
    t = pd.to_datetime(frames[stations[0]][["year", "month", "day", "hour"]])
    X = col("PM2.5").astype(np.float32)
    wd = pd.DataFrame(np.vectorize(lambda v: WD_DEG.get(v, np.nan))(col("wd").astype(object)))
    wd = wd.ffill().bfill().values.astype(np.float32)
    ws = pd.DataFrame(col("WSPM").astype(np.float32)).ffill().bfill().values
    lat = np.array([BEIJING_COORDS[s][0] for s in stations]); lon = np.array([BEIJING_COORDS[s][1] for s in stations])
    D = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    return dict(X=X, times=pd.DatetimeIndex(t), A_dist=gaussian_kernel_graph(D),
                A_wind=wind_graph(wd, ws, lat, lon), stations=stations, name="beijing",
                wd=wd, ws=ws, lat=lat, lon=lon, D_km=D)

# ---------- Synthetic (local smoke test: signal travels along a ring with a lag) ----------
def load_synthetic(T=3000, N=16, lag=3, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((T, N), np.float32)
    X[:, 0] = np.cumsum(rng.normal(0, 1, T)) * 0.3 + 5 * np.sin(np.arange(T) * 2 * np.pi / 48)
    for i in range(1, N):
        X[lag:, i] = 0.9 * X[:-lag, i - 1] + rng.normal(0, 0.3, T - lag)
    A = np.zeros((N, N), np.float32)
    for i in range(1, N):
        A[i, i - 1] = 1.0                      # i receives from upstream i-1
    times = pd.date_range("2020-01-01", periods=T, freq="h")
    X[rng.random(X.shape) < 0.02] = np.nan
    return dict(X=X, times=times, A_dist=A, name="synthetic")

LOADERS = {"metrla": load_metrla, "beijing": load_beijing, "synthetic": load_synthetic}

# %% [markdown]
# ## 3. Windows, splits, scaling
# An **anchor** `t` means: context is `X[t-C:t]`, target is `X[t:t+H]`. Splits are chronological 70/10/20.

# %%
def build_splits(data, cfg):
    X = data["X"]; T = len(X)
    tr_end, va_end = int(0.7 * T), int(0.8 * T)
    first = cfg.C
    train = np.arange(first, tr_end - cfg.H + 1, cfg.train_stride)
    val = np.arange(tr_end, va_end - cfg.H + 1, cfg.val_stride)
    test = np.arange(va_end, T - cfg.H + 1, cfg.test_stride)
    mu = np.nanmean(X[:tr_end], 0); sd = np.nanstd(X[:tr_end], 0) + 1e-6
    tod = data["times"].hour.values * 60 + data["times"].minute.values
    tod = np.stack([np.sin(2 * np.pi * tod / 1440), np.cos(2 * np.pi * tod / 1440)], 1).astype(np.float32)
    return dict(train=train, val=val, test=test, mu=mu.astype(np.float32), sd=sd.astype(np.float32),
                tod=tod, tr_end=tr_end)

# %% [markdown]
# ## 4. Cache frozen Chronos forecasts (run once, ~minutes on a T4)
# The foundation model never trains. We run it once per (anchor, node) and save quantile forecasts.
# Every later experiment only reads this file — this is what makes the project fit on Kaggle.

# %%
def load_chronos(cfg):
    from chronos import BaseChronosPipeline
    return BaseChronosPipeline.from_pretrained(cfg.chronos_model, device_map=DEVICE, torch_dtype=torch.float32)

class MockChronos:
    """Stand-in with the same call signature, for testing without GPU/internet:
    per-series damped persistence + seasonal blend (knows nothing about neighbours)."""
    def predict_quantiles(self, ctx, prediction_length, quantile_levels):
        x = ctx.numpy()
        last = np.array([r[~np.isnan(r)][-1] if (~np.isnan(r)).any() else 0.0 for r in x])
        mean = np.repeat(last[:, None], prediction_length, 1)
        sd = np.nanstd(x, 1)[:, None]
        z = {0.1: -1.28, 0.5: 0.0, 0.9: 1.28}
        q = np.stack([mean + z[l] * 0.3 * sd for l in quantile_levels], -1)
        return torch.tensor(q, dtype=torch.float32), torch.tensor(mean, dtype=torch.float32)

def cache_chronos(X, anchors, cfg, pipe, tag):
    path = f"{ROOT}/cache/{tag}.npy"
    if os.path.exists(path):
        print("cache hit:", path); return np.load(path)
    N, Q = X.shape[1], len(cfg.qlevels)
    out = np.empty((len(anchors), N, cfg.H, Q), np.float32)
    per = max(1, cfg.chronos_batch // N)                 # anchors per call
    t0 = time.time()
    for k in range(0, len(anchors), per):
        A = anchors[k:k + per]
        ctx = np.stack([X[t - cfg.C:t].T for t in A]).reshape(-1, cfg.C)   # [len(A)*N, C]
        with torch.no_grad():
            q, _ = pipe.predict_quantiles(torch.tensor(ctx), prediction_length=cfg.H,
                                          quantile_levels=list(cfg.qlevels))
        out[k:k + len(A)] = q.float().cpu().numpy().reshape(len(A), N, cfg.H, Q)
        if k == 0:
            eta = (time.time() - t0) * len(anchors) / len(A)
            print(f"[{tag}] first batch ok, ETA ≈ {eta/60:.1f} min for {len(anchors)} anchors")
    np.save(path, out)
    print(f"[{tag}] done in {(time.time()-t0)/60:.1f} min -> {path}")
    return out

# %% [markdown]
# ## 5. Graphs
# All graph variants enter the model the same way: as a **log-prior added to attention scores**.
# `identity` = no neighbours (ablation), `distance` = road/geo graph, `full` = attend to everyone,
# `learned` = trainable adjacency (Graph WaveNet style), `wind` = time-varying directed (Beijing).

# %%
def log_prior(A, self_loop=True):
    A = A.copy() if isinstance(A, np.ndarray) else A.clone()
    N = A.shape[-1]
    if self_loop:
        idx = np.arange(N)
        A[..., idx, idx] = np.maximum(A[..., idx, idx], 1.0) if isinstance(A, np.ndarray) else 1.0
    if isinstance(A, np.ndarray):
        with np.errstate(divide="ignore"):
            return np.where(A > 0, np.log(A), -np.inf).astype(np.float32)
    return torch.where(A > 0, A.log(), torch.full_like(A, float("-inf")))

def static_prior(mode, data):
    N = data["X"].shape[1]
    if mode == "identity": return log_prior(np.eye(N, dtype=np.float32))
    if mode == "distance": return log_prior(data["A_dist"])
    if mode in ("full", "learned"): return np.zeros((N, N), np.float32)
    if mode == "wind": return None                         # dynamic, handled per batch
    raise ValueError(mode)

# %% [markdown]
# ## 6. Models

# %%
def interp_fill(med, av, A):
    """Offline station -> distance-weighted mean of AVAILABLE neighbours' forecasts (else 0 = train mean).
    med [B,N,H], av [B,N], A [N,N] symmetric weights without self loops."""
    num = torch.einsum("nm,bmh->bnh", A, med * av[..., None])
    den = torch.einsum("nm,bm->bn", A, av)[..., None]
    fill = torch.where(den > 0, num / den.clamp_min(1e-8), torch.zeros_like(num))
    return torch.where(av[..., None] > 0, med, fill)

class GraphAttnLayer(nn.Module):
    """Multi-head attention across nodes, biased by a graph log-prior.
    prior = -inf blocks an edge; 0 = neutral; log(w) = soft preference."""
    def __init__(self, d, heads, drop=0.1):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d); self.drop = nn.Dropout(drop)
        self.last_attn = None
    def forward(self, h, prior):                           # h [B,N,d], prior [B|1,N,N]
        B, N, d = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh) + prior.unsqueeze(1)
        a = torch.softmax(s, -1); self.last_attn = a.detach()
        z = (self.drop(a) @ v).transpose(1, 2).reshape(B, N, d)
        h = self.n1(h + self.drop(self.o(z)))
        return self.n2(h + self.drop(self.ff(h)))

class FMGraphAdapter(nn.Module):
    """Output = Chronos median + graph-learned correction.
    Head is zero-initialised, so at step 0 the model IS Chronos; training only adds what
    neighbours can explain."""
    def __init__(self, N, cfg, mode, A_interp):
        super().__init__()
        Q = len(cfg.qlevels); self.mode, self.Q = mode, Q
        self.register_buffer("A_interp", A_interp)
        self.emb = nn.Embedding(N, 16)
        in_dim = cfg.L + cfg.H * Q + 2 + 1 + 16
        self.inp = nn.Sequential(nn.Linear(in_dim, cfg.d), nn.GELU(), nn.Linear(cfg.d, cfg.d))
        self.layers = nn.ModuleList([GraphAttnLayer(cfg.d, cfg.heads) for _ in range(cfg.layers)])
        self.head = nn.Linear(cfg.d, cfg.H)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        if mode == "learned":
            self.E1 = nn.Parameter(torch.randn(N, 10) * 0.1); self.E2 = nn.Parameter(torch.randn(N, 10) * 0.1)
    def forward(self, hist, fmq, tod, avail, prior):
        B, N = hist.shape[:2]
        med = fmq[..., self.Q // 2]
        if self.mode == "learned":
            prior = prior + torch.log_softmax(F.relu(self.E1 @ self.E2.T), -1)
        # an offline station can still RECEIVE messages but cannot SEND them
        eye = torch.eye(N, device=hist.device, dtype=torch.bool)
        blocked = (avail[:, None, :] == 0) & ~eye
        prior = prior.masked_fill(blocked, float("-inf")) if blocked.any() else prior
        av = avail.unsqueeze(-1)
        # centre each window on its own level (Chronos' first-step median) so the adapter learns
        # SHAPES of disagreement between neighbours, not absolute levels -> robust to drift
        ref = med[..., :1]
        hist_c, fmq_c = hist - ref, (fmq - ref[..., None]).flatten(2)
        x = torch.cat([hist_c * av, fmq_c * av, tod[:, None].expand(B, N, 2), av,
                       self.emb.weight[None].expand(B, -1, -1)], -1)
        h = self.inp(x)
        for layer in self.layers:
            h = layer(h, prior)
        # base = own Chronos forecast, or neighbour interpolation if this station is offline
        return interp_fill(med, avail, self.A_interp) + self.head(h)

class DLinear(nn.Module):
    """No-graph trained baseline: trend/seasonal split + two linear maps, shared across nodes."""
    def __init__(self, cfg, k=25):
        super().__init__(); self.k = k
        self.ls, self.lt = nn.Linear(cfg.C, cfg.H), nn.Linear(cfg.C, cfg.H)
    def forward(self, ctx):                                # ctx [B,N,C]
        B, N, C = ctx.shape
        x = ctx.reshape(B * N, 1, C)
        trend = F.avg_pool1d(F.pad(x, ((self.k - 1) // 2, self.k // 2), mode="replicate"), self.k, 1)
        y = self.ls(x - trend) + self.lt(trend)
        return y.reshape(B, N, -1)

class GCGRU(nn.Module):
    """From-scratch STGNN baseline (DCRNN/T-GCN style, simplified): GRU whose gates mix
    neighbours through the graph (I, A, A^2), then a linear head to all H steps."""
    def __init__(self, A, cfg, d=64):
        super().__init__()
        A = torch.tensor(A); A = A / (A.sum(1, keepdim=True) + 1e-8)
        self.register_buffer("supports", torch.stack([torch.eye(len(A)), A, A @ A]))
        self.d = d; in_dim = 1 + 2
        self.gates = nn.Linear(3 * (in_dim + d), 2 * d); self.cand = nn.Linear(3 * (in_dim + d), d)
        self.head = nn.Linear(d, cfg.H)
    def gconv(self, x):                                    # x [B,N,F] -> [B,N,3F]
        return torch.cat([torch.einsum("nm,bmf->bnf", S, x) for S in self.supports], -1)
    def forward(self, hist_seq, tod_seq):                  # hist_seq [B,L,N], tod_seq [B,L,2]
        B, L, N = hist_seq.shape
        h = hist_seq.new_zeros(B, N, self.d)
        for t in range(L):
            x = torch.cat([hist_seq[:, t, :, None], tod_seq[:, t, None].expand(B, N, 2)], -1)
            zr = torch.sigmoid(self.gates(self.gconv(torch.cat([x, h], -1))))
            z, r = zr.chunk(2, -1)
            c = torch.tanh(self.cand(self.gconv(torch.cat([x, r * h], -1))))
            h = z * h + (1 - z) * c
        return self.head(h)

def n_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

# %% [markdown]
# ## 7. Batching (everything lives on the GPU; batches are pure index arithmetic)

# %%
class Batcher:
    def __init__(self, data, sp, cfg, caches):
        self.cfg = cfg
        X = (data["X"] - sp["mu"]) / sp["sd"]
        self.Xs = torch.tensor(X, device=DEVICE)                       # scaled, NaN = missing
        self.Xraw = torch.tensor(data["X"], device=DEVICE)
        self.mu = torch.tensor(sp["mu"], device=DEVICE); self.sd = torch.tensor(sp["sd"], device=DEVICE)
        self.tod = torch.tensor(sp["tod"], device=DEVICE)
        self.wind = torch.tensor(log_prior(data["A_wind"]), device=DEVICE) if "A_wind" in data else None
        # chronos caches, scaled into the same space as Xs
        self.fm = {k: ((torch.tensor(v, device=DEVICE) - self.mu[None, :, None, None])
                       / self.sd[None, :, None, None]) for k, v in caches.items()}
        self.anchors = {k: torch.tensor(sp[k], device=DEVICE) for k in ("train", "val", "test")}
        # historical average by time-of-week (train period only), in scaled units: [steps_per_week, N]
        T = len(data["X"]); spd = int(round(pd.Timedelta("1D") / (data["times"][1] - data["times"][0])))
        self.spw = 7 * spd
        tow = ((data["times"].dayofweek.values * spd) + (np.arange(T) % spd)).astype(np.int64)
        self.tow = torch.tensor(tow, device=DEVICE)
        ha = pd.DataFrame(X[:sp["tr_end"]]).groupby(tow[:sp["tr_end"]]).mean().reindex(range(self.spw))
        self.ha = torch.tensor(np.nan_to_num(ha.values), device=DEVICE, dtype=torch.float32)
        Ad = data["A_dist"]
        self.A_interp = torch.tensor(np.maximum(Ad, Ad.T) * (1 - np.eye(len(Ad))), device=DEVICE,
                                     dtype=torch.float32)

    def get(self, split, idx, drop_p=0.0, drop_k=0):
        cfg = self.cfg
        t = self.anchors[split][idx]                                      # [B]
        B, N = len(t), self.Xs.shape[1]
        r = lambda a, b: (t[:, None] + torch.arange(a, b, device=DEVICE))  # [B, len]
        hist = self.Xs[r(-cfg.L, 0)].transpose(1, 2)                      # [B,N,L]
        ctx = self.Xs[r(-cfg.C, 0)].transpose(1, 2)                       # [B,N,C]
        y = self.Xs[r(0, cfg.H)].transpose(1, 2)                          # [B,N,H]
        yraw = self.Xraw[r(0, cfg.H)].transpose(1, 2)
        avail = torch.ones(B, N, device=DEVICE)
        if drop_p > 0:
            avail = (torch.rand(B, N, device=DEVICE) > drop_p).float()
        if drop_k > 0:                                                    # test-time: drop exactly k
            perm = torch.rand(B, N, device=DEVICE).argsort(1)[:, :drop_k]
            avail.scatter_(1, perm, 0.0)
        tod_seq = self.tod[r(-cfg.L, 0)]
        return dict(hist=torch.nan_to_num(hist), hist_raw=hist, ctx=torch.nan_to_num(ctx), y=y, yraw=yraw,
                    fmq=self.fm[split][idx] if split in self.fm else None, tod=self.tod[t], tod_seq=tod_seq, avail=avail, t=t)

    def wind_prior(self, t):
        return self.wind[t - 1]                                           # last observed hour

# %% [markdown]
# ## 8. Train / evaluate

# %%
def masked_mae(pred, y):
    m = ~torch.isnan(y)
    return (pred[m] - y[m]).abs().mean()

def forward(model, kind, b, prior_static, batcher):
    av = b["avail"]
    if kind == "last":                                    # persistence: last observed value, held flat
        H = batcher.cfg.H
        L = batcher.cfg.L
        hs = b["hist_raw"]                                # [B,N,L] scaled with NaN
        last = torch.zeros_like(hs[..., 0])
        for k in range(L):                                # forward-fill to the most recent non-missing
            v = hs[..., k]; last = torch.where(torch.isnan(v), last, v)
        return (last * av)[..., None].expand(-1, -1, H)
    if kind == "ha":                                      # historical average for that time of week
        steps = batcher.tow[b["t"][:, None] + torch.arange(batcher.cfg.H, device=DEVICE)]  # [B,H]
        return batcher.ha[steps].transpose(1, 2)
    if kind == "chronos":
        med = b["fmq"][..., len(batcher.cfg.qlevels) // 2]
        # offline station: same neighbour-interpolation fallback the adapter starts from (fair)
        return interp_fill(med, av, batcher.A_interp) if (av == 0).any() else med
    if kind == "dlinear":
        return model(b["ctx"] * av[..., None])            # offline station: input = train mean
    if kind == "gcgru":
        return model((b["hist"] * av[..., None]).transpose(1, 2), b["tod_seq"])
    prior = batcher.wind_prior(b["t"]) if prior_static is None else prior_static
    return model(b["hist"], b["fmq"], b["tod"], b["avail"], prior)

@torch.no_grad()
def evaluate(model, kind, batcher, split, prior_static, drop_k=0, spike_thr=None, seed=123):
    if model is not None: model.eval()
    # Bug fix: re-seeding here used to reset the TRAINING random state after every validation pass,
    # so all seeds shuffled identically from epoch 1 on. Seed locally and restore the caller's state.
    caller_rng = _rng_state()
    try:
        return _evaluate(model, kind, batcher, split, prior_static, drop_k, spike_thr, seed)
    finally:
        _set_rng_state(caller_rng)

def _evaluate(model, kind, batcher, split, prior_static, drop_k, spike_thr, seed):
    torch.manual_seed(seed)                                   # same dropped stations for every model
    n = len(batcher.anchors[split]); H = batcher.cfg.H
    abs_err = torch.zeros(H, device=DEVICE); sq_err = torch.zeros(H, device=DEVICE)
    cnt = torch.zeros(H, device=DEVICE); drop_err = drop_cnt = spike_err = spike_cnt = 0.0
    for s in range(0, n, 256):
        idx = torch.arange(s, min(s + 256, n), device=DEVICE)
        b = batcher.get(split, idx, drop_k=drop_k)
        p = forward(model, kind, b, prior_static, batcher)
        p = p * batcher.sd[None, :, None] + batcher.mu[None, :, None]     # back to real units
        y = b["yraw"]; m = ~torch.isnan(y)
        e = torch.where(m, (p - y).abs(), torch.zeros_like(p))
        abs_err += e.sum((0, 1)); sq_err += (e ** 2).sum((0, 1)); cnt += m.sum((0, 1))
        if drop_k > 0:
            dm = m & (b["avail"] == 0)[..., None]
            drop_err += e[dm].sum().item(); drop_cnt += dm.sum().item()
        if spike_thr is not None:
            sm = m & (torch.nan_to_num(y) > spike_thr)
            spike_err += e[sm].sum().item(); spike_cnt += sm.sum().item()
    mae_h = (abs_err / cnt).cpu().numpy(); rmse_h = torch.sqrt(sq_err / cnt).cpu().numpy()
    out = dict(MAE=float(abs_err.sum() / cnt.sum()), RMSE=float(torch.sqrt(sq_err.sum() / cnt.sum())))
    for h in sorted({max(1, H // 4), H // 2, H}):
        out[f"MAE@{h}"] = float(mae_h[h - 1]); out[f"RMSE@{h}"] = float(rmse_h[h - 1])
    if drop_k > 0: out["MAE_dropped"] = drop_err / drop_cnt if drop_cnt else float("nan")
    if spike_thr is not None: out["MAE_spike"] = spike_err / spike_cnt if spike_cnt else float("nan")
    return out

def _rng_state():
    return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

def _set_rng_state(s):
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(s["cuda"])

def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp); os.replace(tmp, path)          # never leaves a half-written file behind

def train(kind, mode, data, batcher, cfg, frac=1.0, seed=0, verbose=True, ckpt_path=None):
    """kind in {chronos, adapter, dlinear, gcgru}; mode = graph for adapter.
    ckpt_path: if set, the full training state is saved there after every epoch and training
    resumes from it (same model, optimiser, early-stopping counters and RNG state)."""
    set_seed(seed)
    N = data["X"].shape[1]
    prior = static_prior(mode, data) if kind == "adapter" else None
    prior_t = torch.tensor(prior, device=DEVICE)[None] if prior is not None else None
    if kind in ("chronos", "last", "ha"):
        return None, prior_t, dict(params=0, train_min=0.0, epochs=0)
    model = {"adapter": lambda: FMGraphAdapter(N, cfg, mode, batcher.A_interp),
             "dlinear": lambda: DLinear(cfg),
             "gcgru": lambda: GCGRU(data["A_dist"], cfg)}[kind]().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    n_tr = len(batcher.anchors["train"])
    k = max(cfg.batch, int(round(frac * n_tr)))
    pool = torch.arange(n_tr - k, n_tr, device=DEVICE)                   # most recent block of train
    best, best_state, bad, t0 = float("inf"), None, 0, time.time()
    start_ep, done_flag, prev_min = 0, False, 0.0
    fp = dict(kind=kind, mode=mode, frac=float(frac), seed=int(seed), dataset=cfg.dataset, C=cfg.C, H=cfg.H,
              L=cfg.L, train_stride=cfg.train_stride, epochs=cfg.epochs, patience=cfg.patience,
              batch=cfg.batch, lr=cfg.lr, n_train=int(n_tr), code="rng-fix-v2")
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False) if ckpt_path and os.path.exists(ckpt_path) else None
    if ck is not None and ck["fingerprint"] != fp:
        print(f"  checkpoint {ckpt_path} was made with different settings, starting fresh\n"
              f"    saved: {ck['fingerprint']}\n    now:   {fp}")
        ck = None
    if ck is not None:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        best, best_state, bad = ck["best"], ck["best_state"], ck["bad"]
        start_ep, done_flag, prev_min = ck["next_ep"], ck["finished"], ck["train_min"]
        _set_rng_state(ck["rng"])
        print(f"  resumed from {ckpt_path}: epoch {start_ep}, best val MAE {best:.4f}"
              + (" (already finished)" if done_flag else ""))
    elif kind == "adapter":
        # zero-init head => untrained adapter == Chronos. Start from that checkpoint so training
        # can only be kept if it beats Chronos on validation.
        best = evaluate(model, kind, batcher, "val", prior_t)["MAE"]
        best_state = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()}
    drop_p = cfg.node_dropout if kind == "adapter" else 0.0
    ep = start_ep - 1
    for ep in range(start_ep, cfg.epochs):
        if done_flag: break
        model.train()
        perm = pool[torch.randperm(len(pool), device=DEVICE)]
        for s in range(0, len(perm), cfg.batch):
            b = batcher.get("train", perm[s:s + cfg.batch], drop_p=drop_p)
            loss = masked_mae(forward(model, kind, b, prior_t, batcher), b["y"])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        v = evaluate(model, kind, batcher, "val", prior_t)["MAE"]
        if verbose: print(f"  ep{ep:02d} val MAE {v:.4f}")
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()}
        else:
            bad += 1
        done_flag = bad >= cfg.patience or ep + 1 == cfg.epochs
        if ckpt_path:
            _atomic_save(dict(fingerprint=fp, model=model.state_dict(), opt=opt.state_dict(), best=best,
                              best_state=best_state, bad=bad, next_ep=ep + 1, finished=done_flag,
                              train_min=prev_min + (time.time() - t0) / 60, rng=_rng_state()), ckpt_path)
        if done_flag: break
    model.load_state_dict(best_state)
    return model, prior_t, dict(params=n_params(model), train_min=prev_min + (time.time() - t0) / 60, epochs=ep + 1)

# %% [markdown]
# ## 9. Run everything
# Results append to `results/<dataset>.csv`, so you can stop and resume across Kaggle sessions.

# %%
def run(cfg, data, pipe, configs, fracs=(0.01, 0.05, 0.2, 1.0), seeds=(0, 1, 2), drop_ks=(0,), ckpt_dir=None):
    """ckpt_dir: if set, every trained model checkpoints there each epoch, so an interrupted run
    continues mid-training (finished rows are skipped via the results CSV as before)."""
    sp = build_splits(data, cfg)
    if ckpt_dir: os.makedirs(ckpt_dir, exist_ok=True)
    print({k: len(sp[k]) for k in ("train", "val", "test")}, "anchors | N =", data["X"].shape[1])
    tag = f"{data['name']}_C{cfg.C}_H{cfg.H}_{cfg.chronos_model.split('/')[-1]}"
    caches = ({s: cache_chronos(data["X"], sp[s], cfg, pipe, f"{tag}_{s}_st{getattr(cfg, s + '_stride')}")
               for s in ("train", "val", "test")} if pipe is not None else {})
    batcher = Batcher(data, sp, cfg, caches)
    spike_thr = float(np.nanpercentile(data["X"][:sp["tr_end"]], 90))
    out_csv = f"{ROOT}/results/{data['name']}.csv"
    done = pd.read_csv(out_csv) if os.path.exists(out_csv) else pd.DataFrame()
    rows = []
    for kind, mode in configs:
        untrained = kind in ("chronos", "last", "ha")
        for frac in (fracs if not untrained else (1.0,)):
            for seed in (seeds if not untrained else (0,)):
                key = dict(model=kind, graph=mode, frac=frac, seed=seed)
                if len(done) and ((done[list(key)] == pd.Series(key)).all(1)).any():
                    continue
                print(f"\n== {kind} | graph={mode} | frac={frac} | seed={seed}")
                ckpt = (f"{ckpt_dir}/{data['name']}_{kind}_{mode}_f{frac}_s{seed}.pt"
                        if ckpt_dir and not untrained else None)
                model, prior_t, info = train(kind, mode, data, batcher, cfg, frac, seed,
                                             verbose=os.environ.get("VERBOSE") == "1", ckpt_path=ckpt)
                for dk in drop_ks:
                    res = evaluate(model, kind, batcher, "test", prior_t, drop_k=dk, spike_thr=spike_thr)
                    row = {**key, "drop_k": dk, **info, **res}
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
                    rows.append(row)
                pd.concat([done, pd.DataFrame(rows)]).to_csv(out_csv + ".tmp", index=False)
                os.replace(out_csv + ".tmp", out_csv)
                print(f"  saved -> {out_csv}")
    return pd.concat([done, pd.DataFrame(rows)]), batcher

# %%
# Experiment grid. Start small (one seed, frac=1.0) to make sure everything runs, then widen.
EXPERIMENTS = {
    "metrla": [("last", "-"), ("ha", "-"), ("chronos", "-"), ("dlinear", "-"), ("gcgru", "distance"),
               ("adapter", "identity"), ("adapter", "distance"), ("adapter", "learned"), ("adapter", "full")],
    "beijing": [("last", "-"), ("ha", "-"), ("chronos", "-"), ("dlinear", "-"), ("gcgru", "distance"),
                ("adapter", "identity"), ("adapter", "distance"), ("adapter", "learned"),
                ("adapter", "full"), ("adapter", "wind")],
}

if __name__ == "__main__" and os.environ.get("SMOKE") != "1":
    data = LOADERS[cfg.dataset]()
    pipe = load_chronos(cfg)
    results, batcher = run(cfg, data, pipe, EXPERIMENTS[cfg.dataset],
                           fracs=(1.0,), seeds=(0,),                       # <- widen after first pass
                           drop_ks=(0, 2, 4) if cfg.dataset == "beijing" else (0,))
    display(results)

# %% [markdown]
# ## 10. Plots for the paper

# %%
def plot_fewshot(df, metric="MAE", title=""):
    import matplotlib.pyplot as plt
    d = df[df.drop_k == 0]
    g = d.groupby(["model", "graph", "frac"])[metric].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    for (m, gr), s in g.groupby(["model", "graph"]):
        if m == "chronos":
            ax.axhline(s["mean"].iloc[0], ls="--", c="gray", label="Chronos zero-shot"); continue
        s = s.sort_values("frac")
        ax.errorbar(s["frac"], s["mean"], yerr=s["std"].fillna(0), marker="o", capsize=3,
                    label=f"{m} ({gr})" if gr != "-" else m)
    ax.set_xscale("log"); ax.set_xlabel("fraction of training data"); ax.set_ylabel(f"test {metric}")
    ax.set_title(title); ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout()
    return fig

def plot_attention(model, batcher, prior_t, split="test", i=0, layer=-1):
    """Which neighbours did the adapter listen to? Mean over heads for one test sample."""
    import matplotlib.pyplot as plt
    b = batcher.get(split, torch.tensor([i], device=DEVICE))
    model.eval(); forward(model, "adapter", b, prior_t, batcher)
    a = model.layers[layer].last_attn[0].mean(0).cpu().numpy()
    plt.figure(figsize=(5, 4)); plt.imshow(a, cmap="viridis"); plt.colorbar()
    plt.xlabel("source node (attended to)"); plt.ylabel("target node"); plt.title("adapter attention")
