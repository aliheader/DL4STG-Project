import os, sys
os.environ["SMOKE"] = "1"
sys.path.insert(0, os.path.dirname(__file__))
import stfm_adapter as M
import numpy as np

cfg = M.make_cfg("synthetic")
data = M.load_synthetic()
# add a fake wind graph to exercise the dynamic path
T, N = data["X"].shape
data["A_wind"] = np.repeat(data["A_dist"][None] * 0.8, T, 0)
configs = [("chronos", "-"), ("dlinear", "-"), ("gcgru", "distance"),
           ("adapter", "identity"), ("adapter", "distance"), ("adapter", "learned"),
           ("adapter", "full"), ("adapter", "wind")]
res, batcher = M.run(cfg, data, M.MockChronos(), configs, fracs=(0.1, 1.0), seeds=(0,), drop_ks=(0, 4))
cols = ["model", "graph", "frac", "drop_k", "params", "MAE", "MAE@6", "MAE_dropped", "MAE_spike"]
print(res[cols].round(3).to_string())
