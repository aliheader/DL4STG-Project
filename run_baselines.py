"""Baselines for the final report (no Chronos needed).
Usage: python run_baselines.py metrla|beijing [fracs comma-separated] [epochs] [seeds comma-separated]
Results append to {ROOT}/results/<dataset>.csv; per-epoch checkpoints go to {ROOT}/checkpoints/,
so re-running the same command after an interruption continues where it stopped.
ROOT = $STFM_ROOT (default ./work). Data paths: $METR_H5, $METR_ADJ, $BEIJING_DIR."""
import os, sys, time
os.environ["SMOKE"] = "1"
import torch
import stfm_adapter as M

M.METR_H5 = os.environ.get("METR_H5", "./data/metrla/metr-la.h5")
M.METR_ADJ = os.environ.get("METR_ADJ", "./data/metrla/adj_mx.pkl")
M.BEIJING_DIR = os.environ.get("BEIJING_DIR", "./data/beijing")
torch.set_num_threads(os.cpu_count())

name = sys.argv[1]
fracs = tuple(float(f) for f in (sys.argv[2] if len(sys.argv) > 2 else "1.0").split(","))
cfg = M.make_cfg(name)
if len(sys.argv) > 3: cfg.epochs = int(sys.argv[3])
seeds = tuple(int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "0,1,2").split(","))
print("device:", M.DEVICE, "| root:", M.ROOT, "| epochs:", cfg.epochs, "| fracs:", fracs, "| seeds:", seeds)
data = M.LOADERS[name]()
configs = [("last", "-"), ("ha", "-"), ("dlinear", "-"), ("gcgru", "distance")]
t0 = time.time()
res, _ = M.run(cfg, data, None, configs, fracs=fracs, seeds=seeds, drop_ks=(0,),
               ckpt_dir=os.path.join(M.ROOT, "checkpoints"))
print(f"total {(time.time()-t0)/60:.1f} min")
