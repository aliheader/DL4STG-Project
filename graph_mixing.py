"""Graph-guided group attention for Chronos-2 (Part 2, Step B).

Chronos-2's GroupSelfAttention lets every series attend to every other series of the same task (group).
Its additive mask is built once per forward pass by
    Chronos2Encoder._construct_and_invert_group_time_mask(group_ids, attention_mask, floating_type)
(chronos/chronos2/model.py, a staticmethod called through `self`). The mask has shape [n_patches, 1, B, B]
(patch, broadcast head, query row, key column), 0 = allowed and dtype-min = blocked. layers.py adds it to
the UNSCALED scores q·k (no 1/sqrt(d)), and the same mask is used by every layer.

GraphBias wraps that function on one model instance and changes the allowed entries:
    soft: score(i, j) += lam * W[i, j]          (lam = 0 gives back the original Chronos-2)
    hard: only W[i, j] > 0 or i == j stay allowed; everything else gets the dtype's min
Row i = receiving sensor (query), column j = sending sensor (key). Rows of different groups stay blocked,
and padding / missing-patch masking is exactly the original's, because the original function builds the mask.
"""
import numpy as np
import torch


def _encoder(model):
    # accepts a Chronos2Pipeline, a Chronos2Model or the encoder itself
    for path in ("model.encoder", "encoder", ""):
        obj = model
        for a in filter(None, path.split(".")):
            obj = getattr(obj, a, None)
        if obj is not None and hasattr(type(obj), "_construct_and_invert_group_time_mask"):
            return obj
    raise TypeError(f"no Chronos-2 encoder with _construct_and_invert_group_time_mask found in {type(model).__name__}")


class GraphBias:
    """Context manager. While active, the Chronos-2 group-attention mask gets a graph bias.

    mode: "soft" | "hard"
    W: [N, N] static graph (row = receiver), the same graph for every task
    W_per_task: [n_tasks, N, N] time-varying graphs, one per task of the NEXT predict_quantiles call, in input
        order. Call set_tasks(...) before each call; the tasks are consumed in order across the pipeline's
        internal mini-batches (group ids restart at 0 in every mini-batch).
    """

    def __init__(self, model, mode, lam=1.0, W=None, W_per_task=None):
        assert mode in ("soft", "hard"), mode
        assert (W is None) != (W_per_task is None), "give exactly one of W, W_per_task"
        self.encoder = _encoder(model)
        self.mode, self.lam = mode, float(lam)
        self.W = None if W is None else torch.as_tensor(np.asarray(W, np.float32))
        self._W_dev = None
        self.W_tasks, self.offset, self.n_calls = None, 0, 0
        if W_per_task is not None:
            self.set_tasks(W_per_task)

    def set_tasks(self, W_per_task):
        assert self.W is None, "set_tasks is only for time-varying graphs (W_per_task)"
        self.W_tasks = torch.as_tensor(np.asarray(W_per_task, np.float32))
        assert self.W_tasks.ndim == 3 and self.W_tasks.shape[1] == self.W_tasks.shape[2], tuple(self.W_tasks.shape)
        self.offset = 0

    def assert_consumed(self):
        # after a predict_quantiles call: every task graph was used exactly once
        if self.W_tasks is not None:
            assert self.offset == len(self.W_tasks), f"used {self.offset} of {len(self.W_tasks)} task graphs"

    def __enter__(self):
        assert "_construct_and_invert_group_time_mask" not in vars(self.encoder), "another GraphBias is already active"
        self._original = type(self.encoder)._construct_and_invert_group_time_mask   # the library's own function
        self.encoder._construct_and_invert_group_time_mask = self._mask              # instance attribute shadows it
        return self

    def __exit__(self, *exc):
        del self.encoder._construct_and_invert_group_time_mask                       # back to the original
        return False

    def _mask(self, group_ids, attention_mask, floating_type):
        mask = self._original(group_ids, attention_mask, floating_type)              # [T, 1, B, B], fresh tensor
        self.n_calls += 1
        g = group_ids
        assert mask.ndim == 4 and mask.shape[1] == 1 and mask.shape[2] == mask.shape[3] == g.numel(), tuple(mask.shape)
        # rows of a task are consecutive and in sensor order (checked in Step A); long-horizon unrolling would
        # interleave them, so refuse instead of silently mis-assigning graph rows
        assert bool((g[1:] >= g[:-1]).all()), "group rows are not consecutive (long-horizon unrolling?)"
        sizes = torch.bincount(g)
        k = len(sizes)
        if self.W is not None:
            if self._W_dev is None or self._W_dev.device != mask.device:
                self._W_dev = self.W.to(mask.device)
            blocks = [self._W_dev] * k
        else:
            assert self.offset + k <= len(self.W_tasks), \
                f"mini-batch needs task graphs {self.offset}..{self.offset + k - 1}, only {len(self.W_tasks)} were set"
            blocks = list(self.W_tasks[self.offset:self.offset + k].to(mask.device))
            self.offset += k
        N = blocks[0].shape[0]
        assert bool((sizes == N).all()), f"every group must have N={N} series, got sizes {sizes.unique().tolist()}"
        Wb = torch.block_diag(*blocks)                                               # [B, B], 0 across groups
        if self.mode == "soft":
            if self.lam != 0:
                mask.add_((self.lam * Wb).to(mask.dtype))                            # broadcast over patches
                mask.clamp_(min=torch.finfo(mask.dtype).min)                         # never -inf (softmax NaN)
        else:
            keep = (Wb > 0) | torch.eye(len(Wb), dtype=torch.bool, device=mask.device)
            mask.masked_fill_(~keep, torch.finfo(mask.dtype).min)                    # cross-group stays blocked
        return mask
