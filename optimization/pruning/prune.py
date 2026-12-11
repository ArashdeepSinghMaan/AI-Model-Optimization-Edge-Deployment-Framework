"""Weight pruning (spec section 8).

structured_prune: removes whole conv channels (L1-norm importance) with dependency
  tracking (skip connections / concats stay consistent) via torch-pruning's
  DependencyGraph. The result is a *smaller dense* network -> real speed-up on any backend.
unstructured_prune: zeroes individual weights (global magnitude). Tensor shapes are
  unchanged, so dense kernels run at the same speed unless the runtime exploits sparsity.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.utils.prune as tprune


def _final_layers(model):
    """Output layers must keep their channel count (class count / heatmap count)."""
    last = []
    for name, m in model.named_modules():
        if name in ("fc", "head") or name.endswith("head.1") or name == "head":
            last.append(m)
    if not last:
        convs = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        last = [convs[-1]]
    out = []
    for m in last:
        out += [m] if isinstance(m, (nn.Conv2d, nn.Linear)) else \
            [mm for mm in m.modules() if isinstance(mm, (nn.Conv2d, nn.Linear))][-1:]
    return out


def structured_prune(model, ratio, input_size=64, round_to=4):
    import torch_pruning as tp
    m = copy.deepcopy(model).eval()
    example = torch.randn(1, 3, input_size, input_size)
    pruner = tp.pruner.MagnitudePruner(
        m, example, importance=tp.importance.MagnitudeImportance(p=1),
        pruning_ratio=ratio, ignored_layers=_final_layers(m), round_to=round_to, global_pruning=False)
    pruner.step()
    return m


def unstructured_prune(model, amount):
    m = copy.deepcopy(model)
    params = [(mod, "weight") for mod in m.modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]
    tprune.global_unstructured(params, pruning_method=tprune.L1Unstructured, amount=amount)
    return m


def make_permanent(model):
    for mod in model.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)) and tprune.is_pruned(mod):
            tprune.remove(mod, "weight")
    return model


def sparsity(model):
    tot = nz = 0
    for mod in model.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            tot += mod.weight.numel(); nz += int((mod.weight != 0).sum())
    return 1 - nz / tot
