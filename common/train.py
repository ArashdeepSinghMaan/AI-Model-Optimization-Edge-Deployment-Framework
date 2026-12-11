"""Generic training / fine-tuning loop used by baseline training, pruning
fine-tune, quantization-aware training and knowledge distillation."""
import time
import numpy as np
import torch


def to_numpy_predictor(model):
    model.eval()

    @torch.no_grad()
    def f(x):
        return model(torch.from_numpy(x)).numpy()
    return f


def train(model, task, epochs, lr, teacher=None, kd_alpha=0.5, seed=0, log=print, tag=""):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (task.n_train // task.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1), pct_start=0.15)
    if teacher is not None:
        teacher.eval()
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot, nb = 0.0, 0
        for x, y in task.train_batches(rng):
            out = model(x)
            loss = task.loss(out, y)
            if teacher is not None:
                with torch.no_grad():
                    t_out = teacher(x)
                loss = (1 - kd_alpha) * loss + kd_alpha * task.kd_loss(out, t_out)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item(); nb += 1
        log(f"  [{task.name}{tag}] epoch {ep + 1}/{epochs} loss {tot / max(nb, 1):.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    return {"train_time_s": time.time() - t0, "epochs": epochs}
