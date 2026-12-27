"""Training loop shared by pretraining and few-shot fine-tuning."""
import random
import time

import numpy as np
import torch

from .data import MouseDataset, batches


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(model, records, device, iterations, batch_size=4, lr=0.005, weight_decay=1e-3,
          warmup=100, decay_at=(), workers=4, log_every=100, history=None):
    """SGD with momentum, linear warm-up and optional step decay (as in the paper)."""
    data = MouseDataset(records, train=True, cache=len(records) <= 64)
    order = random.Random(random.random())
    picks = ([order.randrange(len(data)) for _ in range(batch_size)] for _ in range(iterations))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)

    def factor(step):
        warm = min(1.0, (step + 1) / max(1, warmup))
        return warm * 0.1 ** sum(step >= s for s in decay_at)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    model.train().to(device)
    running, start = {}, time.time()
    for step, (images, targets) in enumerate(batches(data, picks, workers), 1):
        images = [x.to(device, non_blocking=True) for x in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        with torch.autocast(device.type, enabled=amp):
            losses = model(images, targets)
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss became {loss.item()} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:  # the step is skipped when gradients overflow
            scheduler.step()
        for name, value in {**losses, "loss": loss}.items():
            running[name] = running.get(name, 0.0) + value.detach()
        if step % log_every == 0 or step == iterations:
            n = step % log_every or log_every
            row = {"step": step, "lr": scheduler.get_last_lr()[0],
                   **{k: round(float(v) / n, 4) for k, v in running.items()}}
            running = {}
            if history is not None:
                history.append(row)
                print(f"step {step}/{iterations}  loss {row['loss']:.4f}  "
                      f"{(time.time() - start) / step:.2f} s/it", flush=True)
    return model
