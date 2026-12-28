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


def epochs(size, rng):
    """Endless sequence of indices, reshuffled after every pass."""
    while True:
        order = list(range(size))
        rng.shuffle(order)
        yield from order


def train(model, records, device, iterations, batch_size=4, lr=0.005, weight_decay=1e-3,
          warmup=100, decay_at=(), workers=4, log_every=100, history=None,
          micro_batch=None, paper=False, checkpoint=None):
    """SGD with momentum, linear warm-up and optional step decay.

    `micro_batch` splits every batch into smaller parts whose gradients are summed,
    which saves GPU memory. `paper` follows Detectron2's defaults: images are visited
    in shuffled epochs, images without animals are skipped, and there is no colour
    jitter or gradient clipping. `checkpoint` is a file that is updated every 500
    steps, so that an interrupted run continues where it stopped.
    """
    if paper:
        records = [r for r in records if r["boxes"]]
    data = MouseDataset(records, train=True, cache=len(records) <= 64, jitter=not paper)
    order = random.Random(random.random())
    micro_batch = micro_batch or batch_size
    if batch_size % micro_batch:
        raise ValueError("batch_size must be a multiple of micro_batch")
    parts = batch_size // micro_batch
    source = epochs(len(data), order) if paper else iter(lambda: order.randrange(len(data)), None)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)

    def factor(step):
        warm = min(1.0, (step + 1) / max(1, warmup))
        return warm * 0.1 ** sum(step >= s for s in decay_at)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    model.train().to(device)
    done = 0
    if checkpoint and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        done = saved["step"]
        if history is not None:
            history.extend(saved["history"])
        print(f"continuing after step {done}", flush=True)
    picks = ([next(source) for _ in range(micro_batch)] for _ in range((iterations - done) * parts))
    running, start = {}, time.time()
    for part, (images, targets) in enumerate(batches(data, picks, workers), 1):
        step = done + (part + parts - 1) // parts
        images = [x.to(device, non_blocking=True) for x in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        with torch.autocast(device.type, enabled=amp):
            losses = model(images, targets)
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss became {loss.item()} at step {step}")
        scaler.scale(loss / parts).backward()
        for name, value in {**losses, "loss": loss}.items():
            running[name] = running.get(name, 0.0) + value.detach() / parts
        if part % parts:
            continue
        if not paper:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if scaler.get_scale() >= scale:  # the step is skipped when gradients overflow
            scheduler.step()
        if step % log_every == 0 or step == iterations:
            n = step % log_every or log_every
            row = {"step": step, "lr": scheduler.get_last_lr()[0],
                   **{k: round(float(v) / n, 4) for k, v in running.items()}}
            running = {}
            if history is not None:
                history.append(row)
                print(f"step {step}/{iterations}  loss {row['loss']:.4f}  "
                      f"{(time.time() - start) / (step - done):.2f} s/it", flush=True)
        if checkpoint and step % 500 == 0:
            partial = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(), "step": step,
                        "history": history or []}, partial)
            partial.replace(checkpoint)
    return model
