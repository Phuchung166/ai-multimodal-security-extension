"""One model/seed per run, with epoch-boundary resume and best-AP selection."""

from pathlib import Path
import gc
import json
import math
import random
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from common import atomic_json, seed_everything, metrics, sigmoid, fpr_threshold, sha
from models import Detector, ArrayDataset, forward_batch, load_detector


def checkpoint_save(path, value):
    path = Path(path)
    temp = path.with_suffix(".partial")
    torch.save(value, temp)
    temp.replace(path)


def collect(model, arrays, device, batch_size):
    result = []
    loader = DataLoader(
        ArrayDataset(arrays), batch_size=batch_size, shuffle=False, num_workers=0
    )
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            result.append(forward_batch(model, batch)["logits"].float().cpu().numpy())
    return np.concatenate(result).astype("float64")



def fit_one(
    settings, variant, seed, training, validation, snapshot, directory, contract
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    best, last = directory / "best.pt", directory / "last.pt"
    done = directory / "complete.json"
    if done.exists():
        saved = json.loads(done.read_text())
        if (
            saved["contract"] != contract
            or sha(best) != saved["best_sha256"]
            or sha(directory / "validation_logits.npy") != saved["scores_sha256"]
        ):
            raise RuntimeError("Completed model artifact mismatch")
        print("Đã kiểm tra và dùng lại:", variant, seed, flush=True)
        return saved
    seed_everything(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Detector(settings, variant, training["dom"].shape[1], pretrained=snapshot)
    model.to(device)
    if model.text_encoder is not None and hasattr(
        model.text_encoder, "gradient_checkpointing_enable"
    ):
        model.text_encoder.gradient_checkpointing_enable()
    text_parameters, head_parameters = [], []
    for name, parameter in model.named_parameters():
        (
            text_parameters if name.startswith("text_encoder.") else head_parameters
        ).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            dict(params=head_parameters, lr=settings["head_learning_rate"]),
            dict(params=text_parameters, lr=settings["text_learning_rate"]),
        ],
        weight_decay=settings["weight_decay"],
    )
    loader_length = math.ceil(len(training["labels"]) / settings["batch_size"])
    total_steps = (
        math.ceil(loader_length / settings["gradient_accumulation"])
        * settings["epochs"]
    )

    def schedule(step):
        warm = max(1, int(0.1 * total_steps))
        return min(
            (step + 1) / warm,
            max(0.0, (total_steps - step) / max(1, total_steps - warm)),
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best_ap, stale, history = 0, -1.0, 0, []
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["contract"] != contract:
            raise RuntimeError("Resume contract differs")
        model.load_state_dict(state["state"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, best_ap, stale, history = (
            state["epoch"] + 1,
            state["best_ap"],
            state["stale"],
            state["history"],
        )
        random.setstate(state["python_rng"])
        np.random.set_state(
            tuple(
                [
                    state["numpy_rng"][0],
                    np.asarray(state["numpy_rng"][1], dtype="uint32"),
                    *state["numpy_rng"][2:],
                ]
            )
        )
        torch.set_rng_state(state["torch_rng"])
        if amp and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    criterion = nn.BCEWithLogitsLoss()
    for epoch in (
        range(start, settings["epochs"]) if stale < settings["patience"] else []
    ):
        started = time.monotonic()
        frozen = epoch < settings["freeze_text_epochs"]
        if model.text_encoder is not None:
            for parameter in model.text_encoder.parameters():
                parameter.requires_grad_(not frozen)
        model.train()
        if frozen and model.text_encoder is not None:
            model.text_encoder.eval()
        generator = torch.Generator().manual_seed(seed * 100 + epoch)
        loader = DataLoader(
            ArrayDataset(training),
            batch_size=settings["batch_size"],
            shuffle=True,
            generator=generator,
            num_workers=0,
            pin_memory=amp,
        )
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for index, batch in enumerate(loader):
            batch = {k: v.to(device, non_blocking=amp) for k, v in batch.items()}
            window_start = (index // settings["gradient_accumulation"]) * settings[
                "gradient_accumulation"
            ]
            window = min(settings["gradient_accumulation"], len(loader) - window_start)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=amp
            ):
                loss = criterion(
                    forward_batch(model, batch)["logits"], batch["labels"].float()
                )
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            total_loss += float(loss.detach()) * len(batch["labels"])
            scaler.scale(loss / window).backward()
            if (index + 1) % settings["gradient_accumulation"] == 0 or index + 1 == len(
                loader
            ):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if not amp or scaler.get_scale() >= old_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (index + 1) % 250 == 0:
                print(
                    variant,
                    seed,
                    "epoch",
                    epoch + 1,
                    "| batch",
                    index + 1,
                    "/",
                    len(loader),
                    flush=True,
                )
        logits = collect(model, validation, device, settings["batch_size"] * 2)
        probabilities = sigmoid(logits)
        threshold = fpr_threshold(
            validation["labels"], probabilities, settings["target_fpr"]
        )
        score = metrics(validation["labels"], probabilities, threshold)
        row = dict(
            epoch=epoch + 1,
            loss=total_loss / len(training["labels"]),
            seconds=time.monotonic() - started,
            frozen_text=bool(frozen and model.text_encoder is not None),
            **score
        )
        history.append(row)
        print(variant, seed, json.dumps(row), flush=True)
        text_config = (
            model.text_encoder.config.to_dict()
            if model.text_encoder is not None
            else None
        )
        payload = dict(
            settings=settings,
            variant=variant,
            dom_dim=training["dom"].shape[1],
            text_config=text_config,
            state={k: v.detach().cpu() for k, v in model.state_dict().items()},
            contract=contract,
        )
        if score["ap"] > best_ap + 1e-8:
            best_ap, stale = score["ap"], 0
            checkpoint_save(best, payload)
            np.save(directory / "validation_logits.npy", logits)
        else:
            stale += 1
        rng = np.random.get_state()
        payload.update(
            epoch=epoch,
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            best_ap=best_ap,
            stale=stale,
            history=history,
            python_rng=random.getstate(),
            numpy_rng=[rng[0], rng[1].tolist(), *rng[2:]],
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if amp else [],
        )
        checkpoint_save(last, payload)
        atomic_json(directory / "history.json", history)
        del payload
        if stale >= settings["patience"]:
            break
    result = dict(
        contract=contract,
        variant=variant,
        seed=seed,
        best_ap=best_ap,
        best_sha256=sha(best),
        scores_sha256=sha(directory / "validation_logits.npy"),
    )
    atomic_json(done, result)
    last.unlink(missing_ok=True)
    del model, optimizer, scheduler, scaler
    gc.collect()
    if amp:
        torch.cuda.empty_cache()
    return result
