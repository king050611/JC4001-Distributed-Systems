"""Shared classification loops. The criterion must return a batch mean."""

import math

import torch


def _run_epoch(model, dataloader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    samples = 0

    with torch.set_grad_enabled(training):
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise ValueError("Expected a finite scalar batch loss")
            if training:
                loss.backward()
                optimizer.step()

            # 用实际批次大小加权，最后一个批次也按样本计入。
            size = labels.size(0)
            total_loss += loss.item() * size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            samples += size

    if samples == 0:
        raise ValueError("DataLoader yielded no samples")
    if not math.isfinite(total_loss) or not 0 <= correct <= samples:
        raise ValueError("Invalid epoch metrics")
    if training and any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite parameters after training")
    return {"loss": total_loss / samples, "accuracy": correct / samples, "num_samples": samples}


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    if optimizer is None:
        raise ValueError("Training requires an optimizer")
    return _run_epoch(model, dataloader, criterion, device, optimizer)


def evaluate(model, dataloader, criterion, device):
    return _run_epoch(model, dataloader, criterion, device)
