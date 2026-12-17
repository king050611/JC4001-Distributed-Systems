"""MNIST 2NN shared by centralized and federated learning."""

import hashlib

import torch
from torch import nn

PARAMETER_COUNT = 199_210


class MNISTMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 200),
            nn.ReLU(),
            nn.Linear(200, 200),
            nn.ReLU(),
            nn.Linear(200, 10),
        )

    def forward(self, images):
        return self.layers(images)


def state_dict_copy(model):
    """导出模型参数副本：脱离计算图、不含梯度、统一放在 CPU。"""
    return {name: value.detach().to("cpu").clone() for name, value in model.state_dict().items()}


def validate_state_dict(model, state_dict, name="state_dict"):
    """核对参数名称、形状、dtype 与数值，返回独立的 CPU 副本。"""
    if not isinstance(state_dict, dict):
        raise ValueError(f"{name} must be a mapping of parameter names to tensors")
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(expected))
    if missing or unexpected:
        raise ValueError(f"{name} keys mismatch: missing {missing}, unexpected {unexpected}")
    checked = {}
    for key, reference in expected.items():
        value = state_dict[key]
        if not torch.is_tensor(value):
            raise ValueError(f"{name}[{key}] must be a tensor")
        if tuple(value.shape) != tuple(reference.shape):
            raise ValueError(f"{name}[{key}] shape {tuple(value.shape)} does not match {tuple(reference.shape)}")
        if value.dtype != reference.dtype:
            raise ValueError(f"{name}[{key}] dtype {value.dtype} does not match {reference.dtype}")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name}[{key}] contains NaN or Inf")
        checked[key] = value.detach().to("cpu").clone()
    return checked


def state_dict_digest(state_dict):
    """按参数名称、形状、dtype 与字节内容计算 SHA-256，用于核对参数是否一致。"""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name].detach().to("cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def save_and_verify_model(model, path, device, inputs):
    """Save final weights and verify the round-trip on a fixed batch."""
    torch.save(model.state_dict(), path)
    restored = MNISTMLP().to(device).eval()
    restored.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    restored_state = restored.state_dict()
    if any(not torch.equal(value, restored_state[name]) for name, value in model.state_dict().items()):
        raise RuntimeError("Reloaded model parameters differ")
    with torch.inference_mode():
        inputs = inputs.to(device)
        if not torch.equal(model.eval()(inputs), restored(inputs)):
            raise RuntimeError("Reloaded model predictions differ")
