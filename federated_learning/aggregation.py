"""FedAvg 参数聚合：只做模型参数的样本加权求和。

输入为通过服务端校验的 ClientResult 集合，权重固定使用 num_samples，
不使用 processed_samples。模块不依赖数据集、训练流程、输出路径或轮次控制。
"""

import math

import torch

from .client import ClientResult


def _validate_result(result):
    if not isinstance(result, ClientResult):
        raise ValueError("fedavg expects ClientResult objects")
    if type(result.client_id) is not int or result.client_id < 0:
        raise ValueError("client_id must be a non-negative integer")
    if type(result.num_samples) is not int or result.num_samples <= 0:
        raise ValueError(f"client {result.client_id} num_samples must be a positive integer")


def fedavg(client_results):
    """按 num_samples 加权聚合客户端参数，返回独立的 CPU state_dict。

    客户端按 client_id 排序后依次累加，保证同环境下的结果可复现；
    输入张量不会被修改，输出张量与输入不共享存储。
    """
    results = list(client_results) if client_results is not None else []
    if not results:
        raise ValueError("fedavg requires at least one client result")

    seen = set()
    total_samples = 0
    for result in results:
        _validate_result(result)
        if result.client_id in seen:
            raise ValueError(f"duplicate client result: {result.client_id}")
        seen.add(result.client_id)
        total_samples += result.num_samples

    ordered = sorted(results, key=lambda item: item.client_id)
    reference = ordered[0].model_state
    if not isinstance(reference, dict) or not reference:
        raise ValueError("client model_state must be a non-empty mapping")
    names = sorted(reference)

    for result in ordered:
        state = result.model_state
        if not isinstance(state, dict):
            raise ValueError(f"client {result.client_id} model_state must be a mapping")
        if set(state) != set(names):
            missing = sorted(set(names) - set(state))
            unexpected = sorted(set(state) - set(names))
            raise ValueError(f"client {result.client_id} keys mismatch: missing {missing}, unexpected {unexpected}")
        for name in names:
            value = state[name]
            reference_value = reference[name]
            if not torch.is_tensor(value):
                raise ValueError(f"client {result.client_id} parameter {name} must be a tensor")
            if tuple(value.shape) != tuple(reference_value.shape):
                raise ValueError(f"client {result.client_id} parameter {name} shape {tuple(value.shape)} "
                                 f"does not match {tuple(reference_value.shape)}")
            if value.dtype != reference_value.dtype:
                raise ValueError(f"client {result.client_id} parameter {name} dtype {value.dtype} "
                                 f"does not match {reference_value.dtype}")
            if not value.dtype.is_floating_point:
                raise ValueError(f"parameter {name} must be a floating point tensor")
            if not torch.isfinite(value).all():
                raise ValueError(f"client {result.client_id} parameter {name} contains NaN or Inf")

    weights = {result.client_id: result.num_samples / total_samples for result in ordered}
    if not math.isclose(sum(weights.values()), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("aggregation weights must sum to 1")

    aggregated = {}
    for name in names:
        reference_value = ordered[0].model_state[name]
        total = torch.zeros_like(reference_value, device="cpu", dtype=reference_value.dtype)
        for result in ordered:
            value = result.model_state[name].detach().to("cpu")
            total = total + value * weights[result.client_id]
        if not torch.isfinite(total).all():
            raise ValueError(f"aggregated parameter {name} contains NaN or Inf")
        aggregated[name] = total.clone()
    return aggregated
