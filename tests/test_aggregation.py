import pytest
import torch

from federated_learning.aggregation import fedavg
from federated_learning.client import ClientResult
from src.model import MNISTMLP, state_dict_copy, validate_state_dict


def make_result(client_id, num_samples, state, *, processed_samples=None, accuracy=0.5, loss=1.0):
    return ClientResult(
        client_id=client_id, round_id=1, num_samples=num_samples,
        processed_samples=processed_samples if processed_samples is not None else num_samples,
        optimizer_steps=1, local_epochs=1, train_accuracy=accuracy, train_loss=loss,
        training_time_seconds=0.1, model_state=state, epoch_metrics=[],
        global_state_sha256="0" * 64,
    )


def test_single_client_result_is_returned():
    state = {"w": torch.tensor([0.2, -0.5])}
    aggregated = fedavg([make_result(0, 10, state)])
    assert set(aggregated) == {"w"}
    assert torch.equal(aggregated["w"], state["w"])


def test_equal_sample_counts_match_arithmetic_mean():
    aggregated = fedavg([
        make_result(1, 10, {"w": torch.tensor([0.2])}),
        make_result(0, 10, {"w": torch.tensor([0.5])}),
    ])
    assert aggregated["w"].item() == pytest.approx(0.35)


def test_sample_weighted_zero_point_two_zero_point_five_zero_point_eight():
    aggregated = fedavg([
        make_result(0, 1000, {"w": torch.tensor([0.2])}),
        make_result(1, 3000, {"w": torch.tensor([0.5])}),
        make_result(2, 6000, {"w": torch.tensor([0.8])}),
    ])
    assert aggregated["w"].item() == pytest.approx(0.65, rel=1e-6)


def test_multiple_tensors_and_client_order_independence():
    first = make_result(0, 1, {
        "w": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        "b": torch.tensor([0.1, 0.2]),
    })
    second = make_result(1, 3, {
        "w": torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        "b": torch.tensor([0.5, 0.6]),
    })
    forward = fedavg([first, second])
    backward = fedavg([second, first])
    assert torch.allclose(forward["w"], torch.tensor([[4.0, 5.0], [6.0, 7.0]]))
    assert torch.allclose(forward["b"], torch.tensor([0.4, 0.5]))
    for name in forward:
        assert torch.equal(forward[name], backward[name])


def test_full_mlp_parameters_are_aggregated():
    reference = MNISTMLP().state_dict()
    states = []
    for index, offset in enumerate((1.0, 2.0, 3.0)):
        states.append({name: value + offset for name, value in reference.items()})
    aggregated = fedavg([make_result(index, 100 * (index + 1), state)
                        for index, state in enumerate(states)])
    assert set(aggregated) == set(reference)
    total_parameters = sum(value.numel() for value in aggregated.values())
    assert total_parameters == 199_210
    total = 100 + 200 + 300
    for name, reference_value in reference.items():
        expected = sum(states[index][name] * (100 * (index + 1) / total) for index in range(3))
        assert torch.allclose(aggregated[name], expected)
        assert aggregated[name].shape == reference_value.shape
        assert aggregated[name].dtype == reference_value.dtype


def test_aggregation_does_not_modify_inputs_or_share_storage():
    first_state = {"w": torch.tensor([0.2, 0.4])}
    before = first_state["w"].clone()
    result = fedavg([
        make_result(0, 1, first_state),
        make_result(1, 3, {"w": torch.tensor([0.6, 0.8])}),
    ])
    assert torch.equal(first_state["w"], before)
    result["w"].add_(1.0)
    assert torch.equal(first_state["w"], before)
    assert result["w"].data_ptr() != first_state["w"].data_ptr()


def test_empty_or_missing_input_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        fedavg([])
    with pytest.raises(ValueError, match="at least one"):
        fedavg(None)


@pytest.mark.parametrize("samples", [0, -1, True, 1.5, "10"])
def test_invalid_sample_counts_are_rejected(samples):
    with pytest.raises(ValueError, match="num_samples must be a positive integer"):
        fedavg([make_result(0, samples, {"w": torch.tensor([0.2])})])


def test_mismatched_parameter_names_are_rejected():
    with pytest.raises(ValueError, match="keys mismatch"):
        fedavg([
            make_result(0, 1, {"w": torch.tensor([0.2])}),
            make_result(1, 1, {"w": torch.tensor([0.4]), "b": torch.tensor([0.1])}),
        ])


def test_mismatched_parameter_shapes_are_rejected():
    with pytest.raises(ValueError, match="shape"):
        fedavg([
            make_result(0, 1, {"w": torch.tensor([0.2])}),
            make_result(1, 1, {"w": torch.tensor([[0.4]])}),
        ])


def test_mismatched_parameter_dtypes_are_rejected():
    with pytest.raises(ValueError, match="dtype"):
        fedavg([
            make_result(0, 1, {"w": torch.tensor([0.2], dtype=torch.float32)}),
            make_result(1, 1, {"w": torch.tensor([0.4], dtype=torch.float64)}),
        ])


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_parameters_are_rejected(value):
    with pytest.raises(ValueError, match="NaN or Inf"):
        fedavg([
            make_result(0, 1, {"w": torch.tensor([0.2])}),
            make_result(1, 1, {"w": torch.tensor([value])}),
        ])


def test_duplicate_clients_are_rejected():
    with pytest.raises(ValueError, match="duplicate client result"):
        fedavg([
            make_result(0, 1, {"w": torch.tensor([0.2])}),
            make_result(0, 1, {"w": torch.tensor([0.4])}),
        ])


def test_weights_use_num_samples_not_processed_samples():
    # 客户端 A 处理 3,000 个样本但只有 1,000 个独立样本；B 反之。权重只看 num_samples。
    weights_result = fedavg([
        make_result(0, 1000, {"w": torch.tensor([1.0])}, processed_samples=3000),
        make_result(1, 3000, {"w": torch.tensor([3.0])}, processed_samples=1000),
    ])
    assert weights_result["w"].item() == pytest.approx(2.5)


def test_aggregated_state_loads_into_mlp():
    model = MNISTMLP()
    states = []
    for offset in (0.1, 0.3):
        states.append({name: value + offset for name, value in model.state_dict().items()})
    aggregated = fedavg([make_result(0, 1, states[0]), make_result(1, 3, states[1])])
    checked = validate_state_dict(model, aggregated, name="aggregated_state")
    restored = MNISTMLP()
    restored.load_state_dict(checked, strict=True)
    images = torch.randn(4, 1, 28, 28)
    with torch.inference_mode():
        logits = restored(images)
    assert logits.shape == (4, 10) and torch.isfinite(logits).all()
    assert all(value.device.type == "cpu" for value in aggregated.values())
    assert all(not value.requires_grad for value in aggregated.values())
