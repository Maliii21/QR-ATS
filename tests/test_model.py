"""Tests for the QR-ATS CIFAR-10 ResNet-18 backbone."""

import copy
import gc
import hashlib

import numpy as np
import pytest
import torch
import yaml

from torch import nn

from src.contracts import (
    LOGIT_DIM,
    NUM_CLASSES,
    validate_logit_record,
    logit_key,
)

from src.data import (
    build_dataloader,
    validate_model_batch,
)

from src.model import (
    DEFAULT_BACKBONE_CONFIG_PATH,
    MODEL_INPUT_SHAPE,
    load_model_config,
    build_model,
    validate_model_input_batch,
    validate_model_logits,
    forward_logits,
)

from src.seed import (
    MODEL_SEEDS,
    seed_everything,
)


EXPECTED_PARAMETER_COUNT = 11_173_962

AUTHORIZED_SPLITS = (
    "classifier_train",
    "classifier_val",
    "calibrator_fit",
    "calibrator_dev",
)


@pytest.fixture
def valid_config():
    """Return a fresh copy of the backbone configuration."""

    with DEFAULT_BACKBONE_CONFIG_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        return yaml.safe_load(file)


@pytest.fixture
def valid_images():
    """Return a deterministic synthetic image batch."""

    generator = torch.Generator().manual_seed(100)

    return torch.randn(
        4,
        3,
        32,
        32,
        generator=generator,
        dtype=torch.float32,
    )


@pytest.fixture
def valid_logits():
    """Return a deterministic synthetic logits batch."""

    generator = torch.Generator().manual_seed(200)

    return torch.randn(
        4,
        LOGIT_DIM,
        generator=generator,
        dtype=torch.float32,
    )


@pytest.fixture(scope="module")
def evaluation_model():
    """Construct a shared evaluation-only model."""

    seed_everything(42)

    model = build_model()
    model.eval()

    yield model

    del model
    gc.collect()


def write_config(tmp_path, config):
    """Write a temporary configuration for testing."""

    path = tmp_path / "backbone.yaml"

    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file)

    return path


def state_fingerprint(model):
    """Compute a fingerprint of parameters and buffers."""

    digest = hashlib.sha256()

    for name, tensor in model.state_dict().items():

        digest.update(name.encode("utf-8"))

        digest.update(
            str(tensor.dtype).encode("utf-8")
        )

        digest.update(
            str(tuple(tensor.shape)).encode("utf-8")
        )

        digest.update(
            tensor.detach()
            .cpu()
            .contiguous()
            .numpy()
            .tobytes()
        )

    return digest.hexdigest()

# ============================================================
# Configuration tests
# ============================================================


def test_default_model_configuration():

    config = load_model_config()

    assert config["architecture"] == "resnet18"
    assert config["pretrained"] is False
    assert config["num_classes"] == NUM_CLASSES
    assert config["input_channels"] == 3
    assert config["image_size"] == 32

    assert config["first_conv"] == {
        "kernel_size": 3,
        "stride": 1,
        "padding": 1,
    }

    assert config["initial_maxpool"] is False


def test_model_input_shape_constant():

    assert MODEL_INPUT_SHAPE == (3, 32, 32)


def test_custom_valid_config(
    tmp_path,
    valid_config,
):

    path = write_config(
        tmp_path,
        valid_config,
    )

    assert load_model_config(path) == load_model_config()


@pytest.mark.parametrize(
    "invalid_config",
    [
        None,
        [],
        "invalid",
        42,
    ],
)
def test_invalid_configuration_root(
    tmp_path,
    invalid_config,
):

    path = write_config(
        tmp_path,
        invalid_config,
    )

    with pytest.raises(ValueError):
        load_model_config(path)


@pytest.mark.parametrize(
    "section",
    [
        "dataset",
        "model",
    ],
)
def test_missing_configuration_section(
    tmp_path,
    valid_config,
    section,
):

    del valid_config[section]

    path = write_config(
        tmp_path,
        valid_config,
    )

    with pytest.raises(ValueError):
        load_model_config(path)


@pytest.mark.parametrize(
    "section, field, invalid_value",
    [
        ("dataset", "name", "CIFAR-100"),
        ("dataset", "num_classes", 100),
        ("dataset", "num_classes", 10.0),
        ("dataset", "num_classes", True),
        ("dataset", "image_size", 64),
        ("dataset", "image_size", 32.0),
        ("dataset", "channels", 1),
        ("dataset", "channels", True),
        ("model", "architecture", "resnet50"),
        ("model", "architecture", None),
        ("model", "pretrained", True),
        ("model", "pretrained", 0),
        ("model", "pretrained", "false"),
        ("model", "num_classes", 100),
        ("model", "num_classes", 10.0),
        ("model", "num_classes", True),
        ("model", "initial_maxpool", True),
        ("model", "initial_maxpool", 0),
        ("model", "first_conv", None),
        ("model", "first_conv", []),
    ],
)
def test_invalid_configuration_values(
    tmp_path,
    valid_config,
    section,
    field,
    invalid_value,
):

    config = copy.deepcopy(valid_config)

    config[section][field] = invalid_value

    path = write_config(
        tmp_path,
        config,
    )

    with pytest.raises(ValueError):
        load_model_config(path)


@pytest.mark.parametrize(
    "field, invalid_value",
    [
        ("kernel_size", 7),
        ("kernel_size", 3.0),
        ("kernel_size", True),
        ("stride", 2),
        ("stride", 1.0),
        ("stride", True),
        ("padding", 0),
        ("padding", 3),
        ("padding", 1.0),
        ("padding", True),
    ],
)
def test_invalid_first_convolution(
    tmp_path,
    valid_config,
    field,
    invalid_value,
):

    valid_config["model"]["first_conv"][field] = (
        invalid_value
    )

    path = write_config(
        tmp_path,
        valid_config,
    )

    with pytest.raises(ValueError):
        load_model_config(path)


@pytest.mark.parametrize(
    "field",
    [
        "kernel_size",
        "stride",
        "padding",
    ],
)
def test_missing_first_convolution_field(
    tmp_path,
    valid_config,
    field,
):

    del valid_config["model"]["first_conv"][field]

    path = write_config(
        tmp_path,
        valid_config,
    )

    with pytest.raises(ValueError):
        load_model_config(path)


def test_missing_configuration_file(tmp_path):

    path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        load_model_config(path)

# ============================================================
# Architecture tests
# ============================================================


def test_model_is_pytorch_module(
    evaluation_model,
):

    assert isinstance(
        evaluation_model,
        nn.Module,
    )


def test_first_convolution(
    evaluation_model,
):

    conv = evaluation_model.conv1

    assert isinstance(conv, nn.Conv2d)
    assert conv.in_channels == 3
    assert conv.out_channels == 64
    assert conv.kernel_size == (3, 3)
    assert conv.stride == (1, 1)
    assert conv.padding == (1, 1)
    assert conv.bias is None


def test_initial_maxpool_disabled(
    evaluation_model,
):

    assert isinstance(
        evaluation_model.maxpool,
        nn.Identity,
    )


@pytest.mark.parametrize(
    "stage",
    [
        "layer1",
        "layer2",
        "layer3",
        "layer4",
    ],
)
def test_residual_stage_block_count(
    evaluation_model,
    stage,
):

    layer = getattr(
        evaluation_model,
        stage,
    )

    assert len(layer) == 2


def test_global_average_pooling(
    evaluation_model,
):

    assert isinstance(
        evaluation_model.avgpool,
        nn.AdaptiveAvgPool2d,
    )

    assert evaluation_model.avgpool.output_size == (
        1,
        1,
    )


def test_final_classification_layer(
    evaluation_model,
):

    fc = evaluation_model.fc

    assert isinstance(fc, nn.Linear)
    assert fc.in_features == 512
    assert fc.out_features == NUM_CLASSES


def test_total_parameter_count(
    evaluation_model,
):

    total = sum(
        parameter.numel()
        for parameter in evaluation_model.parameters()
    )

    assert total == EXPECTED_PARAMETER_COUNT


def test_all_parameters_trainable(
    evaluation_model,
):

    assert all(
        parameter.requires_grad
        for parameter in evaluation_model.parameters()
    )


def test_parameters_are_finite(
    evaluation_model,
):

    assert all(
        torch.isfinite(parameter).all().item()
        for parameter in evaluation_model.parameters()
    )


def test_parameters_are_float32(
    evaluation_model,
):

    assert all(
        parameter.dtype == torch.float32
        for parameter in evaluation_model.parameters()
    )


def test_model_has_no_softmax_module(
    evaluation_model,
):

    assert not any(
        isinstance(
            module,
            (nn.Softmax, nn.LogSoftmax),
        )
        for module in evaluation_model.modules()
    )


def test_model_default_device(
    evaluation_model,
):

    assert all(
        parameter.device.type == "cpu"
        for parameter in evaluation_model.parameters()
    )


def test_model_factory_returns_independent_models():

    seed_everything(42)

    model_a = build_model()
    model_b = build_model()

    assert model_a is not model_b

    assert (
        model_a.conv1.weight.data_ptr()
        != model_b.conv1.weight.data_ptr()
    )


def test_model_factory_default_training_mode():

    model = build_model()

    assert model.training is True

# ============================================================
# Model input validation tests
# ============================================================


@pytest.mark.parametrize(
    "batch_size",
    [1, 2, 4, 8, 16, 128],
)
def test_valid_model_input_batch(batch_size):

    images = torch.zeros(
        batch_size,
        3,
        32,
        32,
        dtype=torch.float32,
    )

    assert validate_model_input_batch(images) is None


@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        [],
        "invalid",
        np.zeros((4, 3, 32, 32), dtype=np.float32),
    ],
)
def test_invalid_model_input_type(invalid_input):

    with pytest.raises(TypeError):
        validate_model_input_batch(invalid_input)


@pytest.mark.parametrize(
    "shape",
    [
        (3, 32, 32),
        (4, 32, 32, 3),
        (4, 1, 32, 32),
        (4, 4, 32, 32),
        (4, 3, 64, 64),
        (4, 3, 32, 16),
        (4, 3, 32, 32, 1),
        (0, 3, 32, 32),
    ],
)
def test_invalid_model_input_shape(shape):

    images = torch.zeros(
        shape,
        dtype=torch.float32,
    )

    with pytest.raises(ValueError):
        validate_model_input_batch(images)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float64,
        torch.float16,
        torch.bfloat16,
        torch.int64,
        torch.uint8,
        torch.bool,
    ],
)
def test_invalid_model_input_dtype(dtype):

    images = torch.zeros(
        4, 3, 32, 32,
        dtype=dtype,
    )

    with pytest.raises(TypeError):
        validate_model_input_batch(images)


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_nonfinite_model_input(
    valid_images,
    invalid_value,
):

    valid_images[0, 0, 0, 0] = invalid_value

    with pytest.raises(ValueError):
        validate_model_input_batch(valid_images)


def test_noncontiguous_model_input(valid_images):

    images = valid_images.transpose(2, 3)

    assert not images.is_contiguous()

    with pytest.raises(ValueError):
        validate_model_input_batch(images)


def test_normalized_values_outside_unit_interval():

    images = torch.zeros(
        2, 3, 32, 32,
        dtype=torch.float32,
    )

    images[0, 0, 0, 0] = -2.5
    images[1, 0, 0, 0] = 2.5

    assert validate_model_input_batch(images) is None


def test_input_validation_does_not_modify_tensor(
    valid_images,
):

    original = valid_images.clone()

    validate_model_input_batch(valid_images)

    assert torch.equal(valid_images, original)

# ============================================================
# Model logits validation tests
# ============================================================


@pytest.mark.parametrize(
    "batch_size",
    [1, 2, 4, 8, 16, 128],
)
def test_valid_model_logits(batch_size):

    logits = torch.zeros(
        batch_size,
        LOGIT_DIM,
        dtype=torch.float32,
    )

    assert validate_model_logits(
        logits,
        batch_size,
    ) is None


@pytest.mark.parametrize(
    "invalid_logits",
    [
        None,
        [],
        "invalid",
        np.zeros((4, 10), dtype=np.float32),
    ],
)
def test_invalid_logits_type(invalid_logits):

    with pytest.raises(TypeError):
        validate_model_logits(
            invalid_logits,
            4,
        )


@pytest.mark.parametrize(
    "batch_size",
    [
        0,
        -1,
        True,
        False,
        4.0,
        "4",
        None,
    ],
)
def test_invalid_expected_batch_size(
    valid_logits,
    batch_size,
):

    with pytest.raises(ValueError):
        validate_model_logits(
            valid_logits,
            batch_size,
        )


@pytest.mark.parametrize(
    "shape",
    [
        (10,),
        (4, 9),
        (4, 11),
        (3, 10),
        (5, 10),
        (4, 10, 1),
        (0, 10),
    ],
)
def test_invalid_logits_shape(shape):

    logits = torch.zeros(
        shape,
        dtype=torch.float32,
    )

    with pytest.raises(ValueError):
        validate_model_logits(logits, 4)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float64,
        torch.float16,
        torch.bfloat16,
        torch.int64,
        torch.uint8,
        torch.bool,
    ],
)
def test_invalid_logits_dtype(dtype):

    logits = torch.zeros(
        4, 10,
        dtype=dtype,
    )

    with pytest.raises(TypeError):
        validate_model_logits(logits, 4)


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_nonfinite_logits(
    valid_logits,
    invalid_value,
):

    valid_logits[0, 0] = invalid_value

    with pytest.raises(ValueError):
        validate_model_logits(
            valid_logits,
            4,
        )


def test_raw_logits_can_be_negative():

    logits = torch.linspace(
        -10.0,
        10.0,
        steps=40,
        dtype=torch.float32,
    ).reshape(4, 10)

    assert validate_model_logits(
        logits,
        4,
    ) is None


def test_logits_validation_does_not_modify_tensor(
    valid_logits,
):

    original = valid_logits.clone()

    validate_model_logits(valid_logits, 4)

    assert torch.equal(valid_logits, original)


def test_logits_validation_preserves_gradient_flag():

    logits = torch.randn(
        4, 10,
        dtype=torch.float32,
        requires_grad=True,
    )

    validate_model_logits(logits, 4)

    assert logits.requires_grad

# ============================================================
# Forward interface tests
# ============================================================


@pytest.mark.parametrize(
    "batch_size",
    [1, 2, 4, 8, 16],
)
def test_forward_output_shape(
    evaluation_model,
    batch_size,
):

    images = torch.zeros(
        batch_size,
        3,
        32,
        32,
        dtype=torch.float32,
    )

    with torch.inference_mode():
        logits = forward_logits(
            evaluation_model,
            images,
        )

    assert logits.shape == (
        batch_size,
        LOGIT_DIM,
    )

    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all().item()
    assert logits.device == images.device


def test_forward_matches_direct_model_output(
    evaluation_model,
    valid_images,
):

    with torch.inference_mode():

        direct_logits = evaluation_model(
            valid_images
        )

        validated_logits = forward_logits(
            evaluation_model,
            valid_images,
        )

    assert torch.equal(
        direct_logits,
        validated_logits,
    )


def test_repeated_forward_consistency(
    evaluation_model,
    valid_images,
):

    with torch.inference_mode():

        logits_a = forward_logits(
            evaluation_model,
            valid_images,
        )

        logits_b = forward_logits(
            evaluation_model,
            valid_images,
        )

    assert torch.equal(logits_a, logits_b)


def test_forward_preserves_evaluation_mode(
    evaluation_model,
    valid_images,
):

    assert evaluation_model.training is False

    with torch.inference_mode():
        forward_logits(
            evaluation_model,
            valid_images,
        )

    assert evaluation_model.training is False


def test_forward_does_not_modify_inputs(
    evaluation_model,
    valid_images,
):

    original = valid_images.clone()

    with torch.inference_mode():
        forward_logits(
            evaluation_model,
            valid_images,
        )

    assert torch.equal(valid_images, original)


def test_inference_logits_do_not_require_gradients(
    evaluation_model,
    valid_images,
):

    with torch.inference_mode():
        logits = forward_logits(
            evaluation_model,
            valid_images,
        )

    assert not logits.requires_grad


def test_evaluation_forward_preserves_model_state(
    evaluation_model,
    valid_images,
):

    before = state_fingerprint(
        evaluation_model
    )

    with torch.inference_mode():
        forward_logits(
            evaluation_model,
            valid_images,
        )

    after = state_fingerprint(
        evaluation_model
    )

    assert before == after


def test_softmax_probability_normalization(
    evaluation_model,
    valid_images,
):

    with torch.inference_mode():

        logits = forward_logits(
            evaluation_model,
            valid_images,
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

    assert torch.all(
        probabilities >= 0
    ).item()

    assert torch.all(
        probabilities <= 1
    ).item()

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(len(valid_images)),
        atol=1e-6,
    )


def test_softmax_preserves_argmax(
    evaluation_model,
    valid_images,
):

    with torch.inference_mode():

        logits = forward_logits(
            evaluation_model,
            valid_images,
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

    assert torch.equal(
        logits.argmax(dim=1),
        probabilities.argmax(dim=1),
    )


@pytest.mark.parametrize(
    "invalid_model",
    [
        None,
        "invalid",
        42,
    ],
)
def test_forward_rejects_invalid_model(
    invalid_model,
    valid_images,
):

    with pytest.raises(TypeError):
        forward_logits(
            invalid_model,
            valid_images,
        )


def test_forward_rejects_invalid_input(
    evaluation_model,
):

    images = torch.zeros(
        4, 32, 32, 3,
        dtype=torch.float32,
    )

    with pytest.raises(ValueError):
        forward_logits(
            evaluation_model,
            images,
        )


class InvalidOutputModel(nn.Module):
    """A deliberately invalid model for interface tests."""

    def __init__(self, output):
        super().__init__()
        self.output = output

    def forward(self, images):
        return self.output


@pytest.mark.parametrize(
    "invalid_output, expected_error",
    [
        (None, TypeError),
        (torch.zeros(4, 9), ValueError),
        (torch.zeros(3, 10), ValueError),
        (
            torch.zeros(4, 10, dtype=torch.float64),
            TypeError,
        ),
        (
            torch.full((4, 10), float("nan")),
            ValueError,
        ),
        (
            torch.full((4, 10), float("inf")),
            ValueError,
        ),
    ],
)
def test_forward_rejects_invalid_model_output(
    valid_images,
    invalid_output,
    expected_error,
):

    model = InvalidOutputModel(
        invalid_output
    )

    with pytest.raises(expected_error):
        forward_logits(
            model,
            valid_images,
        )

# ============================================================
# Gradient flow tests
# ============================================================


@pytest.fixture(scope="module")
def gradient_result():
    """Run one synthetic backward pass for gradient tests."""

    seed_everything(42)

    model = build_model()
    model.train()

    generator = torch.Generator().manual_seed(300)

    images = torch.randn(
        4, 3, 32, 32,
        generator=generator,
        dtype=torch.float32,
    )

    labels = torch.tensor(
        [0, 3, 6, 9],
        dtype=torch.int64,
    )

    original_parameters = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    model.zero_grad(set_to_none=True)

    logits = forward_logits(model, images)

    loss = nn.CrossEntropyLoss()(
        logits,
        labels,
    )

    loss.backward()

    yield {
        "model": model,
        "logits": logits,
        "loss": loss,
        "original_parameters": original_parameters,
    }

    gc.collect()


def test_training_mode_preserved(gradient_result):

    assert gradient_result["model"].training is True


def test_training_logits_require_gradients(
    gradient_result,
):

    assert gradient_result["logits"].requires_grad


def test_cross_entropy_loss_is_finite(
    gradient_result,
):

    loss = gradient_result["loss"]

    assert loss.ndim == 0
    assert torch.isfinite(loss).item()
    assert loss.item() >= 0


def test_all_trainable_parameters_receive_gradients(
    gradient_result,
):

    model = gradient_result["model"]

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None, (
                f"Missing gradient: {name}"
            )


def test_gradient_shapes_match_parameters(
    gradient_result,
):

    model = gradient_result["model"]

    for parameter in model.parameters():

        if parameter.requires_grad:

            assert parameter.grad.shape == parameter.shape


def test_all_gradients_are_finite(
    gradient_result,
):

    model = gradient_result["model"]

    for name, parameter in model.named_parameters():

        if parameter.requires_grad:

            assert torch.isfinite(
                parameter.grad
            ).all().item(), name


def test_gradient_element_count(
    gradient_result,
):

    model = gradient_result["model"]

    total = sum(
        parameter.grad.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert total == EXPECTED_PARAMETER_COUNT


def test_nonzero_gradient_flow(
    gradient_result,
):

    model = gradient_result["model"]

    assert any(
        torch.count_nonzero(parameter.grad).item() > 0
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def test_backward_does_not_update_parameters(
    gradient_result,
):

    model = gradient_result["model"]

    original = gradient_result["original_parameters"]

    for name, parameter in model.named_parameters():

        assert torch.equal(
            parameter.detach(),
            original[name],
        )

# ============================================================
# Model reproducibility tests
# ============================================================


@pytest.fixture(scope="module")
def reproducibility_results():
    """Verify repeated initialization for all model seeds."""

    generator = torch.Generator().manual_seed(100)

    images = torch.randn(
        2, 3, 32, 32,
        generator=generator,
        dtype=torch.float32,
    )

    results = {}

    for seed in MODEL_SEEDS:

        fingerprints = []
        outputs = []

        for _ in range(2):

            seed_everything(seed)

            model = build_model()
            model.eval()

            fingerprints.append(
                state_fingerprint(model)
            )

            with torch.inference_mode():

                logits = forward_logits(
                    model,
                    images,
                )

            outputs.append(
                logits.clone()
            )

            del model, logits
            gc.collect()

        results[seed] = {
            "fingerprints": fingerprints,
            "outputs": outputs,
        }

    return results


@pytest.mark.parametrize(
    "seed",
    MODEL_SEEDS,
)
def test_same_seed_initialization(
    reproducibility_results,
    seed,
):

    fingerprints = reproducibility_results[
        seed
    ]["fingerprints"]

    assert fingerprints[0] == fingerprints[1]


@pytest.mark.parametrize(
    "seed",
    MODEL_SEEDS,
)
def test_same_seed_forward_logits(
    reproducibility_results,
    seed,
):

    outputs = reproducibility_results[
        seed
    ]["outputs"]

    assert torch.equal(
        outputs[0],
        outputs[1],
    )


def test_different_seed_initialization(
    reproducibility_results,
):

    fingerprints = [
        reproducibility_results[
            seed
        ]["fingerprints"][0]
        for seed in MODEL_SEEDS
    ]

    assert len(set(fingerprints)) == len(MODEL_SEEDS)


@pytest.mark.parametrize(
    "seed_a, seed_b",
    [
        (42, 123),
        (42, 2026),
        (123, 2026),
    ],
)
def test_different_seed_forward_logits(
    reproducibility_results,
    seed_a,
    seed_b,
):

    logits_a = reproducibility_results[
        seed_a
    ]["outputs"][0]

    logits_b = reproducibility_results[
        seed_b
    ]["outputs"][0]

    assert not torch.equal(
        logits_a,
        logits_b,
    )

# ============================================================
# Real data integration tests
# ============================================================


@pytest.fixture(scope="module")
def real_integration_results(evaluation_model):
    """Validate real CIFAR-10 samples from authorized splits."""

    seed = 42
    sample_size = 8

    seed_everything(seed)

    results = {}

    for split in AUTHORIZED_SPLITS:

        loader = build_dataloader(
            split=split,
            seed=seed,
        )

        iterator = iter(loader)
        batch = next(iterator)

        validate_model_batch(
            batch,
            expected_split=split,
        )

        images = batch["image"][:sample_size]

        with torch.inference_mode():

            logits = forward_logits(
                evaluation_model,
                images,
            )

            repeated_logits = forward_logits(
                evaluation_model,
                images,
            )

        numpy_logits = (
            logits.cpu()
            .numpy()
            .copy()
        )

        records = []

        for index in range(sample_size):

            record = {
                "source_id": batch["source_id"][index],
                "split": batch["split"][index],
                "label": int(
                    batch["label"][index].item()
                ),
                "corruption_type": (
                    batch["corruption_type"][index]
                ),
                "family": batch["family"][index],
                "severity": int(
                    batch["severity"][index].item()
                ),
                "model_seed": seed,
                "logits": numpy_logits[index].copy(),
            }

            records.append(record)

        results[split] = {
            "input_shape": tuple(images.shape),
            "input_dtype": images.dtype,
            "logits": logits,
            "repeated_logits": repeated_logits,
            "records": records,
            "source_ids": tuple(
                batch["source_id"][:sample_size]
            ),
            "labels": tuple(
                batch["label"][:sample_size].tolist()
            ),
        }

        del iterator, loader, batch
        del images, logits, repeated_logits
        del numpy_logits

        gc.collect()

    return results


@pytest.mark.parametrize(
    "split",
    AUTHORIZED_SPLITS,
)
def test_real_data_input_compatibility(
    real_integration_results,
    split,
):

    result = real_integration_results[split]

    assert result["input_shape"] == (
        8, 3, 32, 32
    )

    assert result["input_dtype"] == torch.float32


@pytest.mark.parametrize(
    "split",
    AUTHORIZED_SPLITS,
)
def test_real_data_logits(
    real_integration_results,
    split,
):

    logits = real_integration_results[
        split
    ]["logits"]

    assert logits.shape == (8, LOGIT_DIM)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all().item()
    assert not logits.requires_grad


@pytest.mark.parametrize(
    "split",
    AUTHORIZED_SPLITS,
)
def test_real_data_repeated_inference(
    real_integration_results,
    split,
):

    result = real_integration_results[split]

    assert torch.equal(
        result["logits"],
        result["repeated_logits"],
    )


@pytest.mark.parametrize(
    "split",
    AUTHORIZED_SPLITS,
)
def test_real_data_logit_record_contract(
    real_integration_results,
    split,
):

    records = real_integration_results[
        split
    ]["records"]

    assert len(records) == 8

    for record in records:

        validate_logit_record(record)

        assert record["split"] == split
        assert record["model_seed"] == 42
        assert record["logits"].dtype == np.float32
        assert record["logits"].shape == (LOGIT_DIM,)


@pytest.mark.parametrize(
    "split",
    AUTHORIZED_SPLITS,
)
def test_real_data_metadata_alignment(
    real_integration_results,
    split,
):

    result = real_integration_results[split]

    for index, record in enumerate(
        result["records"]
    ):

        assert record["source_id"] == (
            result["source_ids"][index]
        )

        assert record["label"] == (
            result["labels"][index]
        )

        assert record["split"] == split

        assert record["corruption_type"] == "clean"
        assert record["family"] == "clean"
        assert record["severity"] == 0

        np.testing.assert_array_equal(
            record["logits"],
            result["logits"][index].cpu().numpy(),
        )


def test_integration_source_ids_are_unique(
    real_integration_results,
):

    source_ids = [
        record["source_id"]
        for result in real_integration_results.values()
        for record in result["records"]
    ]

    assert len(source_ids) == 32
    assert len(set(source_ids)) == 32


def test_integration_logit_keys_are_unique(
    real_integration_results,
):

    keys = [
        logit_key(record)
        for result in real_integration_results.values()
        for record in result["records"]
    ]

    assert len(keys) == 32
    assert len(set(keys)) == 32


def test_integration_excludes_official_test(
    real_integration_results,
):

    assert set(
        real_integration_results
    ) == set(AUTHORIZED_SPLITS)

    for result in real_integration_results.values():

        for record in result["records"]:

            assert record["source_id"].startswith(
                "train:"
            )

            assert record["split"] != "test"


def test_official_test_dataloader_is_blocked():

    with pytest.raises(PermissionError):

        build_dataloader(
            split="test",
            seed=42,
        )
