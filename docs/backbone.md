# QR-ATS Backbone Implementation

## 1. Purpose

The backbone provides a shared image classifier for all calibration methods evaluated in the QR-ATS research project.

A CIFAR-10-adapted ResNet-18 is used to generate raw classification logits. Within each model seed, all calibration methods must use the same trained and frozen backbone.

This design isolates the effect of calibration methods from differences in classifier architecture and parameters.

## 2. Architecture

The backbone is implemented using `torchvision.models.resnet18`.

| Component | Specification |
|---|---|
| Architecture | ResNet-18 |
| Dataset | CIFAR-10 |
| Input shape | B × 3 × 32 × 32 |
| Input dtype | torch.float32 |
| Pretrained weights | Disabled |
| First convolution | 3 × 3 |
| First convolution stride | 1 |
| First convolution padding | 1 |
| First convolution output channels | 64 |
| First convolution bias | Disabled |
| Initial max pooling | Identity |
| Residual stage blocks | [2, 2, 2, 2] |
| Global average pooling | Adaptive average pooling |
| Final classification layer | Linear(512, 10) |
| Output shape | B × 10 |
| Output dtype | torch.float32 |
| Output activation | None |
| Total parameters | 11,173,962 |
| Initially trainable parameters | 11,173,962 |

The replacement first convolution uses Kaiming normal initialization with fan-out mode and ReLU nonlinearity.

## 3. Feature Map Dimensions

| Stage | Output dimensions |
|---|---|
| Input | B × 3 × 32 × 32 |
| First convolution | B × 64 × 32 × 32 |
| Residual stage 1 | B × 64 × 32 × 32 |
| Residual stage 2 | B × 128 × 16 × 16 |
| Residual stage 3 | B × 256 × 8 × 8 |
| Residual stage 4 | B × 512 × 4 × 4 |
| Global average pooling | B × 512 × 1 × 1 |
| Flatten | B × 512 |
| Classification layer | B × 10 |

## 4. Configuration

The architecture configuration is defined in:

`configs/backbone.yaml`

The model configuration reader validates the dataset dimensions, architecture, class count, convolution settings, pretrained-weight policy, and initial pooling policy.

Unsupported architecture settings are rejected.

Training and runtime configuration validation are handled separately from architecture validation.

## 5. Public API

Implementation file: `src/model.py`

### load_model_config(config_path)

Loads and validates the fixed backbone architecture configuration.

Returns a dictionary containing the validated architecture settings.

### build_model(config_path)

Constructs a new randomly initialized CIFAR-10 ResNet-18.

The factory does not download pretrained weights, load checkpoints, freeze parameters, or automatically move the model to a GPU.

Random seed initialization and device placement are caller responsibilities.

### validate_model_input_batch(images)

Validates a non-empty, contiguous, finite float32 PyTorch tensor with shape B × 3 × 32 × 32.

Normalized inputs are not restricted to the interval [0, 1].

### validate_model_logits(logits, expected_batch_size)

Validates finite float32 PyTorch logits with shape B × 10.

The validator checks structural properties and does not independently establish that arbitrary external model outputs are unnormalized logits.

### forward_logits(model, images)

Validates model inputs, executes the model, validates its output, and returns raw logits.

The function preserves the caller-selected training or evaluation mode and does not disable gradient computation or detach outputs.

## 6. Data Pipeline Integration

The backbone consumes normalized model-ready tensors produced by `src/data.py`.

The data pipeline is responsible for image conversion, normalization, and authorized training augmentation.

The backbone does not perform additional image normalization.

The following splits are supported by the current clean data pipeline:

- classifier_train
- classifier_val
- calibrator_fit
- calibrator_dev

The official test DataLoader remains blocked until the experimental protocol permits final evaluation.

## 7. Raw Logits and Calibration

The backbone returns ten raw logits per image in the shared CIFAR-10 class order.

Softmax and temperature scaling are not included in the backbone.

Calibration methods operate on raw logits after backbone training and checkpoint freezing.

For cache records, individual logits are converted to NumPy float32 vectors with shape (10,).

The unique logit key is:

(source_id, corruption_type, severity, model_seed)

Metadata and logits must remain aligned.

## 8. Reproducibility

Registered model seeds:

- 42
- 123
- 2026

The caller must initialize the random seed using `src.seed.seed_everything` before constructing a model.

Repeated model initialization and inference were verified for all three registered seeds in the local CPU environment.

Different seeds produced different model states.

### Local initialization fingerprints

The fingerprints below include model parameters and buffers. They were computed from tensor names, data types, shapes, and contiguous tensor bytes.

Seed 42:

`de6f67f98330b64efb84104f5ad1b85fc65543e2ae985c33566f5e282e98fe81`

Seed 123:

`de40deda0815826f5bd1b1373172e6bcc021fd1c950486ed191ca64df506cb6e`

Seed 2026:

`0acee9a7fc8aea404e60b7205b08ef86e3f8312fdaf926f0488baa5e6f5f4635`

These are initialization fingerprints, not trained checkpoint file checksums.

Bitwise reproducibility across different software versions, hardware platforms, and CPU/GPU environments is not guaranteed.

## 9. Planned Training Protocol

| Setting | Value |
|---|---|
| Training split | classifier_train |
| Validation split | classifier_val |
| Model seeds | 42, 123, 2026 |
| Full training epochs | 60 |
| Batch size | 128 |
| Loss | Cross-entropy |
| Optimizer | SGD |
| Learning rate | 0.1 |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Scheduler | Cosine annealing |
| Full-run scheduler T_max | 60 |
| Minimum learning rate | 0.0 |
| Checkpoint selection | Minimum validation NLL |
| Pilot seed | 42 |
| Pilot epochs | 2 |

Actual training, including the pilot experiment, will be performed using a GPU-enabled Google Colab environment.

The pilot scheduler configuration and GPU-specific dependency versions must be documented before execution.

After training, the selected backbone checkpoint for each seed will be frozen and used in evaluation mode.

## 10. Validation Results

Validation date: 2026-12-18.

Local environment:

- Windows
- Python 3.11.18
- PyTorch 2.16.0+cpu
- Torchvision 0.29.2+cpu
- CPU execution

### Manual validation

- Model configuration validation: Passed.
- Architecture validation: Passed.
- Parameter count verification: Passed.
- Input and output validation: Passed.
- Forward inference for batch sizes 1, 2, 8, and 16: Passed.
- Repeated inference consistency: Passed.
- Gradient flow verification: Passed.
- Three-seed initialization reproducibility: Passed.
- Real data integration: Passed.

### Gradient verification

- Trainable parameter tensors: 62.
- Parameter tensors receiving gradients: 62.
- Parameter tensors receiving nonzero gradients: 62.
- Gradient elements: 11,173,962.
- Missing gradients: 0.
- Invalid gradients: 0.
- Optimizer updates: 0.

The synthetic cross-entropy loss was 1.9651293754577637.

This value is a smoke-test result, not a trained classifier performance metric.

### Real data integration

| Split | Images processed |
|---|---:|
| classifier_train | 8 |
| classifier_val | 8 |
| calibrator_fit | 8 |
| calibrator_dev | 8 |
| Total | 32 |

- Valid logit records: 32.
- Unique source IDs: 32.
- Unique logit keys: 32.
- Duplicate source IDs: 0.
- Duplicate logit keys: 0.
- Official test images processed: 0.

The generated logits were temporary validation outputs from an untrained model and were not saved as experimental calibration inputs.

## 11. Automated Tests

Test implementation: `tests/test_model.py`

| Category | Tests |
|---|---:|
| Configuration | 43 |
| Architecture | 17 |
| Input validation | 30 |
| Logits validation | 36 |
| Forward interface | 23 |
| Gradient flow | 9 |
| Reproducibility | 10 |
| Real data integration | 24 |
| Total | 192 |

Model test suite:

192 passed in 18.51 seconds.

Full project regression suite:

828 passed in 66.07 seconds.

The real data integration tests require the locally prepared CIFAR-10 dataset and manifests.

## 12. Limitations

- The backbone has not yet been trained.
- No trained checkpoint has been generated.
- No classifier accuracy or calibration performance has been established.
- GPU execution and reproducibility remain unverified.
- Corrupted-image integration remains pending.
- The validated forward interface currently requires float32 tensors.
- Mixed-precision execution is not supported by the current strict output validation.
- Finite-value checks may introduce GPU synchronization overhead.
- Sampled integration tests do not establish full-dataset logit coverage.
- The experimental protocol remains unlocked.

## 13. Implementation Status

Backbone implementation: Completed.

Local CPU validation: Completed.

Automated model tests: Completed.

Full project regression testing: Completed.

GPU pilot training: Pending.

Full three-seed training: Pending.

Checkpoint freezing: Pending.

Experimental logit extraction: Pending.

Official test evaluation: Not performed.
