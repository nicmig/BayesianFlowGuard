# BayesianFlowGuard

BayesianFlowGuard is a PyTorch framework for **Bayesian Flow Networks (BFNs)** that also includes **continuous-data sequential Monte Carlo (SMC) inpainting, and out-of-distribution (OOD) detection**. This release contains the MNIST implementation, evaluation workflows for the OOD detection, and result figures.

First of all, this repo is an implementation of BFNs based on previous implementation but with different modifications like the integration of different inference solvers or the continuous-data SMC inpainting. Second, it tests BFNs for OOD detection using the SMC inpainting process.

The central idea is to hide part of an input, reconstruct it with particles, and measure its agreement with a BFN trained only on in-distribution (ID) data. Particle weights and their temporal evolution provide a signal related to particle filtering for fault detection.

## Features in this repo

- Continuous-time BFN training for data in `[-1, 1]`, with UNetVDM and XUnet backbones.
- Standard Bayesian-update sampling and ODE inference. The SDE path is experimental and is not used for OOD evaluation.
- SMC inpainting with weights computed only on observed pixels and stable log-sum-exp evidence estimates.
- Non-greedy multinomial, systematic, or stratified resampling with replacement.
- Pre-resampling traces for incremental log-evidence, normalised effective sample size (ESS), weight entropy, weighted particle variance, and resampling events.
- Final hidden-region reconstruction MSE and ID-only OOD calibration.

The SMC inpainting, trace collection, robust profile scores, and OOD workflows are the main extensions developed in BayesianFlowGuard.

![Standard and ODE BFN inference on MNIST](assets/bfn_mnist_inference_methods.png)

## SMC-based OOD detection

Particles have shape `(P, B, D)`: particle count, batch size, and flattened input dimension. Raw weights are unnormalised incremental log-weights with shape `(P, B)`. Normalisation and diagnostics occur before resampling at every update.

The evidence baseline is

```text
ell_t = log((1 / P) * sum_p unnormalised_incremental_weight[t, p])
energy = -sum_t ell_t
```

Higher energy means more OOD. For temporal-profile scoring, an ID-only reference supplies the median and median absolute deviation (MAD) for each feature and timestep:

```text
deviation = abs((value - ID_median) / (1.4826 * ID_MAD + epsilon))
deviation = min(deviation, 5)
```

A feature score averages its deviations over time. The combined score averages all four features over time. Thresholds are fitted on a separate ID calibration subset. OOD labels are used only for evaluation.

![Non-greedy SMC particle evolution](assets/mnist_smc_particle_evolution.gif)

## Installation

Python 3.10 or newer is required.

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ./bayesian_flow_networks
```

Run commands from the repository root. Use `venv/bin/python` if the environment is not activated.

## Train and prepare MNIST experiments

```bash
venv/bin/python bayesian_flow_networks/examples/cnt_data.py \
  --config bayesian_flow_networks/configs/unet_vdm/mnist_unetVDM.yaml
```

Training saves `saved_models/best_ema_model_unetVDM_mnist.pt`. Download the evaluation datasets with:

```bash
venv/bin/python - <<'PY'
from torchvision import datasets

for dataset in (datasets.MNIST, datasets.KMNIST, datasets.FashionMNIST):
    dataset(root="data", train=False, download=True)
PY
```

Datasets, checkpoints, and large raw outputs are not bundled with the repository.

## SMC trace API

Given a trained network `model` and images in `(B, C, H, W)` format with training normalisation:

```python
from torch_bfn.speed_inpainting import create_checkerboard_mask, smc_inpaint

mask = create_checkerboard_mask(
    (1, 28, 28), num_blocks=7, batch_size=len(images), device=model_device
)
result = smc_inpaint(
    model,
    images,
    mask,
    num_steps=100,
    num_particles=100,
    collect_trace=True,
    resampling_method="systematic",
    device_str=str(model_device),
)

energy = result.energy
log_evidence_trace = result.trace.incremental_log_evidence
reconstruction_mse = result.reconstruction_loss
```

`model` is the trained network called as `model(x, t)`. Robust profile scoring is implemented in `torch_bfn.ood.simple`.

## Reproduce the MNIST evaluation

```bash
# Collect 100 held-out MNIST reference traces with fixed masks and seeds.
venv/bin/python bayesian_flow_networks/examples/collect_smc_id_reference.py

# Evaluate disjoint ID calibration/test subsets against KMNIST and FashionMNIST.
venv/bin/python bayesian_flow_networks/examples/evaluate_smc_simple_ood.py

# Generate diagnostic curves, score distributions, tables, and representative traces.
venv/bin/python bayesian_flow_networks/examples/report_smc_diagnostics.py
```

Outputs are written under `outputs/smc_id_reference_mnist*` and `outputs/smc_simple_ood/`.

## Results

The primary evaluation used 100 particles, 100 steps, a seven-block checkerboard, multinomial resampling, 100 samples per split, and nine runs. OOD is the positive class.

| OOD | Score | AUROC mean ± std | AUPRC | FPR95 |
|---|---|---:|---:|---:|
| FashionMNIST | Combined profile | 0.9678 ± 0.0078 | 0.9636 | 0.1444 |
| FashionMNIST | Final MSE | 0.9516 ± 0.0056 | 0.9532 | 0.2167 |
| FashionMNIST | −Total log-evidence | **0.9850 ± 0.0045** | **0.9861** | **0.0922** |
| KMNIST | Combined profile | 0.8909 ± 0.0133 | 0.8959 | 0.5111 |
| KMNIST | Final MSE | 0.9416 ± 0.0079 | 0.9430 | 0.2578 |
| KMNIST | −Total log-evidence | **0.9674 ± 0.0020** | **0.9702** | **0.1956** |

Non-greedy SMC shows a measurable MNIST ID/OOD signal. The combined temporal profile does not outperform total log-evidence, and final MSE is stronger than the combined profile on KMNIST. Detection quality also depends on the backbone, particle count, mask, and inference seed.

![ID and OOD SMC diagnostic curves](assets/mnist_smc_diagnostic_curves.png)

Additional artifacts: [primary metrics](results/mnist_smc_robustness_primary.csv), [score distributions](assets/mnist_smc_score_distributions.png), and [particle sensitivity](assets/mnist_smc_particle_sensitivity.png).

## Repository layout

```text
bayesian_flow_networks/
├── configs/                 # Model and training configurations
├── examples/                # Training, evaluation, and reporting scripts
├── tests/                   # SMC/OOD tests
└── torch_bfn/
    ├── bfn.py               # BFNs and inference methods
    ├── speed_inpainting.py  # SMC inpainting and traces
    ├── networks/            # Model architectures and adapters
    └── ood/                 # OOD detectors and scoring
assets/                      # Published figures and animation
results/                     # Compact result snapshots
```

## Upcoming extension

Next, we want to test it on the ICONIC-444 dataset and compare it to the OOD detection methods they tested. Finally, we want to see how it performs on time-series data instead of image data. There, we want to use some data from bearing failures.

## References

- Graves et al., [Bayesian Flow Networks](https://arxiv.org/abs/2308.07037), 2023.
- NNAISENSE, [original BFN implementation](https://github.com/nnaisense/bfn).
- ML-GSAI, [BFN-Solver](https://github.com/ML-GSAI/BFN-Solver).
- InstaDeep, [protein-sequence-bfn](https://github.com/instadeepai/protein-sequence-bfn), inpainting inspiration.

## License

BayesianFlowGuard is released under the [Apache License 2.0](LICENSE). Upstream notices are listed in [NOTICE](NOTICE).
