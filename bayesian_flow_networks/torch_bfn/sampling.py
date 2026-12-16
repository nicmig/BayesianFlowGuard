import torch as th
import os
from torch_bfn.bfn import ContinuousBFN
from torch_bfn.utils import EMA
from torch_bfn.utils_train import build_model_from_config, load_config
import matplotlib.pyplot as plt
import numpy as np
import time


def back_transform(x):
    x = x * 0.5 + 0.5
    return th.clamp(x, 0, 1)

def dcn(x: th.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().transpose(1, 2, 0)

def plot_samples(samples: th.Tensor, fpath: str = "outputs/samples.png"):
    n = len(samples)
    fig, ax = plt.subplots(1, n, figsize=(n * 4, 4), dpi=150)
    if n == 1:
        ax.imshow(dcn(back_transform(samples[0])))
    else:
        for i in range(n):
            ax[i].imshow(dcn(back_transform(samples[i])))
    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    plt.tight_layout()
    plt.savefig(fpath)
    plt.close()

if __name__ == "__main__":

    config_file_path = "bayesian_flow_networks/configs/unet_vdm/cifar10_unetVDM.yaml"
    print("Let's do some sampling!")
    # load the config file
    cfg = load_config(config_file_path)
    cfg_inpaint = cfg["inpainting"]
    device = th.device("cuda:0" if th.cuda.is_available() else "cpu")
    # Load model parameters
    model_path = cfg["output"]["saved_model_path"]
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path {model_path} does not exist")
    
    # initiate ema model
    net = build_model_from_config(config_file_path)
    ema = EMA()
    checkpoint = th.load(model_path, weights_only=True, map_location="cpu")
    fixed_checkpoint = {k[len("net."):]: v for k, v in checkpoint.items() if k.startswith("net.")}
    ema.load_state_dict(fixed_checkpoint)
    net = ema.ema_copy(net)
    model = ContinuousBFN(
        dim=(3, 32, 32),
        net=net,
        device_str=cfg["training"]["device"],
        dtype_str=cfg["training"]["dtype"],
    )

    start_time = time.time()
    samples = model.sample(5, sigma_1=1e-3,n_timesteps=cfg["training"]["n_timesteps"])
    end_time = time.time() - start_time
    print(f"Standard sampling completed in {end_time:.5f} seconds")
    plot_samples(samples)

    start_time = time.time()
    samples = model.sde_sample(5, sigma_1=1e-3, n_timesteps=cfg["training"]["n_timesteps"])
    end_time = time.time() - start_time
    print(f"SDE sampling completed in {end_time:.5f} seconds")
    plot_samples(samples, "outputs/sde_samples.png")

    start_time = time.time()
    samples = model.ode_sample(5, sigma_1=1e-3, n_timesteps=cfg["training"]["n_timesteps"])
    end_time = time.time() - start_time
    print(f"ODE sampling completed in {end_time:.5f} seconds")
    plot_samples(samples, "outputs/ode_samples.png")