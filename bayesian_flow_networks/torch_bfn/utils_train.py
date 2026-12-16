from torch_bfn.networks import UNetVDM, GPT, XUnet
from torch_bfn.networks.adapters import *
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

def build_model_from_config(config_file: str):
    """_summary_

    Args:
        cfg (dict): _description_
    """
    cfg = load_config(config_file)
    model_cfg = cfg["model"]
    model_type = model_cfg["type"]
    arch_cfg = model_cfg["architecture"]

    # Build common adapters if applicable
    ia_cfg = model_cfg["input_adapter"]
    oa_cfg = model_cfg["output_adapter"]

    if ia_cfg["type"] != "FourierImageInputAdapter":
        raise ValueError("Only FourierImageInputAdapter is currently supported.")

    input_adapter = FourierImageInputAdapter(
        input_channels=ia_cfg["input_channels"],
        input_shape=ia_cfg["input_shape"],
        output_height=ia_cfg["output_height"],
        add_pos_feats=ia_cfg["add_pos_feats"]
    )
    if oa_cfg["type"] != "OutputAdapter":
        raise ValueError("Only OutputAdapter is currently supported.")

    output_adapter = OutputAdapter(
        input_height=oa_cfg["input_height"],
        output_channels=oa_cfg["output_channels"],
        output_height=oa_cfg["output_height"]
    )

    if model_type == "XUnet":
        # XUnet reshapes inputs internally (image_size/channels) and does not
        # use input/output adapters.
        return XUnet(
            input_adapter=input_adapter,
            output_adapter=output_adapter,
            dim=arch_cfg["dim"],
            channels=arch_cfg["channels"],
            image_size=arch_cfg["image_size"],
            dim_mults=tuple(arch_cfg["dim_mults"]),
            num_blocks_per_stage=tuple(arch_cfg["num_blocks_per_stage"]),
            num_self_attn_per_stage=tuple(arch_cfg["num_self_attn_per_stage"]),
            nested_unet_depths=tuple(arch_cfg["nested_unet_depths"]),
            attn_heads=tuple(arch_cfg["attn_heads"]),
            attn_dim_head=arch_cfg["attn_dim_head"],
            use_convnext=arch_cfg.get("use_convnext", True),
        )

    # Depending on the model type, extract and map the parameters accordingly.
    if model_type == "UNetVDM":
        model = UNetVDM(
            input_adapter=input_adapter,
            output_adapter=output_adapter,
            embedding_dim=arch_cfg["embedding_dim"],
            input_channels=arch_cfg["channels"],
            n_blocks=arch_cfg["n_blocks"],
            n_attention_heads=arch_cfg["n_attention_heads"],
            attention_everywhere=arch_cfg["attention_everywhere"],
            norm_groups=arch_cfg["norm_groups"],
            image_size=arch_cfg["image_size"],
            use_mid_attention=arch_cfg.get("use_mid_attention", True),
            dropout_prob=arch_cfg["dropout_prob"]
        )
    elif model_type == "GPT":
        model = GPT(
            input_adapter=input_adapter,
            output_adapter=output_adapter,
            vocab_size=arch_cfg["vocab_size"],
            n_layer=arch_cfg["n_layers"],
            # misses some additional parameters
        )
    else:
        raise ValueError(f"Unknown model type '{model_type}' in config.")
    return model


