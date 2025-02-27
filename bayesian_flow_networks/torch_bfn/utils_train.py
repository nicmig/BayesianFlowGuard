from torch_bfn.networks import UNetVDM, classicUNet, GPT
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

    # Build common adapters if applicable
    ia_cfg = model_cfg["input_adapter"]
    oa_cfg = model_cfg["output_adapter"]
    
    if ia_cfg["type"] != "FourierImageInputAdapter":
        raise ValueError("Only FourierImageInputAdapter is currently supported.")
    
    input_adapter = FourierImageInputAdapter(
        input_channels=ia_cfg["input_channels"],
        input_shape=ia_cfg["input_shape"],
        output_height=ia_cfg["output_height"],
        pos_embed_size=ia_cfg["pos_embed_size"],
        add_mask=ia_cfg["add_mask"],
        add_pos_feats=ia_cfg["add_pos_feats"]
    )
    if oa_cfg["type"] != "OutputAdapter":
        raise ValueError("Only OutputAdapter is currently supported.")
    
    output_adapter = OutputAdapter(
        input_height=oa_cfg["input_height"],
        output_channels=oa_cfg["output_channels"],
        output_height=oa_cfg["output_height"]
    )

    arch_cfg = model_cfg["architecture"]

    # Depending on the model type, extract and map the parameters accordingly.
    if model_type == "UNetVDM":
        model = UNetVDM(
            input_adapter=input_adapter,
            output_adapter=output_adapter,
            embedding_dim=arch_cfg["embedding_dim"],
            input_channels=arch_cfg["input_channels"],
            n_blocks=arch_cfg["n_blocks"],
            n_attention_heads=arch_cfg["n_attention_heads"],
            attention_everywhere=["attention_everywhere"],
            norm_groups=arch_cfg["norm_groups"],
            image_size=arch_cfg["image_size"],
            dropout_prob=arch_cfg["dropout_prob"]
        )
    elif model_type == "classicUNet":
        model = classicUNet(
            input_adapter=input_adapter,
            image_size=arch_cfg["image_size"],
            in_channels=arch_cfg["in_channels"],
            out_channels=arch_cfg["out_channels"],
            num_res_blocks=arch_cfg["num_res_blocks"],
            num_heads=arch_cfg["num_heads"],
            channel_mult=tuple(arch_cfg["channel_mult"]),
            dropout=arch_cfg["dropout"]
        )
    elif model_type == "GPT":
        model = GPT(
            # Map GPT-specific parameters here
            vocab_size=arch_cfg["vocab_size"],
            n_layers=arch_cfg["n_layers"],
            # add additional GPT parameters
        )
    else:
        raise ValueError(f"Unknown model type '{model_type}' in config.")
    return model


