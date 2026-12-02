import os
import random
import warnings

warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
warnings.filterwarnings("ignore", module="Bio")

import numpy as np
import sidechainnet as scn
import torch

from config import get_parameters
from model import ProteinNet
from trainer import train
from visualize import build_visualizable_structures, plot_protein

seed = 0
random.seed(seed)
os.environ["PYTHONHASHSEED"] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
else:
    device = torch.device("cpu")
print(f"Using {device} for training.")


def align_input_settings(config):
    """Keep the embedding mode consistent with the selected data representation."""
    if config.mode == "seqs":
        if not config.integer_sequence:
            print("Sequence mode uses integer residues, so integer_sequence is enabled.")
            config.integer_sequence = True
        if config.d_in == 49:
            print("Sequence mode uses 21 residue ids (20 amino acids plus padding). d_in set to 21.")
            config.d_in = 21
    elif config.integer_sequence:
        print("PSSM mode uses real-valued features, so integer_sequence is disabled.")
        config.integer_sequence = False
    return config


def build_model(config):
    model = ProteinNet(
        d_hidden=config.d_hidden,
        dim=config.dim,
        d_in=config.d_in,
        d_embedding=config.d_embedding,
        heads=config.n_heads,
        dim_head=config.head_dim,
        integer_sequence=config.integer_sequence,
    )
    return model.to(device)


def load_dataloaders(config):
    print(
        f"Loading SidechainNet casp_version={config.casp_version!r}, "
        f"thinning={config.thinning}."
    )
    dataloader = scn.load(
        casp_version=config.casp_version,
        casp_thinning=config.thinning,
        with_pytorch="dataloaders",
        batch_size=config.batch,
        dynamic_batching=False,
        num_workers=config.num_workers,
        scn_dataset=False,
    )
    print("Available Dataloaders =", list(dataloader.keys()))
    return dataloader


def main(config, dataloader):
    model = build_model(config)
    trained_model = train(model, config, dataloader, device)
    os.makedirs(config.model_save_path, exist_ok=True)
    weights_path = os.path.join(config.model_save_path, "model_weights.pth")
    torch.save(trained_model.state_dict(), weights_path)
    print(f"Saved weights to {weights_path}")


def plot(idx, dataloader, config):
    model = build_model(config)
    weights_path = os.path.join(config.model_save_path, "model_weights.pth")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"No weights found at {weights_path}. Train first with --train true."
        )
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    os.makedirs(config.plot_dir, exist_ok=True)
    predicted, reference = build_visualizable_structures(
        model, dataloader["train"], config, device
    )
    predicted_pdb = os.path.join(config.plot_dir, f"{idx}_pred.pdb")
    reference_pdb = os.path.join(config.plot_dir, f"{idx}_true.pdb")
    predicted.to_pdb(predicted_pdb, title="prediction")
    reference.to_pdb(reference_pdb, title="reference")
    plot_protein(
        predicted_pdb,
        reference_pdb,
        html_path=os.path.join(config.plot_dir, f"{idx}_compare.html"),
    )


if __name__ == "__main__":
    config = align_input_settings(get_parameters())
    print("Model Configuration:")
    print(config)
    dataloader = load_dataloaders(config)
    if config.train:
        main(config, dataloader)
    else:
        plot(config.idx, dataloader, config)
