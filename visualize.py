import os

import torch
from sidechainnet.structure.structure import inverse_trig_transform
import py3Dmol

from trainer import _feature_tensor


def build_visualizable_structures(model, data, config, device):
    """Build the predicted and reference structure for one protein."""
    model.eval()
    with torch.no_grad():
        for batch in data:
            if config.mode == "seqs":
                model_input = batch.seqs_int.to(device).long()
            elif config.mode == "pssms":
                model_input = _feature_tensor(batch).to(device)
            else:
                raise ValueError(f"Unknown mode '{config.mode}'.")
            attention_mask = batch.masks.to(device)
            predicted = inverse_trig_transform(model(model_input, mask=attention_mask))
            predicted = predicted.detach().cpu()
            index = config.idx
            if index < 0 or index >= len(batch):
                raise IndexError(
                    f"Protein index {index} is outside this batch of {len(batch)}."
                )
            reference = batch[index]
            length = len(reference)
            predicted_angles = torch.nan_to_num(predicted[index, :length], nan=0.0)
            predicted_protein = reference.copy()
            predicted_protein.angles = predicted_angles.numpy()
            predicted_protein.sb = None
            predicted_protein.fastbuild(inplace=True)
            return predicted_protein, reference
    raise RuntimeError("The selected dataloader did not yield any proteins.")


def plot_protein(predicted_pdb, reference_pdb, html_path=None):
    """Write a browser page that shows the prediction above the reference structure."""
    with open(predicted_pdb, "r", encoding="utf-8") as predicted_file:
        predicted = predicted_file.read()
    with open(reference_pdb, "r", encoding="utf-8") as reference_file:
        reference = reference_file.read()

    viewer = py3Dmol.view(width=900, height=900, viewergrid=(2, 1))
    viewer.addModel(predicted, "pdb", viewer=(0, 0))
    viewer.addModel(reference, "pdb", viewer=(1, 0))
    viewer.setStyle({"cartoon": {"color": "spectrum"}})
    viewer.zoomTo()

    if html_path is None:
        html_path = os.path.splitext(predicted_pdb)[0] + "_compare.html"
    os.makedirs(os.path.dirname(html_path) or ".", exist_ok=True)
    viewer.write_html(html_path, fullpage=True)
    print(f"Open this file in a browser to compare structures: {html_path}")
    return html_path
