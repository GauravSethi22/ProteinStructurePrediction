import torch
from tqdm import tqdm
import numpy as np
from sidechainnet.structure.structure import trig_transform
from helper import init_loss_optimizer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _feature_tensor(batch):
    """Concatenate one-hot sequence, PSSM, and secondary structure."""
    return torch.cat(
        [batch.seqs.float(), batch.evolutionary.float(), batch.secondary.float()],
        dim=-1,
    )


def _batch_inputs(batch, mode, device):
    """Move one SidechainNet batch onto the training device."""
    if mode == "seqs":
        seqs = batch.seqs_int.to(device).long()
    elif mode == "pssms":
        seqs = _feature_tensor(batch).to(device)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Use 'seqs' or 'pssms'.")
    attention_mask = batch.masks.to(device)
    raw_angles = batch.angles.to(device)
    present = torch.isfinite(raw_angles) & raw_angles.ne(0)
    true_angles = trig_transform(torch.nan_to_num(raw_angles, nan=0.0))
    loss_mask = present.unsqueeze(-1).expand(*present.shape, 2)
    return seqs, attention_mask, true_angles, loss_mask


def validation(model, datasplit, device, loss_fn, mode):
    """Evaluate a model (sequence->sin/cos represented angles [-1,1]) on RMSE."""
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in datasplit:
            seqs, attention_mask, true_angles, loss_mask = _batch_inputs(batch, mode, device)
            predicted_angles = model(seqs, mask=attention_mask)
            loss = loss_fn(predicted_angles[loss_mask], true_angles[loss_mask])
            total += float(loss)
            n += 1
    if n == 0:
        return float("nan")
    return float(np.sqrt(total / n))

def _record_split(name, dataloader, model, device, loss_fn, mode, history):
    if name not in dataloader:
        print(f"     {name} split is not in this dataset; skipping.")
        return
    value = validation(model, dataloader[name], device, loss_fn, mode)
    history.append(value)
    print(f"     {name:10} loss = {value:.4f}")


def train(model, config, dataloader, device):
    optimizer, batch_losses, epoch_training_losses, epoch_validation10_losses, epoch_validation90_losses, mse_loss = init_loss_optimizer(model, config)
    completed_steps = 0
    reached_step_limit = False
    for epoch in range(config.epoch):
        if reached_step_limit:
            break
        model.train()
        print(f"Epoch {epoch}")
        progress_bar = tqdm(total=len(dataloader["train"]), smoothing=0)
        for batch in dataloader["train"]:
            optimizer.zero_grad(set_to_none=True)
            seqs, attention_mask, true_angles, loss_mask = _batch_inputs(batch, config.mode, device)
            predicted_angles = model(seqs, mask=attention_mask)
            loss = mse_loss(predicted_angles[loss_mask], true_angles[loss_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()

            batch_losses.append(float(loss.detach()))
            progress_bar.update(1)
            progress_bar.set_description(f"RMSE Loss = {np.sqrt(float(loss)):.4f}")
            completed_steps += 1
            if config.max_steps and completed_steps >= config.max_steps:
                reached_step_limit = True
                break
        progress_bar.close()
        if reached_step_limit:
            print(f"Stopped after {completed_steps} training batches (--max_steps).")
            break

        _record_split("train-eval", dataloader, model, device, mse_loss, config.mode, epoch_training_losses)
        _record_split("valid-10", dataloader, model, device, mse_loss, config.mode, epoch_validation10_losses)
        _record_split("valid-90", dataloader, model, device, mse_loss, config.mode, epoch_validation90_losses)
        model.train()

    if not reached_step_limit and "test" in dataloader:
        test_loss = validation(model, dataloader["test"], device, mse_loss, config.mode)
        print(f"Test loss = {test_loss:.4f}")

    if batch_losses:
        plt.figure()
        plt.plot(np.sqrt(np.asarray(batch_losses)), label="batch loss")
        plt.ylabel("RMSE")
        plt.xlabel("Step")
        plt.title("Training Loss over Time")
        plt.tight_layout()
        plt.savefig("TrainingLoss.png")
        plt.close()

    if epoch_training_losses or epoch_validation10_losses or epoch_validation90_losses:
        plt.figure()
        if epoch_training_losses:
            plt.plot(epoch_training_losses, label="train-eval")
        if epoch_validation10_losses:
            plt.plot(epoch_validation10_losses, label="valid-10")
        if epoch_validation90_losses:
            plt.plot(epoch_validation90_losses, label="valid-90")
        plt.ylabel("RMSE")
        plt.xlabel("Epoch")
        plt.title("Training and Validation Losses over Time")
        plt.legend()
        plt.tight_layout()
        plt.savefig("ValidationLoss.png")
        plt.close()

    return model