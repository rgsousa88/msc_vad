"""Linear-probe test to localize the temporal-order head bottleneck.

Diagnoses whether the shared encoder's features actually contain the temporal
order signal that ``TemporalOrderHead`` is supposed to read. It freezes the
encoder, extracts exactly the per-frame tokens the head consumes
(``feat.mean(dim=(3,4))`` on the encoder output, ``(N, C, T)``), and trains a
linear logistic probe on them. Then it compares the probe's order-classification
accuracy against:

  * the trained ``TemporalOrderHead`` accuracy (same features, transformer head),
  * chance (0.25 for 4 balanced classes).

Interpretation:
  * probe ~ head (and both ~ chance)  -> the *features* lack order signal
                                          (bottleneck = encoder / input).
  * probe >> head                     -> the features are fine; the bottleneck
                                          is the head or its training.
  * probe ~ chance, head > chance     -> the order signal exists but is not
                                          linearly separable (head is doing real
                                          non-linear work).

Three probes are fit, all on the same features:
  1. ``order``  : concatenation of the 9 per-frame tokens, in order (order-sensitive).
  2. ``diff``   : concatenation of the 8 consecutive frame differences (motion).
  3. ``mean``   : mean of the tokens over T (order-INVARIANT; must be ~chance —
                  this is a sanity check that the probe setup is not leaking order).

Server-only (needs DALI + a trained checkpoint). Example:

    python linear_probe_time_head.py \
        --config_file configConvAttReconTimeFullNewMotionData.json \
        --split val --max_samples 10000
"""
import argparse
import os
import sys

import numpy as np

import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append("..")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from model_factory import ModelFactory
from models import TemporalOrderHead
from trainUtils import set_device, set_seed
from configParser import ConfigParser

from train_conv_att_new_motion_recon_time import create_dali_loaders, ST_RECON_TIME_MODEL, resolve_time_task


def load_model(config, device="cpu"):
    """Load the trained model (same strict-loading logic as the test script)."""
    factory = ModelFactory()
    _, time_n_classes = resolve_time_task(config)
    detach_time = config.get('time_detach', True)
    model = factory.create_model(model_name=config['model'],
                                 inner_channel=config['in_channel'],
                                 out_channel=config['out_channel'],
                                 time_n_classes=time_n_classes,
                                 detach_time=detach_time)
    print(f"Loading {config['saved_model']}")
    checkpoint = torch.load(config['saved_model'])
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    new_state_dict = {}
    for k, v in state_dict.items():
        new_state_dict[k.replace('_orig_mod.', '')] = v

    model.load_state_dict(new_state_dict, strict=True)
    model = model.to(device)
    model.eval()
    return model


def collect_features(model, loader, max_samples):
    """Extract per-frame tokens + labels from a labeled (shuffled) loader.

    Returns:
        X_order, X_diff, X_mean : np.ndarray (N, d) for each probe variant
        y                       : np.ndarray (N,) int labels in {0,1,2,3}
        head_acc                : float accuracy of the trained TemporalOrderHead
    """
    X_order, X_diff, X_mean, y = [], [], [], []
    head_correct, total = 0, 0

    model.eval()
    with torch.no_grad():
        for batch in loader:
            x_time = batch[0]['time_sequence']
            label = batch[0]['label'].long().reshape(-1)      # (N,)

            feat = model.encoder(x_time)                       # (N, C, T, H, W)
            tokens = feat.mean(dim=(3, 4))                     # (N, C, T)

            # 1) ordered concatenation of per-frame tokens (order-sensitive)
            X_order.append(tokens.reshape(tokens.shape[0], -1).cpu().numpy())
            # 2) consecutive frame differences (motion signal)
            diff = tokens[:, :, 1:] - tokens[:, :, :-1]        # (N, C, T-1)
            X_diff.append(diff.reshape(diff.shape[0], -1).cpu().numpy())
            # 3) mean over T (order-invariant sanity check)
            X_mean.append(tokens.mean(dim=2).cpu().numpy())

            y.append(label.cpu().numpy())

            # Trained head accuracy on the *same* features.
            logits = model.time_head(feat)                     # (N, 4)
            head_correct += (logits.argmax(dim=1) == label).sum().item()
            total += label.numel()

            if total >= max_samples:
                break

    X_order = np.concatenate(X_order, axis=0)[:max_samples]
    X_diff = np.concatenate(X_diff, axis=0)[:max_samples]
    X_mean = np.concatenate(X_mean, axis=0)[:max_samples]
    y = np.concatenate(y, axis=0)[:max_samples]

    head_acc = head_correct / max(total, 1)
    return X_order, X_diff, X_mean, y, head_acc


def probe_accuracy(X, y, seed):
    """Standardized logistic regression, 80/20 split, accuracy."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                              random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    # `multi_class` was removed from recent sklearn (binary/multinomial is chosen
    # automatically); leave it out to avoid the deprecation warning.
    clf = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')
    clf.fit(scaler.transform(X_tr), y_tr)
    return clf.score(scaler.transform(X_te), y_te)


def train_head_on_frozen(model, X_order, y, config, epochs=20, lr=1e-3,
                         batch_size=64, seed=12334):
    """Train a *fresh* ``TemporalOrderHead`` on the frozen encoder tokens.

    Reconstructs the per-frame tokens ``(N, C, T)`` from the flattened
    ``X_order`` and feeds them (with dummy spatial dims, since the head pools
    H,W internally) to a newly-initialised head of the same shape as the trained
    one. Returns the final accuracy.

    This isolates the head from the shared-encoder training: if a fresh head on
    *frozen* features reaches the linear-probe level while the trained head sits
    at chance, the bottleneck is joint training (non-stationary shared-encoder
    features), not the head architecture.
    """
    N = X_order.shape[0]
    C = int(config['out_channel'])
    T = int(config['seqLen'])
    n_classes = model.time_head.classifier.out_features

    tokens = torch.from_numpy(X_order.reshape(N, C, T))
    device = model.time_head.classifier.weight.device
    X = tokens.unsqueeze(-1).unsqueeze(-1).to(device).float()   # (N, C, T, 1, 1)
    y_t = torch.from_numpy(y).long().to(device)

    torch.manual_seed(seed)
    head = TemporalOrderHead(in_channels=C, n_classes=n_classes).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    lossf = torch.nn.CrossEntropyLoss()

    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = lossf(head(X[idx]), y_t[idx])
            loss.backward()
            opt.step()

    head.eval()
    with torch.no_grad():
        acc = (head(X).argmax(dim=1) == y_t).float().mean().item()
    return acc


def main():
    parser = argparse.ArgumentParser(description='Linear probe for the time head')
    parser.add_argument('--config_file', type=str, required=True)
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val'])
    parser.add_argument('--max_samples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=12334)
    parser.add_argument('--train_head', action='store_true',
                        help='Also train a fresh TemporalOrderHead on the frozen '
                             'tokens to isolate the joint-training bottleneck.')
    parser.add_argument('--train_head_epochs', type=int, default=20)
    parser.add_argument('--train_head_lr', type=float, default=1e-3)
    args = parser.parse_args()

    config = ConfigParser(args.config_file).config
    set_seed(args.seed)
    device = set_device(use_gpu=config.get('use_gpu', True))

    model = load_model(config, device=device)

    train_iter, val_iter = create_dali_loaders(config)
    loader = val_iter if args.split == 'val' else train_iter

    print(f"Collecting up to {args.max_samples} samples from split={args.split} ...")
    X_order, X_diff, X_mean, y, head_acc = collect_features(model, loader, args.max_samples)

    _, n_classes = resolve_time_task(config)
    # Robustness: if the loader somehow emits labels beyond the task's class count
    # (shouldn't happen), widen to the observed max so bincount doesn't fail.
    n_classes = max(n_classes, int(y.max()) + 1)
    majority = np.bincount(y, minlength=n_classes).max() / len(y)
    chance = 1.0 / n_classes

    print(f"\nCollected {len(y)} samples, {n_classes} classes")
    print(f"Class distribution: {np.bincount(y, minlength=n_classes)}")
    print(f"Feature dims: order={X_order.shape[1]}, diff={X_diff.shape[1]}, mean={X_mean.shape[1]}")
    print(f"Chance accuracy (balanced {n_classes}-class) = {chance:.4f}")
    print(f"Majority-class baseline                 = {majority:.4f}")
    print(f"Trained TemporalOrderHead accuracy      = {head_acc:.4f}")

    acc_order = probe_accuracy(X_order, y, args.seed)
    acc_diff = probe_accuracy(X_diff, y, args.seed)
    acc_mean = probe_accuracy(X_mean, y, args.seed)

    print("\n--- linear probes (logistic regression, 80/20) ---")
    print(f"  order  (concat tokens, order-sensitive)  = {acc_order:.4f}  (vs majority {acc_order - majority:+.4f})")
    print(f"  diff   (concat frame differences)        = {acc_diff:.4f}  (vs majority {acc_diff - majority:+.4f})")
    print(f"  mean   (mean over T, order-INVARIANT)    = {acc_mean:.4f}  (vs majority {acc_mean - majority:+.4f}; control)")

    if args.train_head:
        fresh_head_acc = train_head_on_frozen(model, X_order, y, config,
                                              epochs=args.train_head_epochs,
                                              lr=args.train_head_lr, seed=args.seed)
        print(f"\nFresh TemporalOrderHead on FROZEN features  = {fresh_head_acc:.4f} "
              f"({args.train_head_epochs} epochs, lr={args.train_head_lr})")
    else:
        fresh_head_acc = None

    print("\nInterpretation (all vs the majority baseline, which absorbs class imbalance):")
    # Note: for a 3D-conv encoder the "mean" probe is NOT strictly order-invariant:
    # shuffling changes each frame's local temporal neighbourhood, so even the mean
    # of per-frame tokens changes. A mean >> majority therefore signals that the
    # features are *coherence*-sensitive (the task is solvable by temporal
    # continuity), not necessarily a probe bug.
    if acc_mean > majority + 0.03:
        print("  NOTE: mean-over-T probe beats the majority prior -> the encoder features are")
        print("  temporal-coherence sensitive (3D convs), so 'order'/'diff' are partly a")
        print("  COHERENCE signal, not pure order. Use coherent negatives (reversal/cyclic/")
        print("  block swaps) to test true order.")
    else:
        print("  control OK: mean-over-T probe ~ majority prior (features carry no coherence signal).")

    if acc_order > majority + 0.03:
        print(f"  => features contain a linear signal ({acc_order - majority:+.3f} above the prior).")
    else:
        print("  => features carry no signal above the prior; bottleneck is the encoder/input.")

    if head_acc <= majority + 0.01:
        print(f"  => trained head is AT the majority prior ({head_acc:.4f} ~ {majority:.4f}): it learned nothing.")
    if acc_order > head_acc + 0.03:
        print("  => probe >> trained head: the signal is there but the head isn't learning it.")

    if fresh_head_acc is not None:
        if fresh_head_acc >= acc_order - 0.03:
            print(f"  => fresh head on frozen features ~ probe ({fresh_head_acc:.4f}): the head")
            print("     architecture is FINE; the bottleneck is JOINT training (non-stationary")
            print("     shared-encoder features). Consider detach_time=True or a two-stage")
            print("     (freeze encoder, then train head).")
        elif fresh_head_acc > majority + 0.03:
            print(f"  => fresh head ({fresh_head_acc:.4f}) beats chance but << probe: the head learns")
            print("     only part of the signal on frozen features (harder than linear); keep it.")
        else:
            print(f"  => fresh head ({fresh_head_acc:.4f}) ~ chance even on frozen features: the")
            print("     TRANSFORMER head is failing (architecture/optimisation), not joint training.")


if __name__ == "__main__":
    main()
