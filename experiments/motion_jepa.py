"""Leave-one-skater-out latent prediction on frozen 3-D reconstructions.

Run with python -B -m experiments.motion_jepa --help from the repository root.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rinkspace.storage import AssetStore
from .motion_windows import (CASES, LEG_DIM, LENGTH, PRIMARY, interval, load_programmes,
                             require, sample, sha, states)

WIDTH = 96
METHODS = ("world", "pelvis", "direct", "direct_long", "frozen", "tuned")
MAX_GAP = max(CASES.values())


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def masks(dim):
    """Masks are structural. No coordinates or derivatives from the hidden chains."""
    flags = np.zeros((len(CASES), LENGTH, 3), dtype="f4")
    query = np.zeros((len(CASES), MAX_GAP), dtype=np.int64)
    valid = np.zeros((len(CASES), MAX_GAP, 2), dtype=bool)
    for i, name in enumerate(CASES):
        lo, hi = interval(name)
        flags[i, lo:hi] = [name.startswith("future"), not name.startswith("right"), not name.startswith("left")]
        query[i, :hi-lo] = np.arange(lo, hi)
        valid[i, :hi-lo] = flags[i, lo, 1:]
    keep = 1 - np.repeat(flags, [dim-2*LEG_DIM, LEG_DIM, LEG_DIM], axis=2)
    return keep, flags, query, valid


def split(owner, test_grid, fold):
    return np.flatnonzero(owner != fold), np.flatnonzero((owner == fold) & test_grid)


class Windows:
    """Cache immutable examples. No cohort-wide normalization or fitted statistics."""
    def __init__(self, ps, device):
        self.owner = np.concatenate([np.full(len(p.start), i) for i, p in enumerate(ps)])
        self.grid = np.concatenate([p.test for p in ps])
        self.full = torch.as_tensor(np.concatenate([states(p) for p in ps]), device=device)
        self.dim = self.full.shape[-1]
        self.keep, self.flag, self.query, self.valid = (
            torch.as_tensor(a, device=device) for a in masks(self.dim))
        self.bank = torch.zeros((len(CASES), len(self.full), MAX_GAP, 29), device=device)
        for i, (name, k) in enumerate(CASES.items()):
            pos = 0
            for p in ps:
                a = sample(p, name)
                n = len(p.start)
                block = np.concatenate([a["cue"], a["delta"].reshape(n, k, 6),
                                        a["target"].reshape(n, k, 6),
                                        np.broadcast_to(a["scale"][None, :, None], (n, k, 1))], axis=-1)
                self.bank[i, pos:pos+n, :k] = torch.as_tensor(block, dtype=torch.float32, device=device)
                pos += n

    def batch(self, ids, task):
        full = self.full[ids]
        x = torch.cat([full*self.keep[task], self.flag[task]], dim=-1)
        z = self.bank[task, ids]
        return (full, x, self.query[task], self.valid[task], z[..., :16],
                z[..., 16:22].unflatten(-1, (2, 3)), z[..., 22:28].unflatten(-1, (2, 3)),
                z[..., 28:, None])


class Encoder(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.embed = nn.Linear(inputs, WIDTH)
        self.local = nn.Conv1d(WIDTH, WIDTH, 5, padding=2)
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(WIDTH, 4, 192, 0., "gelu", batch_first=True, norm_first=True)
            for _ in range(3)
        ])
        self.norm = nn.LayerNorm(WIDTH)
        t = torch.arange(LENGTH)[:, None] / (10000 ** (torch.arange(0, WIDTH, 2)/WIDTH))
        self.register_buffer("pos", .06 * torch.cat([t.sin(), t.cos()], -1))

    def forward(self, x, query):
        h = self.embed(x)
        h = h + self.local(h.transpose(1, 2)).transpose(1, 2) + self.pos
        h = self.norm(self.blocks(h))
        return h.gather(1, query[..., None].expand(-1, -1, WIDTH))


def head(out):
    return nn.Sequential(nn.Linear(WIDTH+16, 160), nn.GELU(), nn.Linear(160, 96),
                         nn.GELU(), nn.Linear(96, out))


def decode(head_net, h, cue, delta, scale):
    # Both learned approaches see identical geometry. Regress metric corrections to
    # the world bridge, optionally mixing in the co-moving bridge per shoe.
    y = head_net(torch.cat([h, cue], -1)).float().unflatten(-1, (2, 4))
    return delta * torch.sigmoid(y[..., 3:]-2) + scale * y[..., :3]


def latent_loss(h, predictor, cue, z, valid):
    # Teacher receives the complete sequence. Standardize target channels over
    # real query tokens only, using just this training minibatch.
    use = valid.any(-1, keepdim=True)
    count = use.sum().clamp_min(1)
    z = z.float()
    centered = z - (z * use).sum((0, 1)) / count
    std = ((centered.square()*use).sum((0, 1)) / count + 1e-4).sqrt()
    target = F.layer_norm(centered/std, (WIDTH,))
    guess = predictor(torch.cat([h, cue], -1)).float()
    loss = ((guess-target).square().mean(-1, keepdim=True)*use).sum() / count
    return loss, std.mean()


def metric_loss(pred, truth, scale, valid):
    # Each example counts once, independent of gap length or number of legs.
    distance = (torch.sum((truth-pred).square(), -1) + 1e-6).sqrt()
    weighted = distance / (scale[..., 0] + .025).sqrt()
    return ((weighted * valid).sum((1, 2))/valid.sum((1, 2))).mean()


def fit(data, schedule, encoder, decoder, kind, epochs, device):
    ssl = kind == "jepa"
    frozen = kind == "frozen"
    encoder.train(not frozen).requires_grad_(not frozen)
    decoder.train()
    if ssl:
        teacher = copy.deepcopy(encoder).eval().requires_grad_(False)
        online, targets = list(encoder.parameters()), list(teacher.parameters())
    params = [p for p in [*encoder.parameters(), *decoder.parameters()] if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.001, weight_decay=.02, fused=device.type == "cuda")
    steps = epochs * len(schedule[0])
    base_lr = .0015 if frozen else .0008
    logs = []
    start = time.perf_counter()
    for e in range(epochs):
        sums = torch.zeros(2, device=device)
        for b, (ids, task) in enumerate(schedule[e]):
            frac = (e*len(schedule[e])+b+1)/steps
            warm = min(1., frac/.07)
            opt.param_groups[0]["lr"] = base_lr*warm*(.1+.9*math.cos(.5*math.pi*frac)**2)
            full, x, query, valid, cue, delta, target, scale = data.batch(ids, task)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h = encoder(x, query)
                if ssl:
                    with torch.no_grad():
                        z = teacher(F.pad(full, (0, 3)), query)
                    loss, diagnostic = latent_loss(h, decoder, cue, z, valid)
                else:
                    pred = decode(decoder, h, cue, delta, scale)
                    loss = metric_loss(pred, target, scale, valid)
                    diagnostic = (valid * (pred-target).norm(dim=-1)).sum()/valid.sum()*1000
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            if ssl:
                with torch.no_grad():
                    torch._foreach_lerp_(targets, online, .001 + .009*(1-frac))
            sums += torch.stack((loss.detach(), diagnostic.detach()))
        avg, diag = (sums/len(schedule[e])).tolist()
        require(math.isfinite(avg+diag), f"Non-finite {kind} training at epoch {e+1}")
        logs.append(dict(epoch=e+1, objective=avg,
                         **{("target_channel_std" if ssl else "training_mm"): diag}))
    seconds = time.perf_counter()-start
    print(f"  {kind:12s} {seconds:5.1f}s  loss {logs[0]['objective']:.5f} -> {avg:.5f}", flush=True)
    return dict(seconds=seconds, logs=logs), (teacher if ssl else None)


@torch.inference_mode()
def predict(data, ids, model, decoder):
    model.eval()
    decoder.eval()
    values = []
    for i in range(len(CASES)):
        task = torch.full_like(ids, i)
        _, x, query, _, cue, delta, _, scale = data.batch(ids, task)
        pred = decode(decoder, model(x, query), cue, delta, scale)
        values.append(pred.cpu().numpy())
    out = np.stack(values)
    require(np.isfinite(out).all(), "Non-finite predictions")
    return out


def make_schedule(rows, epochs, size, seed, device):
    rng = np.random.default_rng(seed)
    orders = []
    for _ in range(epochs):
        ids = torch.as_tensor(rng.permutation(rows), device=device)
        task = torch.as_tensor(rng.integers(len(CASES), size=len(rows), dtype=np.int64), device=device)
        orders.append(list(zip(ids.split(size), task.split(size))))
    return orders


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_fold(data, fold, args, seed, device, folder):
    train, test = split(data.owner, data.grid, fold)
    require(set(data.owner[train]).isdisjoint(data.owner[test]), "Leaked skater")
    ids = torch.as_tensor(test, device=device)
    init = seed + 1009*fold
    torch.manual_seed(init)
    base = Encoder(data.dim+3).to(device)
    readout = head(8).to(device)
    ssl_head = head(WIDTH).to(device)
    n = sum(p.numel() for p in [*base.parameters(), *readout.parameters()])
    logs = dict(train_count=len(train), test_count=len(test), parameters=n, fold=fold, seed=seed,
                train_owners=sorted(set(data.owner[train].tolist())), initialization=init)
    print(f"Fold {fold+1} seed {seed}, {len(train)} train windows, {len(test)} test windows", flush=True)
    # Same minibatches, initial readout and supervision for the paired comparison.
    pre = make_schedule(train, args.epochs, args.batch, init+1, device)
    sup = make_schedule(train, args.epochs, args.batch, init+2, device)
    enc = copy.deepcopy(base)
    logs["jepa"], teacher = fit(data, pre, enc, ssl_head, "jepa", args.epochs, device)
    weights = {"student": cpu_state(enc), "teacher": cpu_state(teacher),
               "predictor": cpu_state(ssl_head)}
    models = {}
    for name, source in (("direct", base), ("frozen", enc), ("tuned", enc)):
        net, out = copy.deepcopy(source), copy.deepcopy(readout)
        logs[name], _ = fit(data, sup, net, out, name, args.epochs, device)
        models[name] = (net, out)
    # Extra control: the same total update count as pretraining plus fine-tuning.
    net, out = copy.deepcopy(models["direct"])
    logs["direct_long"], _ = fit(data, pre, net, out, "direct_long", args.epochs, device)
    models["direct_long"] = (net, out)
    # Test data is only scored after all training, with fixed final checkpoints.
    preds = {}
    for name, (net, out) in models.items():
        weights[name] = [cpu_state(net), cpu_state(out)]
        preds[name] = predict(data, ids, net, out)
    torch.save(weights, folder/"weights.pt")
    np.savez_compressed(folder/"predictions.npz", **preds)
    logs["weights_sha256"] = sha(folder/"weights.pt")
    logs["predictions_sha256"] = sha(folder/"predictions.npz")
    dump(folder/"fit.json", logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--dist", required=True, type=Path, help="Local website release root")
    parser.add_argument("--run", required=True, help="New run name under the data disk event QA area")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 43, 89])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    require(args.epochs > 0 and args.batch > 0 and len(set(args.seeds)) == len(args.seeds), "Invalid training parameters")
    store = AssetStore(Path.cwd())
    require(store.configured and not store.event.is_relative_to(store.project), "External data root required")
    root = (store.event / "qa/motion_jepa").resolve()
    run = (root/args.run).resolve()
    require(run.parent == root, "Expected a single new directory name")
    device = torch.device(args.device)
    torch.set_num_threads(3)
    if device.type == "cuda":
        require(torch.cuda.is_bf16_supported(), "Use a CUDA device supporting bfloat16 or --device cpu")
    ps = list(load_programmes(args.cohort, args.dist))
    require(len(ps) >= 2, "Need at least two skaters")
    run.mkdir(parents=True, exist_ok=False)
    print(run, flush=True)
    start = time.perf_counter()
    config = dict(protocol="lower_body_v1", primary=PRIMARY, cases=CASES, methods=METHODS,
                  cohort=str(args.cohort.resolve()), cohort_sha256=sha(args.cohort),
                  modules={p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("motion_windows.py"))},
                  dist=str(args.dist.resolve()), seeds=args.seeds, epochs=args.epochs, batch=args.batch,
                  device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                  python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  numpy=np.__version__, programmes=[p.meta for p in ps])
    dump(run/"protocol.json", config)
    data = Windows(ps, device)
    for i, p in enumerate(ps):
        # The reconstruction reference stays on the data disk. Predictions are
        # corrections in the local orthonormal axes, stored in metres.
        truth = {}
        for case in CASES:
            a = sample(p, case)
            for k in ("target", "base", "axes", "delta"):
                truth[case+"_"+k] = a[k][p.test]
        np.savez_compressed(run/f"reference_{i}.npz", **truth, start=p.start, pts=p.pts,
                            shot=p.shot, element=p.element)
    for seed in args.seeds:
        for fold in range(len(ps)):
            folder = run/f"s{seed}_f{fold}"
            folder.mkdir()
            train_fold(data, fold, args, seed, device, folder)
    dump(run/"complete.json", dict(seconds=time.perf_counter()-start,
                                   peak_torch_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else 0))
    print(f"Completed {len(ps)*len(args.seeds)} folds in {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
