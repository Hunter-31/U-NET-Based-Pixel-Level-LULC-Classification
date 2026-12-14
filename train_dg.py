"""Train / score the project's U-Net on the DeepGlobe split made by split_data.py.

Train:     python train_dg.py
Score:     python train_dg.py --eval checkpoints_dg/best_model.pth
Run it from the main project folder (next to predict.py and the unet folder).
Saves to checkpoints_dg/, so the old checkpoints are never overwritten.
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from unet import UNet

CLASS_NAMES = ["urban", "agri", "range", "forest", "water", "barren"]
UNKNOWN = 6  # class 6 = unknown; ignored in the loss and in the scores

# Colour -> class index. Each channel is thresholded at 128 to give a 3-bit code (R*4 + G*2 + B).
LUT = np.full(8, UNKNOWN, dtype=np.uint8)
LUT[0b011] = 0  # cyan     urban
LUT[0b110] = 1  # yellow   agriculture
LUT[0b101] = 2  # magenta  rangeland
LUT[0b010] = 3  # green    forest
LUT[0b001] = 4  # blue     water
LUT[0b111] = 5  # white    barren
# black (0b000) and red (0b100, not a class) stay UNKNOWN


def mask_to_idx(mask_img):
    m = np.asarray(mask_img.convert("RGB"))
    code = ((m[..., 0] >= 128).astype(np.uint8) * 4
            + (m[..., 1] >= 128).astype(np.uint8) * 2
            + (m[..., 2] >= 128).astype(np.uint8))
    return LUT[code]


def list_ids(img_dir):
    return sorted(p.name[:-8] for p in Path(img_dir).glob("*_sat.jpg"))


class DGDataset(Dataset):
    def __init__(self, root, ids, scale=0.5, crop=None, train=False, repeat=1):
        self.img_dir = Path(root) / "img"
        self.mask_dir = Path(root) / "mask"
        self.ids, self.scale, self.crop = ids, scale, crop
        self.train, self.repeat = train, repeat

    def __len__(self):
        return len(self.ids) * self.repeat

    def __getitem__(self, i):
        name = self.ids[i % len(self.ids)]
        img = Image.open(self.img_dir / f"{name}_sat.jpg").convert("RGB")
        mask = Image.open(self.mask_dir / f"{name}_mask.png").convert("RGB")
        if self.scale != 1:
            size = (int(img.width * self.scale), int(img.height * self.scale))
            img = img.resize(size)                   # same resize call predict.py uses
            mask = mask.resize(size, Image.NEAREST)  # nearest keeps the exact class colours
        x = np.asarray(img)
        y = mask_to_idx(mask)
        if self.train:
            c = min(self.crop, x.shape[0], x.shape[1])
            top = random.randint(0, x.shape[0] - c)
            left = random.randint(0, x.shape[1] - c)
            x, y = x[top:top + c, left:left + c], y[top:top + c, left:left + c]
            if random.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if random.random() < 0.5:
                x, y = x[::-1], y[::-1]
            k = random.randint(0, 3)
            x, y = np.rot90(x, k), np.rot90(y, k)
        x = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(np.ascontiguousarray(y)).long()
        if self.train:  # light colour jitter so the model copes better with other imagery
            x = (x - 0.5) * random.uniform(0.8, 1.2) + 0.5 + random.uniform(-0.08, 0.08)
            x = (x * torch.empty(3, 1, 1).uniform_(0.95, 1.05)).clamp(0, 1)
        return x, y


def class_weights(root, ids):
    counts = np.zeros(7)
    for name in ids:
        m = Image.open(Path(root) / "mask" / f"{name}_mask.png").convert("RGB")
        m = m.resize((m.width // 8, m.height // 8), Image.NEAREST)
        counts += np.bincount(mask_to_idx(m).ravel(), minlength=7)
    freq = counts[:6] / max(counts[:6].sum(), 1)
    w = np.clip(freq, 1e-4, None) ** -0.5  # softer than plain inverse frequency
    w = w / w.mean()
    return torch.tensor(np.append(w, 0.0), dtype=torch.float32), freq


def dice_loss(logits, y, eps=1e-6):
    valid = (y != UNKNOWN).unsqueeze(1).float()
    probs = torch.softmax(logits, dim=1)[:, :6] * valid
    onehot = F.one_hot(y, 7).permute(0, 3, 1, 2)[:, :6].float() * valid
    inter = (probs * onehot).sum((0, 2, 3))
    card = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    present = onehot.sum((0, 2, 3)) > 0  # only classes that appear in this batch
    if not present.any():
        return logits.sum() * 0
    dice = (2 * inter + eps) / (card + eps)
    return 1 - dice[present].mean()


@torch.no_grad()
def evaluate(net, loader, device, amp, tta=False):
    """Confusion matrix over the whole set: rows = true class 0-5, columns = predicted class 0-6."""
    net.eval()
    cm = torch.zeros(6, 7, dtype=torch.long)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            p = torch.softmax(net(x).float(), 1)
            if tta:
                p = p + torch.softmax(net(x.flip(3)).float(), 1).flip(3)
                p = p + torch.softmax(net(x.flip(2)).float(), 1).flip(2)
        pred = p.argmax(1).cpu()
        valid = y < UNKNOWN
        cm += torch.bincount(y[valid] * 7 + pred[valid], minlength=42).view(6, 7)
    return cm


def summarize(cm):
    cm = cm.double()
    tp = cm.diag()                 # correct pixels per class
    row = cm.sum(1)                # pixels truly in each class
    col = cm.sum(0)[:6]            # pixels predicted as each class
    union = row + col - tp
    iou = torch.where(union > 0, tp / union.clamp(min=1), torch.full_like(tp, float("nan")))
    return iou, torch.nanmean(iou).item()


def report(cm):
    iou, miou = summarize(cm)
    per_class = "  ".join(f"{n}={v:.3f}" for n, v in zip(CLASS_NAMES, iou.tolist()))
    return f"mIoU={miou:.4f} | {per_class}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dg/trainval")
    ap.add_argument("--out", default="checkpoints_dg")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--repeat", type=int, default=3, help="random crops per image per epoch")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval", metavar="CHECKPOINT", help="only score this checkpoint")
    ap.add_argument("--eval-data", default="data/dg/test")
    ap.add_argument("--tta", action="store_true", help="flip augmentation when scoring")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else ""
    print(f"device: {device} {gpu} | bf16 autocast: {amp}")
    torch.backends.cudnn.benchmark = True
    pin = device.type == "cuda"

    net = UNet(n_channels=3, n_classes=7, bilinear=True).to(device)

    def eval_loader(root, ids):
        ds = DGDataset(root, ids, scale=args.scale, train=False)
        return DataLoader(ds, batch_size=1, shuffle=False,
                          num_workers=min(args.workers, 2), pin_memory=pin)

    if args.eval:
        net.load_state_dict(torch.load(args.eval, map_location=device))
        ids = list_ids(Path(args.eval_data) / "img")
        cm = evaluate(net, eval_loader(args.eval_data, ids), device, amp, args.tta)
        print(f"{args.eval_data}: {len(ids)} images | {report(cm)}")
        return

    ids = list_ids(Path(args.data) / "img")
    random.Random(42).shuffle(ids)
    n_val = max(1, int(len(ids) * 0.1))
    val_ids, train_ids = ids[:n_val], ids[n_val:]
    print(f"train {len(train_ids)} | val {len(val_ids)} images")

    weights, freq = class_weights(args.data, train_ids)
    print("class share:", {n: round(float(f), 3) for n, f in zip(CLASS_NAMES, freq)})
    print("class weights:", [round(float(w), 2) for w in weights])

    train_ds = DGDataset(args.data, train_ids, args.scale, args.crop, True, args.repeat)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin, drop_last=True,
                              persistent_workers=args.workers > 0)
    val_loader = eval_loader(args.data, val_ids)

    ce = nn.CrossEntropyLoss(weight=weights.to(device), ignore_index=UNKNOWN)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.1)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    best = -1.0
    try:
        for epoch in range(1, args.epochs + 1):
            net.train()
            t0, total = time.time(), 0.0
            for step, (x, y) in enumerate(train_loader, 1):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    logits = net(x)
                logits = logits.float()
                loss = ce(logits, y) + 0.5 * dice_loss(logits, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                total += loss.item()
                if step % 50 == 0:
                    print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                          f"loss {total / step:.4f}", flush=True)

            cm = evaluate(net, val_loader, device, amp)
            miou = summarize(cm)[1]
            msg = (f"epoch {epoch}/{args.epochs} | loss {total / len(train_loader):.4f} | "
                   f"val {report(cm)} | {time.time() - t0:.0f}s")
            if device.type == "cuda":
                msg += f" | peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
            print(msg, flush=True)

            torch.save(net.state_dict(), out / "last_model.pth")
            if miou > best:
                best = miou
                torch.save(net.state_dict(), out / "best_model.pth")
                print(f"  new best val mIoU {best:.4f} -> {out / 'best_model.pth'}", flush=True)
    except KeyboardInterrupt:
        torch.save(net.state_dict(), out / "interrupted_model.pth")
        print("stopped early; weights saved to", out / "interrupted_model.pth")


if __name__ == "__main__":
    main()
