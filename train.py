import argparse
import logging
import os
import sys
import random
import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter

# Local imports - ensuring these exist in your directory
from unet import UNet
from utils.dataset import BasicDataset
from eval import eval_net

# --- CONFIGURATION ---
dir_img = 'data/img_subset/'
dir_mask = 'data/masks_subset/'
dir_checkpoint = 'checkpoints/'

def compute_class_weights(loader, num_classes=7):
    pixel_counts = torch.zeros(num_classes, dtype=torch.float64)
    for batch in loader:
        masks = batch['mask'].view(-1)
        bincount = torch.bincount(masks, minlength=num_classes).to(torch.float64)
        pixel_counts += bincount

    # Inverse-frequency weighting to fight class collapse.
    pixel_counts = torch.clamp(pixel_counts, min=1.0)
    inv = 1.0 / pixel_counts
    weights = inv / inv.sum() * num_classes
    # Keep unknown class weaker to reduce noisy learning signal.
    weights[-1] = weights[-1] * 0.2
    return weights.to(torch.float32)

def augment_batch(images, masks):
    if random.random() < 0.5:
        images = torch.flip(images, dims=[3])
        masks = torch.flip(masks, dims=[2])
    if random.random() < 0.5:
        images = torch.flip(images, dims=[2])
        masks = torch.flip(masks, dims=[1])
    k = random.randint(0, 3)
    if k > 0:
        images = torch.rot90(images, k=k, dims=[2, 3])
        masks = torch.rot90(masks, k=k, dims=[1, 2])
    return images, masks

def multiclass_dice_loss(logits, targets, eps=1e-7):
    num_classes = logits.shape[1]
    probs = torch.softmax(logits, dim=1)
    one_hot = torch.nn.functional.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
    intersection = (probs * one_hot).sum(dim=(0, 2, 3))
    cardinality = (probs + one_hot).sum(dim=(0, 2, 3))
    dice = (2.0 * intersection + eps) / (cardinality + eps)
    return 1.0 - dice.mean()

def train_net(net, device, epochs=5, batch_size=1, lr=0.001, val_percent=0.1, img_scale=0.5):
    os.makedirs(dir_checkpoint, exist_ok=True)

    # 1. Create dataset
    dataset = BasicDataset(dir_img, dir_mask, img_scale)
    n_val = int(len(dataset) * val_percent)
    n_train = len(dataset) - n_val
    train, val = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    
    # 2. Simplified DataLoaders
    use_cuda = device.type == 'cuda'
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=use_cuda
    )
    val_loader = DataLoader(
        val, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_cuda
    )

    writer = SummaryWriter(comment=f'LR_{lr}_BS_{batch_size}_SCALE_{img_scale}')

    # 3. Dynamic class balancing to improve minority class learning.
    weight_loader = DataLoader(
        train, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False
    )
    weights_classes = compute_class_weights(weight_loader, num_classes=7).to(device=device)
    logging.info(f'Class weights: {[round(float(x), 4) for x in weights_classes.cpu().tolist()]}')
    criterion = nn.CrossEntropyLoss(weight=weights_classes)
    optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=1e-8)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    logging.info("Starting training loop...")
    best_val = float('inf')
    best_epoch = 0

    for epoch in range(epochs):
        net.train()
        epoch_loss = 0
        
        with tqdm(total=n_train, desc=f'Epoch {epoch + 1}/{epochs}', unit='img') as pbar:
            for i, batch in enumerate(train_loader):
                imgs = batch['image']
                true_masks = batch['mask']

                imgs, true_masks = augment_batch(imgs, true_masks)

                imgs = imgs.to(device=device, dtype=torch.float32)
                true_masks = true_masks.to(device=device, dtype=torch.long)

                # Forward pass
                masks_pred = net(imgs)
                ce_loss = criterion(masks_pred, true_masks)
                d_loss = multiclass_dice_loss(masks_pred, true_masks)
                # Hybrid objective improves boundary quality and class balance.
                loss = ce_loss + 0.5 * d_loss
                epoch_loss += loss.item()

                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_value_(net.parameters(), 0.1)
                optimizer.step()

                pbar.update(imgs.shape[0])
                pbar.set_postfix(**{'loss (batch)': loss.item()})

        # Validation
        val_score = eval_net(net, val_loader, device)
        scheduler.step(val_score)
        logging.info(f'Validation Loss: {val_score}')
        logging.info(f'Learning rate: {optimizer.param_groups[0]["lr"]}')

        # Save per-epoch checkpoint for recovery/comparison
        epoch_path = os.path.join(dir_checkpoint, f'CP_epoch{epoch + 1}.pth')
        torch.save(net.state_dict(), epoch_path)
        logging.info(f'Checkpoint saved: {epoch_path}')

        if val_score < best_val:
            best_val = val_score
            best_epoch = epoch + 1
            best_path = os.path.join(dir_checkpoint, 'best_model.pth')
            torch.save(net.state_dict(), best_path)
            logging.info(f'Best model updated: {best_path} (epoch {best_epoch}, val {best_val:.6f})')

    # Save canonical latest checkpoint used by frontend prediction
    best_path = os.path.join(dir_checkpoint, 'best_model.pth')
    latest_path = os.path.join(dir_checkpoint, 'latest_model.pth')
    if os.path.exists(best_path):
        state = torch.load(best_path, map_location='cpu')
        torch.save(state, latest_path)
        logging.info(f'Latest model updated from best checkpoint: {latest_path}')
        logging.info(f'Best epoch: {best_epoch}, Best validation loss: {best_val:.6f}')
    else:
        torch.save(net.state_dict(), latest_path)
        logging.info(f'Latest model saved: {latest_path}')

def get_args():
    parser = argparse.ArgumentParser(description='Train UNet')
    parser.add_argument('-e', '--epochs', type=int, default=12)
    parser.add_argument('-b', '--batch-size', type=int, default=1)
    parser.add_argument('-l', '--learning-rate', type=float, default=4e-5)
    parser.add_argument('-s', '--scale', type=float, default=0.5) # Reduced default scale for CPU
    return parser.parse_args()

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    args = get_args()
    
    # Auto-select GPU/CUDA when available, else fallback to CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
        logging.info(f'Using device cuda ({gpu_name})')
    else:
        logging.info('Using device cpu')

    # Initialize Net
    net = UNet(n_channels=3, n_classes=7, bilinear=True)
    net.to(device=device)

    try:
        train_net(net=net,
                  epochs=args.epochs,
                  batch_size=args.batch_size,
                  lr=args.learning_rate,
                  device=device,
                  img_scale=args.scale,
                  val_percent=0.1)
    except KeyboardInterrupt:
        torch.save(net.state_dict(), 'INTERRUPTED.pth')
        sys.exit(0)