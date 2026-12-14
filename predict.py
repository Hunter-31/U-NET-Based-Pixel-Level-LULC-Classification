import argparse
import logging
import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from unet import UNet
from utils.dataset import BasicDataset

def infer_probs(net, img_tensor, use_tta=True):
    probs_sum = None
    transforms = [None]
    if use_tta:
        transforms.extend(['hflip', 'vflip'])

    with torch.no_grad():
        for tfm in transforms:
            x = img_tensor
            if tfm == 'hflip':
                x = torch.flip(x, dims=[3])
            elif tfm == 'vflip':
                x = torch.flip(x, dims=[2])

            logits = net(x)
            probs = F.softmax(logits, dim=1) if net.n_classes > 1 else torch.sigmoid(logits)

            if tfm == 'hflip':
                probs = torch.flip(probs, dims=[3])
            elif tfm == 'vflip':
                probs = torch.flip(probs, dims=[2])

            probs_sum = probs if probs_sum is None else probs_sum + probs

    return probs_sum / len(transforms)

def predict_img(net, full_img, device, scale_factor=1, out_threshold=0.5, use_tta=True):
    net.eval()
    img = torch.from_numpy(BasicDataset.preprocess(full_img, scale_factor))
    img = img.unsqueeze(0)
    img = img.to(device=device, dtype=torch.float32)

    probs = infer_probs(net, img, use_tta=use_tta).squeeze(0)
    conf_map = torch.max(probs, dim=0).values
    height, width = probs.shape[1], probs.shape[2]

    mapping = {0: (0, 255, 255), 1: (255, 255, 0), 2: (255, 0, 255),
               3: (0, 255, 0), 4: (0, 0, 255), 5: (255, 255, 255), 6: (0, 0, 0)}
    
    class_idx = torch.argmax(probs, dim=0)
    image = torch.zeros(height, width, 3, dtype=torch.uint8)

    for k in mapping:
        idx = (class_idx == torch.tensor(k, dtype=torch.uint8))
        image[idx] = torch.tensor(mapping[k], dtype=torch.uint8)
             
    image = image.cpu().numpy()
    mean_conf = float(conf_map.mean().item()) * 100.0
    return image, class_idx, round(mean_conf, 2)

def preprocess_mask(pil_img, scale):
    w, h = pil_img.size
    newW, newH = int(scale * w), int(scale * h)
    pil_img = pil_img.resize((newW, newH))
    img_nd = np.array(pil_img)
    if len(img_nd.shape) == 2:
        img_nd = np.expand_dims(img_nd, axis=2)
    return img_nd.transpose((2, 0, 1))

def RGB_2_class_idx(mask_to_be_converted):
    # Ensure we are working with a numpy array to avoid the copy/dtype warning
    temp = np.array(mask_to_be_converted, copy=True)
    temp = np.where(temp >= 128, 255, 0)
    class_mask = torch.from_numpy(temp).to(torch.uint8)
    
    # Get dimensions: [Batch, Channel, Height, Width]
    img_no, channels, h, w = class_mask.shape
    mask_out = torch.zeros((img_no, h, w), dtype=torch.long)

    mapping = {
        0: (0, 255, 255),   # urban_land
        1: (255, 255, 0),   # agriculture
        2: (255, 0, 255),   # rangeland
        3: (0, 255, 0),     # forest_land
        4: (0, 0, 255),     # water
        5: (255, 255, 255), # barren_land
        6: (0, 0, 0)        # unknown
    }

    for j in range(img_no):
        for class_idx, color in mapping.items():
            # Create a mask where all 3 channels match the target color
            # color_tensor shape becomes [3, 1, 1] to broadcast across [3, H, W]
            color_tensor = torch.tensor(color, dtype=torch.uint8).view(3, 1, 1)
            # Check equality across the channel dimension (dim=0)
            match = (class_mask[j] == color_tensor).all(dim=0)
            mask_out[j][match] = class_idx
    
    return mask_out

def compute_iou(predicted, actual, num_classes):
    iou = np.zeros((num_classes - 1), dtype=float)
    for k in range(num_classes - 1):
        a = (predicted == k).int()
        b = (actual == k).int()
        intersection = torch.sum(a * b)
        union = torch.sum(((a + b) > 0).int())
        if union > 0:
            iou[k] = intersection / union
    return np.mean(iou)

def get_args():
    parser = argparse.ArgumentParser(description='Predict masks from input images')
    parser.add_argument('--model', '-m', default='checkpoints/CP_epoch30.pth', help="Model file path")
    parser.add_argument('--input', '-i', metavar='INPUT', nargs='+', help='Input image filenames', required=True)
    parser.add_argument('--output', '-o', metavar='OUTPUT', nargs='+', help='Output directory')
    parser.add_argument('--viz', '-v', action='store_true', help="Save visual results", default=False)
    parser.add_argument('--scale', '-s', type=float, help="Scale factor", default=1)
    parser.add_argument('--mask-threshold', '-t', type=float, default=0.5)
    parser.add_argument('--skip-metrics', action='store_true', help='Skip IoU metric computation', default=False)
    parser.add_argument('--stats-output', default=None, help='Optional JSON file to save class percentages')
    parser.add_argument('--tta', action='store_true', help='Use flip-based test-time augmentation', default=True)
    return parser.parse_args()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    args = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    # Load Model
    net = UNet(n_channels=3, n_classes=7)
    net.to(device=device)
    net.load_state_dict(torch.load(args.model, map_location=device))
    logging.info(f"Model loaded from {args.model}")

    # Load Ground Truth Masks for IoU (optional)
    gt_list = []
    mask_files = []
    if not args.skip_metrics:
        dir_mask = 'data/test_mask_subset/'
        for fn in args.input:
            name = os.path.splitext(os.path.basename(fn))[0]
            matches = glob.glob(os.path.join(dir_mask, f"m{name}.*"))
            if not matches:
                raise FileNotFoundError(f"No mask found for {fn} (looked for m{name}.*)")
            mask_files.append(matches[0])
            gt_list.append(preprocess_mask(Image.open(matches[0]), 1))
    
    seg_results = []
    per_image_stats = []

    for fn in args.input:
        logging.info(f"Predicting {fn}...")
        img = Image.open(fn)
        name = os.path.basename(fn).split('.')[0]
        
        seg, class_idx, mean_conf = predict_img(net, img, device, args.scale, args.mask_threshold, args.tta)
        seg_results.append(class_idx.unsqueeze(0))

        # Raw class distribution directly from model prediction (more reliable than color matching).
        counts = torch.bincount(class_idx.flatten().cpu(), minlength=7).numpy()
        total = counts.sum() if counts.sum() > 0 else 1
        per_image_stats.append({
            "input": fn,
            "percentages": {
                "urban_land": round(float(counts[0]) * 100.0 / float(total), 2),
                "agriculture": round(float(counts[1]) * 100.0 / float(total), 2),
                "rangeland": round(float(counts[2]) * 100.0 / float(total), 2),
                "forest_land": round(float(counts[3]) * 100.0 / float(total), 2),
                "water": round(float(counts[4]) * 100.0 / float(total), 2),
                "barren_land": round(float(counts[5]) * 100.0 / float(total), 2),
                "unknown": round(float(counts[6]) * 100.0 / float(total), 2),
            },
            "mean_confidence": mean_conf
        })

        if args.viz:
            out_dir = args.output[0] if args.output else "./"
            res_img = Image.fromarray(seg)
            # Save as PNG to preserve exact class colors (important for analysis).
            res_img.save(os.path.join(out_dir, f"pred_{name}.png"))

    if args.stats_output:
        import json
        with open(args.stats_output, "w", encoding="utf-8") as f:
            json.dump(per_image_stats, f)

    # Final Metric Calculation (per image, per class)
    if gt_list:
        gt_tensor = torch.from_numpy(np.array(gt_list))
        gt_indices = RGB_2_class_idx(gt_tensor).cpu()
        pred_indices = torch.cat(seg_results, dim=0).cpu()

        if pred_indices.shape[-2:] != gt_indices.shape[-2:]:
            pred_indices = F.interpolate(
                pred_indices.unsqueeze(1).float(),
                size=gt_indices.shape[-2:],
                mode='nearest'
            ).squeeze(1).long()

        class_names = ["urban", "agri", "range", "forest", "water", "barren"]
        min_len = min(len(pred_indices), len(gt_indices))
        all_miou = []
        for i in range(min_len):
            vals = []
            for k in range(6):
                a = (pred_indices[i] == k)
                b = (gt_indices[i] == k)
                union = (a | b).sum().item()
                vals.append((a & b).sum().item() / union if union > 0 else np.nan)
            miou = np.nanmean(vals)
            all_miou.append(miou)
            per_class = ", ".join(f"{n}={v:.3f}" for n, v in zip(class_names, vals))
            print(f"{os.path.basename(args.input[i])} vs {os.path.basename(mask_files[i])}: mIoU={miou:.4f} | {per_class}")
        print(f"\n>>> Average mIoU over {min_len} images: {np.nanmean(all_miou):.4f}")