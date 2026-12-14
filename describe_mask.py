import argparse
import json
import numpy as np
from PIL import Image


CLASS_MAPPING = {
    "urban_land": (0, 255, 255),
    "agriculture": (255, 255, 0),
    "rangeland": (255, 0, 255),
    "forest_land": (0, 255, 0),
    "water": (0, 0, 255),
    "barren_land": (255, 255, 255),
    "unknown": (0, 0, 0),
}


def class_percentages(mask):
    # Robustly map each pixel to nearest palette color.
    # This handles slight color shifts from image encoding.
    class_names = list(CLASS_MAPPING.keys())
    palette = np.array([CLASS_MAPPING[name] for name in class_names], dtype=np.int16)  # [C, 3]
    px = mask.astype(np.int16).reshape(-1, 3)  # [N, 3]
    dists = np.sum((px[:, None, :] - palette[None, :, :]) ** 2, axis=2)  # [N, C]
    nearest = np.argmin(dists, axis=1)

    total = float(px.shape[0])
    stats = {}
    for idx, name in enumerate(class_names):
        stats[name] = round(float((nearest == idx).sum()) / total * 100.0, 2)
    return stats


def build_use_cases(stats):
    use_cases = []
    if stats["urban_land"] > 15:
        use_cases.append("Urban planning and city expansion monitoring")
        use_cases.append("Infrastructure mapping for roads and utilities")
    if stats["agriculture"] > 15:
        use_cases.append("Crop area estimation and seasonal agricultural monitoring")
    if stats["water"] > 8:
        use_cases.append("Water-body tracking, flood-risk screening, and reservoir monitoring")
    if stats["forest_land"] > 10:
        use_cases.append("Forest conservation and deforestation change analysis")
    if stats["barren_land"] > 10:
        use_cases.append("Soil degradation assessment and land restoration planning")
    if stats["rangeland"] > 10:
        use_cases.append("Grazing-land management and ecosystem condition checks")
    if not use_cases:
        use_cases.append("Baseline land-cover inventory and temporal change comparison")
    return use_cases


def main():
    parser = argparse.ArgumentParser(description="Describe predicted land-cover mask")
    parser.add_argument("--mask", required=True, help="Path to predicted mask image")
    args = parser.parse_args()

    img = Image.open(args.mask).convert("RGB")
    arr = np.array(img, dtype=np.uint8)

    stats = class_percentages(arr)

    dominant = sorted(stats.items(), key=lambda x: x[1], reverse=True)[:3]
    dominant_text = ", ".join([f"{name} ({pct}%)" for name, pct in dominant])

    overview = (
        "Predicted scene is mainly "
        + dominant_text
        + ". Percentages are based on pixel-level segmentation classes."
    )

    result = {
        "percentages": stats,
        "overview": overview,
        "use_cases": build_use_cases(stats),
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
