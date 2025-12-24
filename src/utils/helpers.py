import numpy as np
import torch

def extract_corrosion_area(result):
    """
    Ekstraksi area korosi dari YOLO segmentation.
    Aman untuk semua versi Ultralytics 8.x dan Docker CPU.
    """
    try:
        masks = result.masks

        if masks is None or masks.data is None:
            return 0.0

        mask_tensor = masks.data  # (N, H, W)

        if not isinstance(mask_tensor, torch.Tensor) or mask_tensor.numel() == 0:
            return 0.0

        mask_np = mask_tensor.cpu().numpy()

        combined_mask = np.any(mask_np > 0.5, axis=0).astype(np.uint8)

        total_pixels = combined_mask.size
        corroded_pixels = combined_mask.sum()

        if total_pixels == 0:
            return 0.0

        return float((corroded_pixels / total_pixels) * 100.0)

    except Exception as e:
        print("Mask extraction error:", e)
        return 0.0