"""
TruFor_Second inference wrapper.

Currently identical to TruFor for demonstration/testing.
Replace load_trufor_second_model() + run_trufor_second_inference() later
to support a new/different model.
"""

import os
from glob import glob
import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from src.config import _C as config, update_config
from src.data_core import myDataset

_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def _collect_images(input_path: str):
    if "*" in input_path:
        imgs = glob(input_path, recursive=True)
    elif os.path.isfile(input_path):
        imgs = [input_path]
    elif os.path.isdir(input_path):
        imgs = glob(os.path.join(input_path, "**", "*"), recursive=True)
    else:
        raise ValueError(f"Input path not found: {input_path}")
    return [p for p in imgs if os.path.splitext(p)[1].lower() in _IMG_EXT and os.path.isfile(p)]

def _find_weight_file(default_dir: str) -> str:
    if os.path.isfile(default_dir):
        return default_dir
    if os.path.isdir(default_dir):
        cands = []
        for ext in (".pth", ".pt"):
            cands.extend(glob(os.path.join(default_dir, f"*{ext}")))
        if cands:
            return cands[0]
    raise FileNotFoundError(f"No TruFor_Second weight file found in {default_dir}")

def load_trufor_second_model(weight_path: str, device: str = "cpu"):

    # ✅ Load the YAML into the config object
    config.defrost()
    config.merge_from_file(os.path.join(os.path.dirname(__file__), '../src/trufor.yaml'))
    config.freeze()
    
    wp = _find_weight_file(weight_path)
    print(f"[TruFor_Second] Loading weights: {wp}")

    checkpoint = torch.load(wp, map_location=torch.device(device))
    if config.MODEL.NAME == "detconfcmx":
        from src.models.cmx.builder_np_conf import myEncoderDecoder as ConfCmx
        model = ConfCmx(cfg=config)
    else:
        raise NotImplementedError("Unsupported TruFor_Second model name in config.")

    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device).eval()
    return model

def run_trufor_second_inference(
    model: torch.nn.Module,
    input_path: str,
    artifact_root: str,
    device: str = "cpu",
    mask_threshold: float = 0.5,
    save_np: bool = True,
):
    model_name = "TruFor_Second"
    out_npz_dir = os.path.join(artifact_root, f"{model_name}_output")
    mask_dir = os.path.join(artifact_root, f"{model_name}_mask")
    os.makedirs(out_npz_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    imgs = _collect_images(input_path)
    dataset = myDataset(list_img=imgs)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1)

    scores = []
    processed = 0

    from PIL import Image
    np.set_printoptions(formatter={"float": "{: 7.3f}".format})

    with torch.no_grad():
        for rgb, path_list in tqdm(loader, desc=f"{model_name} inference", disable=False):
            img_path = path_list[0]
            fname = os.path.basename(img_path)
            rgb = rgb.to(device)
            pred, conf, det, npp = model(rgb)

            pred_map = torch.squeeze(pred, 0)
            pred_map = F.softmax(pred_map, dim=0)[1].cpu().numpy()

            det_sig = None
            if det is not None:
                det_sig = float(torch.sigmoid(det).item())

            conf_np = None
            if conf is not None:
                conf_np = torch.sigmoid(torch.squeeze(conf, 0)[0]).cpu().numpy()

            if save_np and npp is not None:
                npp_np = torch.squeeze(npp, 0)[0].cpu().numpy()
            else:
                npp_np = None

            npz_path = os.path.join(out_npz_dir, fname + ".npz")
            np_dict = {
                "map": pred_map,
                "imgsize": tuple(rgb.shape[2:]),
            }
            if det_sig is not None:
                np_dict["score"] = det_sig
            if conf_np is not None:
                np_dict["conf"] = conf_np
            if npp_np is not None:
                np_dict["np++"] = npp_np

            np.savez(npz_path, **np_dict)

            mask_bin = (pred_map >= mask_threshold).astype(np.uint8) * 255
            Image.fromarray(mask_bin).save(os.path.join(mask_dir, fname + ".png"))

            img_score = det_sig if det_sig is not None else float(np.mean(pred_map))
            scores.append({"image": fname, "score": img_score})
            processed += 1

    import pandas as pd
    csv_path = os.path.join(artifact_root, f"{model_name}_scores.csv")
    pd.DataFrame(scores).to_csv(csv_path, index=False)

    metrics = {
        "num_images": len(imgs),
        "num_processed": processed,
        "mean_score": float(np.mean([s["score"] for s in scores])) if scores else 0.0,
    }
    return metrics, artifact_root
