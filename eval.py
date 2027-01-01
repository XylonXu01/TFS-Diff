"""Evaluate paired TFS-Diff outputs and reference images."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from core import metrics


def paired_outputs(directory):
    references = {p.name[:-7]: p for p in directory.glob("*_hr.png")}
    predictions = {p.name[:-7]: p for p in directory.glob("*_sr.png")}
    if references.keys() != predictions.keys():
        unmatched = sorted(references.keys() ^ predictions.keys())
        raise ValueError(f"Missing reference or fused image for {unmatched}")
    if not references:
        raise ValueError(f"No paired images in {directory}")
    for sample_id in sorted(references):
        yield predictions[sample_id], references[sample_id]


def evaluate(directory):
    scores = []
    for index, (fused_path, reference_path) in enumerate(paired_outputs(directory), start=1):
        with Image.open(fused_path) as image:
            fused_image = np.array(image)
        with Image.open(reference_path) as image:
            reference_image = np.array(image)
        psnr = metrics.calculate_psnr(fused_image, reference_image)
        ssim = metrics.calculate_ssim(fused_image, reference_image)
        scores.append((psnr, ssim))
        if index % 20 == 0:
            print(f"Image {index}, PSNR {psnr:.4f}, SSIM {ssim:.4f}")
    return np.mean(scores, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--path", type=Path, default=Path("."))
    args = parser.parse_args()
    mean_psnr, mean_ssim = evaluate(args.path)
    print(f"# Validation # PSNR: {mean_psnr:.4e}")
    print(f"# Validation # SSIM: {mean_ssim:.4e}")
