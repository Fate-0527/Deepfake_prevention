"""
Differentiable ArcFace embedding extractor for InstantID protective-perturbation research.

Replaces ONLY the recognition (glintr100.onnx) + alignment stage of InsightFace with a
fully autograd-friendly torch path, so gradients flow from the 512-d ArcFace embedding
back to the source image pixels (required for CW / PGD protective noise).

Design (see plan.md, section 2 in the analysis):
  - Detection / landmarks: stay on InsightFace ONNX. Run ONCE on the clean source to get
    the 5 keypoints -> fixed similarity transform (IDProtector style; EOT can jitter it).
  - Recognition: glintr100.onnx is converted to a torch module via onnx2torch. The
    converted weights are *identical* to the ONNX model (cosine ~= 0.999999), so this is a
    faithful white-box surrogate of the exact model the pipeline uses.
  - Alignment: the cv2 affine warp is replaced by torch.nn.functional.grid_sample driven by
    the fixed transform, keeping the crop differentiable w.r.t. the input image.

Embedding convention matches InsightFace: NOT L2-normalized (raw 512-d), input is the
aligned 112x112 RGB face scaled to [-1, 1] via (x/255 - 0.5)/0.5.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.transform import SimilarityTransform
from onnx2torch import convert

# InsightFace arcface 5-point destination template (112x112 crop).
ARCFACE_DST = np.array(
    [[38.2946, 51.6963],
     [73.5318, 51.5014],
     [56.0252, 71.7366],
     [41.5493, 92.3655],
     [70.7299, 92.2041]],
    dtype=np.float32,
)
CROP_SIZE = 112


def estimate_similarity(kps: np.ndarray) -> np.ndarray:
    """5 source keypoints (pixel coords) -> 2x3 affine M mapping input px -> 112x112 px.

    Identical estimator to insightface.utils.face_align.norm_crop (skimage Similarity).
    """
    tform = SimilarityTransform()
    tform.estimate(np.asarray(kps, dtype=np.float32), ARCFACE_DST)
    return tform.params[:2, :]  # (2, 3)


def _affine_to_grid_theta(M: np.ndarray, in_w: int, in_h: int, out: int = CROP_SIZE) -> torch.Tensor:
    """Convert a cv2/skimage affine (input_px -> output_px) into a grid_sample theta.

    grid_sample needs the *inverse* map (output -> input) in normalized [-1, 1] coords.
    """
    M3 = np.vstack([M, [0, 0, 1]]).astype(np.float64)
    Minv = np.linalg.inv(M3)  # output_px -> input_px

    # normalized(in) = N_in @ pixel(in) ; pixel(out) = N_out_inv @ normalized(out)
    # theta maps normalized_out -> normalized_in = N_in @ Minv @ N_out_inv
    N_in = np.array([[2.0 / (in_w - 1), 0, -1],
                     [0, 2.0 / (in_h - 1), -1],
                     [0, 0, 1]])
    N_out_inv = np.array([[(out - 1) / 2.0, 0, (out - 1) / 2.0],
                          [0, (out - 1) / 2.0, (out - 1) / 2.0],
                          [0, 0, 1]])
    theta = N_in @ Minv @ N_out_inv
    return torch.tensor(theta[:2, :], dtype=torch.float32)


class DifferentiableArcFace(nn.Module):
    def __init__(self, onnx_path: str, device: str = "cuda"):
        super().__init__()
        self.net = convert(onnx_path).to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.device = device

    @torch.no_grad()
    def _theta(self, kps, in_w, in_h):
        M = estimate_similarity(kps)
        return _affine_to_grid_theta(M, in_w, in_h).unsqueeze(0).to(self.device)

    def align(self, image: torch.Tensor, kps: np.ndarray, theta: torch.Tensor | None = None) -> torch.Tensor:
        """image: (1,3,H,W) in [0,255]. kps: 5x2 source keypoints. -> aligned (1,3,112,112)."""
        _, _, h, w = image.shape
        if theta is None:
            theta = self._theta(kps, w, h)
        grid = F.affine_grid(theta, [1, 3, CROP_SIZE, CROP_SIZE], align_corners=False)
        return F.grid_sample(image, grid, mode="bilinear",
                             padding_mode="border", align_corners=False)

    def embed(self, image: torch.Tensor, kps: np.ndarray, theta: torch.Tensor | None = None) -> torch.Tensor:
        """Full differentiable path: source image (1,3,H,W,[0,255]) -> 512-d embedding."""
        aligned = self.align(image, kps, theta)            # (1,3,112,112) in [0,255]
        x = (aligned / 255.0 - 0.5) / 0.5                  # [-1, 1], arcface convention
        return self.net(x).reshape(image.shape[0], -1)

    def embed_whole(self, image: torch.Tensor) -> torch.Tensor:
        """WHOLE-IMAGE embedding: resize the entire image to 112x112 (no face crop/align).
        NOTE: this is NOT what InstantID actually consumes (it uses the aligned face crop),
        so an attack on this embedding is off the pipeline's causal path."""
        x = F.interpolate(image, (CROP_SIZE, CROP_SIZE), mode="bilinear", align_corners=False)
        x = (x / 255.0 - 0.5) / 0.5
        return self.net(x).reshape(image.shape[0], -1)

    forward = embed
