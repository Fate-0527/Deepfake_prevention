import sys
import os
import cv2
import torch
import numpy as np
import torch.nn.functional as F

# Add current workspace to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from attack.differentiable_arcface import opencv_to_pytorch_affine

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../insightface')))
from insightface.app import FaceAnalysis
from insightface.utils import face_align

def main():
    # 1. Detect and get affine matrix M
    app = FaceAnalysis(name='antelopev2', root='./', providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    
    img_cv2 = cv2.imread('examples/yann-lecun_resize.jpg')
    faces = app.get(img_cv2)
    face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))[-1]
    
    # OpenCV align
    aimg_cv2 = face_align.norm_crop(img_cv2, landmark=face.kps, image_size=112)
    cv2.imwrite('opencv_aligned.jpg', aimg_cv2)
    print("Saved opencv_aligned.jpg")
    
    # 2. PyTorch align
    M = face_align.estimate_norm(face.kps, 112)
    
    # Prepare PyTorch image tensor [B, C, H, W] in BGR to match OpenCV output for easy comparison
    img_tensor = torch.from_numpy(img_cv2).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    
    H, W = img_cv2.shape[:2]
    theta = opencv_to_pytorch_affine(M, src_size=(H, W), dst_size=(112, 112))
    
    grid = F.affine_grid(theta, [1, 3, 112, 112], align_corners=True)
    aligned_tensor = F.grid_sample(img_tensor, grid, align_corners=True)
    
    aimg_pytorch = (aligned_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    cv2.imwrite('pytorch_aligned.jpg', aimg_pytorch)
    print("Saved pytorch_aligned.jpg")
    
    # Compare raw pixel difference
    diff = np.abs(aimg_cv2.astype(float) - aimg_pytorch.astype(float))
    print(f"Mean absolute pixel difference: {diff.mean():.4f}")
    print(f"Max absolute pixel difference: {diff.max():.4f}")

if __name__ == '__main__':
    main()
