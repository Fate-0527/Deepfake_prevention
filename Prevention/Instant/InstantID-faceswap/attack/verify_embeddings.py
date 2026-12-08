import sys
import os
import cv2
import torch
import numpy as np
from PIL import Image

# Add current workspace to path to allow importing attack module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from attack.differentiable_arcface import DifferentiableArcFace

# Import InsightFace from workspace
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../insightface')))
from insightface.app import FaceAnalysis

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 1. Initialize original ONNX FaceAnalysis
    print("Initializing ONNX FaceAnalysis...")
    app = FaceAnalysis(name='antelopev2', root='./', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))
    
    # 2. Initialize PyTorch DifferentiableArcFace
    checkpoint_path = 'checkpoints/glint360k_r100.pth'
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        sys.exit(1)
        
    print(f"Initializing PyTorch DifferentiableArcFace with {checkpoint_path}...")
    pytorch_arcface = DifferentiableArcFace(checkpoint_path, device=device)
    
    # 3. Load test image
    test_image_path = 'examples/yann-lecun_resize.jpg'
    if not os.path.exists(test_image_path):
        # Fallback to check other images
        for alt_path in ['examples/kaifu_resize.png', 'examples/musk_resize.jpeg']:
            if os.path.exists(alt_path):
                test_image_path = alt_path
                break
                
    print(f"Loading test image from: {test_image_path}")
    img_cv2 = cv2.imread(test_image_path)
    if img_cv2 is None:
        print("Error: Could not load test image.")
        sys.exit(1)
        
    # 4. Run ONNX InsightFace (detection, alignment, embedding)
    print("Running ONNX face analysis...")
    faces = app.get(img_cv2)
    if len(faces) == 0:
        print("Error: No face detected in the test image by ONNX.")
        sys.exit(1)
        
    # Get largest face
    face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))[-1]
    
    # Extract ONNX embedding and L2 normalize it just in case
    onnx_emb = face.embedding
    onnx_emb_norm = onnx_emb / np.linalg.norm(onnx_emb)
    
    # Retrieve the computed OpenCV affine matrix used during alignment
    # Note: InsightFace calculates M internally using landmark points (kps)
    # The standard target size is 112x112, template is src_map in insightface
    from insightface.utils import face_align
    kps = face.kps
    M = face_align.estimate_norm(kps, 112)
    
    # 5. Run PyTorch DifferentiableArcFace using the same affine matrix
    # Prepare PyTorch image tensor of shape (1, C, H, W) normalized to [0, 1]
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    img_tensor = img_tensor.to(device)
    
    M_tensor = torch.from_numpy(M).float().to(device)
    
    print("Running PyTorch differentiable ArcFace inference...")
    with torch.no_grad():
        pytorch_emb_tensor = pytorch_arcface.align_and_forward(img_tensor, M_tensor)
        pytorch_emb = pytorch_emb_tensor.squeeze(0).cpu().numpy()
        
    # 6. Compare embeddings
    cosine_sim = np.dot(onnx_emb_norm, pytorch_emb) / (np.linalg.norm(onnx_emb_norm) * np.linalg.norm(pytorch_emb))
    l2_dist = np.linalg.norm(onnx_emb_norm - pytorch_emb)
    
    print("\n" + "="*50)
    print("VERIFICATION RESULTS")
    print("="*50)
    print(f"ONNX Embedding Norm:    {np.linalg.norm(onnx_emb):.6f}")
    print(f"PyTorch Embedding Norm: {np.linalg.norm(pytorch_emb):.6f}")
    print(f"Cosine Similarity:      {cosine_sim:.8f}")
    print(f"L2 Distance:            {l2_dist:.8f}")
    print("="*50)
    
    if cosine_sim > 0.99:
        print("SUCCESS: Embeddings match perfectly (> 0.99 similarity)!")
    elif cosine_sim > 0.95:
        print("WARNING: Embeddings are very close (> 0.95 similarity) but not exact.")
    else:
        print("FAIL: Embeddings do not match. Check model weights, pre-processing, or normalization.")

if __name__ == '__main__':
    main()
