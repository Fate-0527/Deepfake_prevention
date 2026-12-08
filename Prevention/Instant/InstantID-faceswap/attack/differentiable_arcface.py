import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add insightface/recognition/arcface_torch to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../insightface/recognition/arcface_torch')))
from backbones.iresnet import iresnet100

def opencv_to_pytorch_affine(M, src_size, dst_size=(112, 112)):
    """
    Convert an OpenCV affine matrix (2x3) to PyTorch affine matrix (2x3)
    using the exact homogeneous matrix transformation equation from DiffSwap.
    
    M: torch.Tensor or numpy.ndarray of shape (B, 2, 3) or (2, 3)
    src_size: tuple (H1, W1) representing input image dimensions
    dst_size: tuple (H2, W2) representing output image dimensions (default: 112x112)
    """
    if not isinstance(M, torch.Tensor):
        M = torch.tensor(M, dtype=torch.float32)
        
    if M.dim() == 2:
        M = M.unsqueeze(0)
        
    B = M.size(0)
    H1, W1 = src_size
    H2, W2 = dst_size
    
    device = M.device
    dtype = M.dtype
    
    # Construct projection matrix A (pixel to normalized coordinates for source image)
    A = torch.tensor([[2.0 / (W1 - 1), 0.0, -1.0],
                      [0.0, 2.0 / (H1 - 1), -1.0],
                      [0.0, 0.0, 1.0]], dtype=dtype, device=device).unsqueeze(0).expand(B, 3, 3)
                      
    # Construct normalized to pixel coordinates matrix for destination image (inverse of B)
    B_init = torch.tensor([[2.0 / (W2 - 1), 0.0, -1.0],
                           [0.0, 2.0 / (H2 - 1), -1.0],
                           [0.0, 0.0, 1.0]], dtype=dtype, device=device)
    B_inv = torch.inverse(B_init).unsqueeze(0).expand(B, 3, 3)
    
    # Construct homogeneous representation of tfm M: shape (B, 3, 3)
    C = torch.tensor([[0.0, 0.0, 1.0]], dtype=dtype, device=device).unsqueeze(0).expand(B, 1, 3)
    ttt = torch.cat([M, C], dim=1)
    
    # Invert the OpenCV forward affine transform to get the backward coordinate lookup
    ttt_inv = torch.inverse(ttt)
    
    # Compute theta = A @ ttt_inv @ B_inv
    theta = torch.bmm(torch.bmm(A, ttt_inv), B_inv)
    
    return theta[:, :2, :]

class DifferentiableArcFace(nn.Module):
    def __init__(self, checkpoint_path, device='cuda'):
        super().__init__()
        self.device = device
        self.model = iresnet100(pretrained=False)
        
        # Load weights
        state_dict = torch.load(checkpoint_path, map_location=device)
        
        # Extract weight dict if nested
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
            
        # Clean prefix names if standard training wrapper prefixes exist
        clean_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.backbone.'):
                clean_state_dict[k[len('module.backbone.'):]] = v
            elif k.startswith('backbone.'):
                clean_state_dict[k[len('backbone.'):]] = v
            elif k.startswith('module.'):
                clean_state_dict[k[len('module.'):]] = v
            else:
                clean_state_dict[k] = v
                
        self.model.load_state_dict(clean_state_dict)
        self.model.to(device)
        self.model.eval()
        
        # Freeze weights
        for p in self.model.parameters():
            p.requires_grad = False
            
    def align_and_forward(self, img_tensor, affine_matrix):
        """
        img_tensor: Tensor of shape (B, C, H, W) normalized to [0, 1]
        affine_matrix: Tensor of shape (B, 2, 3) or (2, 3) representing OpenCV transformation
        """
        B, C, H, W = img_tensor.shape
        
        # Convert OpenCV affine matrix to PyTorch format
        theta = opencv_to_pytorch_affine(affine_matrix, src_size=(H, W), dst_size=(112, 112))
        theta = theta.to(img_tensor.device)
        
        # Perform differentiable warp
        grid = F.affine_grid(theta, [B, C, 112, 112], align_corners=True)
        aligned_img = F.grid_sample(img_tensor, grid, align_corners=True)
        
        # InsightFace glintr100 expects [-1, 1] range normalized inputs: (x / 255.0 - 0.5) / 0.5
        # Since our input img_tensor is in [0, 1], we scale to [-1, 1]
        input_tensor = aligned_img * 2.0 - 1.0
        
        # Run inference to extract face embedding
        embeddings = self.model(input_tensor)
        
        # ArcFace returns normalized embedding vectors
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings
