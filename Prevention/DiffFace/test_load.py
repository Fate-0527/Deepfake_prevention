import torch

try:
    checkpoint = torch.load('./checkpoints/Arcface.tar', map_location='cpu')
    print("Loaded successfully without patch!")
except Exception as e:
    print(f"Failed to load without patch: {e}")

import torch.optim
original_setstate = torch.optim.SGD.__setstate__

def patched_setstate(self, state):
    if not hasattr(self, 'defaults'):
        self.defaults = {}
    original_setstate(self, state)

torch.optim.SGD.__setstate__ = patched_setstate

try:
    checkpoint = torch.load('./checkpoints/Arcface.tar', map_location='cpu')
    print("Loaded successfully WITH patch!")
except Exception as e:
    print(f"Failed to load WITH patch: {e}")
