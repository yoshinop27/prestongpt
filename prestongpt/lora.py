import torch

class LoRALinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        # store the original layer 
        self.base = base
        self.base.requires_grad_(False) # prevent from altering
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass