import torch

class LoRALinear(torch.nn.Module):
    # intialize the lora linear class
    def __init__(self, base: torch.nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        # store the original layer 
        self.base = base
        self.base.requires_grad_(False) # prevent from altering
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features, dtype=base.weight.dtype, device=base.weight.device) * 0.01)
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, dtype=base.weight.dtype, device=base.weight.device))
        self.scale = alpha / r # how strong the correction is

    # computing a forward pass through our lora layer
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        org = self.base(x)
        h = x @ self.A.T
        output = h @ self.B.T 
        return org + output * self.scale

def apply_lora(model, targets=("q_proj", "v_proj"), r=8, alpha=16):
    model.requires_grad_(False)
    # get all modules in this mistral model
    for name, module in model.named_modules():
        # check if module is a linear layer and name is one of our target pieces
        if isinstance(module, torch.nn.Linear) and name.split(".")[-1] in targets:
            print(name)
    return model
