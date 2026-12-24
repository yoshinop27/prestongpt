import torch
import math

class LoRALinear(torch.nn.Module):
    # intialize the lora linear class
    def __init__(self, base: torch.nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.05):
        super().__init__()
        # store the original layer 
        self.base = base
        self.base.requires_grad_(False) # prevent from altering
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        # fill empty A tensor
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, dtype=self.A.dtype, device=base.weight.device))
        self.scale = alpha / r # how strong the correction is
        self.dropout = torch.nn.Dropout(dropout)

    # computing a forward pass through our lora layer
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        org = self.base(x)
        # convert input to fp32 so we can multiply with A/B
        x = x.to(self.A.dtype)
        # apply dropout
        x = self.dropout(x)
        h = x @ self.A.T
        output = h @ self.B.T 
        output *= self.scale
        output = output.to(org.dtype) # convert back to bf16 for adding w/ original output
        return org + output

# find all layers wihtin the model that we apply LoRa to qproj, vproj then apply the lora layer
def apply_lora(model, targets=("q_proj", "v_proj"), r=8, alpha=16, dropout=0.05):
    model.requires_grad_(False)
    names = []
    # get all modules in this mistral model
    for name, module in model.named_modules():
        # check if module is a linear layer and name is one of our target pieces then add to list for later traversal
        if isinstance(module, torch.nn.Linear) and name.split(".")[-1] in targets:
            parent_name = '.'.join(name.split('.')[:-1])
            # append to list of layer names to replace w/ parent
            names.append((name, parent_name))
    # loop through colleceted layers to replace and replace
    for name, p_name in names:
        parent = model.get_submodule(p_name)
        base_layer = model.get_submodule(name) # grab the base layer
        new_layer = LoRALinear(base_layer, r=r, alpha=alpha, dropout=dropout)
        setattr(parent, name.split('.')[-1], new_layer)
    return model
