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

# find all layers wihtin the model that we apply LoRa to qproj, vproj then apply the lora layer
def apply_lora(model, targets=("q_proj", "v_proj"), r=8, alpha=16):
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
        parent = model.get_submodule(parent_name)
        base_layer = model.get_submodule(name) # grab the base layer
        new_layer = LoRALinear(base_layer, r=r, alpha=alpha)
        setattr(parent, name.split('.')[-1], new_layer)

    return model
