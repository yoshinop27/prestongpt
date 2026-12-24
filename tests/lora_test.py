import torch
from prestongpt.lora import LoRALinear, apply_lora

# HELPER FUNCTIONS FOR SETTING UP TESTS
def setup_model_and_input():
    lora = LoRALinear(torch.nn.Linear(64, 32).to(torch.bfloat16))
    x = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    return lora,x

# fake mistral model with same layer names
class FakeAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(16, 16)
        self.k_proj = torch.nn.Linear(16, 16)
        self.v_proj = torch.nn.Linear(16, 16)

class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([FakeAttention(), FakeAttention()])

# TESTS START HERE

def test_lora_params_are_fp32_and_output_keeps_base_dtype():
    lora,x = setup_model_and_input()

    assert lora.A.dtype == torch.float32
    assert lora.B.dtype == torch.float32
    assert lora(x).dtype == torch.bfloat16

def test_output_equals_base_at_init():
    lora,x = setup_model_and_input()

    assert torch.equal(lora.eval()(x),lora.base(x))

def test_only_A_and_B_are_trainable():
    lora,x = setup_model_and_input()
    trainable_params = set()
    # find all trainable parameters
    for name, param in lora.named_parameters():
        if param.requires_grad:
            trainable_params.add(name)

    assert trainable_params == set(["A","B"])

def test_gradients_reach_only_A_and_B():
    lora,x = setup_model_and_input()
    # get lora output 
    output = lora(x).sum().backward()

    assert lora.base.weight.grad == None
    assert lora.A.grad != None 


def test_apply_lora_wraps_only_targets():
    fake_mistral = FakeModel()
    lora_mistral = apply_lora(fake_mistral)

    assert isinstance(lora_mistral.layers[0].q_proj, LoRALinear)
    assert isinstance(lora_mistral.layers[1].v_proj, LoRALinear)


