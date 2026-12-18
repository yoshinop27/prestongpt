from prestongpt.data import IGNORE_INDEX
import torch
import transformers 



def load_model(name: str, device: str, dtype: torch.dtype):
    """download the model and load it onto the gpu"""
    model = transformers.AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    # move model to gpu
    model.to(device)
    return model

def lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # shift logits and labels so position i logits correct answer is position i labels
    shifted_logits = logits[:,:-1,:]
    shifted_labels = labels[:,1:]
    vocab_size = len(logits[0][0])
    flattened_logits = shifted_logits.reshape(-1,vocab_size)
    flattened_labels = shifted_labels.reshape(-1)
    # number of data points
    N = len(flattened_labels)
    # find max logits for value shift (avoid overflow)
    m = flattened_logits.max(dim=-1, keepdim=True) # finds max in each "logit vector"
    flattened_logits = flattened_logits - m.values # subtracts each max from each appropriate logit vector
    # exponent then sum for soft max denominators
    log_summed_exp = torch.log(torch.exp(flattened_logits).sum(dim=-1, keepdim=True)).squeeze(-1)
    losses = -(flattened_logits[torch.arange(N), labels] - log_summed_exp)
    return losses.mean()


    

    return total_loss/trained_examples
