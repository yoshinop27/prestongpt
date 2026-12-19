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
    """prepare logits and labels to be compared for loss calculation, ignore entries at invalid positions using bool mask"""
    # shift logits and labels so position i logits correct answer is position i labels
    shifted_logits = logits[:,:-1,:]
    shifted_labels = labels[:,1:]
    vocab_size = logits.size(-1)
    flattened_logits = shifted_logits.reshape(-1,vocab_size)
    flattened_labels = shifted_labels.reshape(-1)
    # create a mask for positions we ignore (prompt)
    mask = flattened_labels != IGNORE_INDEX
    # pull out valid training points
    flattened_labels = flattened_labels[mask]
    flattened_logits = flattened_logits[mask].float()
    # number of data points
    N = len(flattened_labels)
    # check for propmpt only input
    if N == 0:
        return logits.sum() * 0
    # find max logits for value shift (avoid overflow)
    m = flattened_logits.max(dim=-1, keepdim=True) # finds max in each "logit vector"
    flattened_logits = flattened_logits - m.values # subtracts each max from each appropriate logit vector
    # exponent then sum for soft max denominators
    log_summed_exp = torch.log(torch.exp(flattened_logits).sum(dim=-1, keepdim=True)).squeeze(-1)
    # compute loss for each prediction 
    losses = -(flattened_logits[torch.arange(N), flattened_labels] - log_summed_exp)
    return losses.mean()


    

