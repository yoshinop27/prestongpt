from functools import partial
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from prestongpt.dataset import SFTDataset
from prestongpt.data import collate
from prestongpt.model import load_model, lm_loss
import torch

# Constants 
MODEL_NAME="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5" # small model for sanity tests
TOKENIZER_NAME="mistralai/Mistral-7B-Instruct-v0.3" # mistral tokenizer
DATA_PATH="data/processed/sft_train.jsonl"
DEVICE="cpu"
DTYPE=torch.float32

# model tokenier
tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
# build the dataset
ds = SFTDataset(DATA_PATH, tok, max_len=3072)
# put the dataset into a loader so we can load in batches
loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=partial(collate,pad_id=tok.eos_token_id)) # use partial to call collate with eos token 
batch = next(iter(loader))
# load model
model = load_model(MODEL_NAME, DEVICE, DTYPE)
batch = {k: v.to(DEVICE) for k, v in batch.items()}
# forward pass through model on batch
with torch.no_grad():
    out = model(**batch)
print(out.logits.shape)
print(out.loss.item())
mine = lm_loss(out.logits, batch['labels'])
print(out.loss.item(), mine.item())
print(abs(out.loss.item()-mine.item()))