from prestongpt.data import load_jsonl, encode, collate, IGNORE_INDEX
import torch

class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, path, tokenizer, max_len=None, system_mode="full"):
        # load data into list
        examples = load_jsonl(path)
        # encode each messages list within each dict in examples
        self.encoded_examples = [encode(tokenizer, example['messages'], max_len, system_mode) for example in examples]
        # remove examples which have no trainable input
        valid_rows = []
        dropped = 0
        for row in self.encoded_examples:
            labels = row['labels']
            # check if all ignore index
            valid = any(l != IGNORE_INDEX for l in labels)
            if valid:
                valid_rows.append(row)
            else:
                dropped += 1
        self.encoded_examples = valid_rows
        self.n_dropped = dropped

    def __len__(self) -> int:
        return len(self.encoded_examples)
    
    def __getitem__(self, i) -> dict:
        return self.encoded_examples[i]