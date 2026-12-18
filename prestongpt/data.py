import json
import torch

IGNORE_INDEX = -100

# files of json objects {system: ..., prompt: ..., assistant: ...} -> load into a list of json objects
def load_jsonl(path) -> list[dict]:
    """Read a .jsonl file and turn each line into a json object then add to an array"""
    deserialized = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            deserialized.append(json.loads(line))
    return deserialized


def system_text(content: str, mode: str) -> str:
    """determine how much of the content to return - use this to save memory by reducing the prompt"""
    match mode:
        case "full": 
            return content
        case "short":
            return content.split('\n\n')[0]
        case "none":
            return ""
        case _:
            raise ValueError("system mode must be full, short, or none")

# {sys, prompt, ass} -> {sys+prompt, ass}
def to_mistral_messages(messages: list[dict], system_mode: str = "full") -> list[dict]:
    """Return a new list with the system content removed and added to the user message"""
    new_messages = []
    system_con = ""
    user_con = ""
    assistant_con = ""
    # extract content for each user
    for message in messages:
        match message["role"]:
            case "system":
                system_con = message["content"]
            case "user":
                user_con = message["content"]
            case "assistant":
                assistant_con = message["content"]
    # rebuild the dictionary
    # trim the system content based on the setting
    system_con = system_text(system_con, system_mode)
    # prepend system content
    if system_con:
        user_con = system_con + '\n\n' + user_con
    new_messages.append({"role": "user", "content": user_con})
    if assistant_con:
        new_messages.append({"role": "assistant", "content": assistant_con})
    return new_messages

def encode(tokenizer, messages: list[dict], max_len: int | None = None, system_mode: str = "full") -> dict:
    """ tokenize prompt and responses and truncate if input is too long, generate labels"""
    # convert messages to mistral
    msgs = to_mistral_messages(messages, system_mode)
    prompt_text = msgs[:-1]
    # tokenize the prompt and response ids
    prompt_ids = tokenizer.apply_chat_template(prompt_text, add_special_tokens=False, return_dict=False) # receive dictionaries with {role:, content:}
    full_ids = tokenizer.apply_chat_template(msgs, add_special_tokens=False, return_dict=False)
    # tokenzier responds with list of tokesn
    resp_ids = full_ids[len(prompt_ids):]
    prompt_len = len(prompt_ids)
    # ensure that promtp_ids are correct
    if full_ids[:prompt_len] != prompt_ids:
        raise ValueError("prompt tokens are not a valid prefix of full tokens")
    # create labels array w/ -100 for prompt positions
    labels = ([IGNORE_INDEX] * prompt_len) + resp_ids
    # get full length and truncate if needed
    truncated = False
    full_len = len(labels)
    if max_len and full_len > max_len:
        truncated = True
        full_ids = full_ids[:max_len]
        labels = labels[:max_len]
    
    return {
        'input_ids': full_ids,
        'prompt_len': prompt_len,
        'labels': labels,
        'full_len': full_len,
        'truncated': truncated
    }

def collate(batch: list[dict], pad_id: int) -> dict:
    """pad all inputs that are shorter than the max length in this batch"""
    longest = 0
    # find longest input in batch
    for entry in batch:
        input_len = len(entry['input_ids'])
        longest = max(longest, input_len)
    # pad all entries which are shorter than the longest 
    input_id_batch = []
    label_batch = []
    attention_mask = []
    for entry in batch:
        # extract input_ids and labels from dictionary
        input_ids = entry['input_ids']
        labels = entry['labels']
        input_len = len(input_ids)
        # calcuate pad lenght
        pad_len = longest - input_len
        # add padding
        input_ids = input_ids + ([pad_id] * pad_len)
        labels = labels + ([IGNORE_INDEX] * pad_len)
        # add to batch
        input_id_batch.append(input_ids)
        label_batch.append(labels)
        # create attention mask
        attention = [1] * input_len + [0] * pad_len
        attention_mask.append(attention)
        # return model input in batches
    return {
            'input_ids': torch.tensor(input_id_batch),
            'labels': torch.tensor(label_batch),
            'attention_mask': torch.tensor(attention_mask)
            }

