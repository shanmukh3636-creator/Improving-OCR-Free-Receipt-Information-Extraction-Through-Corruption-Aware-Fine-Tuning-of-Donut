# %%writefile src/donut_utils.py
import json
import torch
from torch.utils.data import Dataset
from transformers import DonutProcessor, VisionEncoderDecoderModel, VisionEncoderDecoderConfig

MODEL_NAME = "naver-clova-ix/donut-base"
TASK_START = "<s_cord-v2>"
INPUT_SIZE = [1280, 960]      # [height, width]
MAX_LEN = 768


def json2token(obj, tokens):
    """Nested JSON -> tagged string. Collects every tag it creates into the set `tokens`."""
    if isinstance(obj, dict):
        out = ""
        for k in sorted(obj.keys(), reverse=True):
            tokens.add(f"<s_{k}>")
            tokens.add(f"</s_{k}>")
            out += f"<s_{k}>" + json2token(obj[k], tokens) + f"</s_{k}>"
        return out
    if isinstance(obj, list):
        return "<sep/>".join(json2token(i, tokens) for i in obj)
    return str(obj)


def canon(x):
    """Canonical form so that [item] and item compare equal; strips whitespace."""
    if isinstance(x, dict):
        return {k: canon(v) for k, v in x.items()}
    if isinstance(x, list):
        items = [canon(i) for i in x]
        return items[0] if len(items) == 1 else items
    return str(x).strip()


def collect_tokens(*splits):
    tokens = {TASK_START, "<sep/>"}
    for split in splits:
        for gt in split["ground_truth"]:          # column access: does not decode images
            json2token(json.loads(gt)["gt_parse"], tokens)
    return sorted(tokens)


def load_processor_and_model(new_tokens, device="cuda"):
    processor = DonutProcessor.from_pretrained(MODEL_NAME)
    config = VisionEncoderDecoderConfig.from_pretrained(MODEL_NAME)
    config.encoder.image_size = INPUT_SIZE
    config.decoder.max_length = MAX_LEN
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME, config=config)

    processor.tokenizer.add_tokens(new_tokens)
    model.decoder.resize_token_embeddings(len(processor.tokenizer))

    processor.image_processor.size = {"height": INPUT_SIZE[0], "width": INPUT_SIZE[1]}
    processor.image_processor.do_align_long_axis = False

    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.decoder_start_token_id = processor.tokenizer.convert_tokens_to_ids(TASK_START)
    return processor, model.to(device)


class DonutDataset(Dataset):
    def __init__(self, hf_split, processor, augment=None, max_len=MAX_LEN):
        self.ds, self.processor, self.augment, self.max_len = hf_split, processor, augment, max_len

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        ex = self.ds[i]
        image = ex["image"].convert("RGB")
        if self.augment is not None:              # used in Experiment B
            image = self.augment(image)
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)

        parse = json.loads(ex["ground_truth"])["gt_parse"]
        target = json2token(parse, set()) + self.processor.tokenizer.eos_token
        ids = self.processor.tokenizer(
            target, add_special_tokens=False, max_length=self.max_len,
            padding="max_length", truncation=True, return_tensors="pt",
        ).input_ids.squeeze(0)
        labels = ids.clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100   # ignore padding in the loss
        return {"pixel_values": pixel_values, "labels": labels, "gt_parse": parse}