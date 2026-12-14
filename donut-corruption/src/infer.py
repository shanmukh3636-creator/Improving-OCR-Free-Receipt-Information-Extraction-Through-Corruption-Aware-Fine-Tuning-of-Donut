import re, torch
from donut_utils import TASK_START, MAX_LEN

@torch.no_grad()
def predict(model, processor, pixel_values, batch_size=16, max_length=MAX_LEN):
    """pixel_values: CPU tensor (N, 3, H, W). Returns (list of parsed dicts, list of raw strings)."""
    model.eval()
    tok = processor.tokenizer
    start_id = tok.convert_tokens_to_ids(TASK_START)
    preds, raws = [], []
    for i in range(0, len(pixel_values), batch_size):
        x = pixel_values[i:i + batch_size].to(model.device)
        prompt = torch.full((x.shape[0], 1), start_id, dtype=torch.long, device=model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                pixel_values=x, decoder_input_ids=prompt, max_length=max_length,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                use_cache=True, num_beams=1, bad_words_ids=[[tok.unk_token_id]],
                return_dict_in_generate=True,
            )
        for seq in tok.batch_decode(out.sequences, skip_special_tokens=False):
            seq = seq.replace(tok.eos_token, "").replace(tok.pad_token, "")
            seq = re.sub(r"<.*?>", "", seq, count=1).strip()     # drop the task start token
            raws.append(seq)
            try:
                preds.append(processor.token2json(seq))
            except Exception:
                preds.append({})
    return preds, raws
