import random, sys, time
sys.path.insert(0, "src")
import gradio as gr
from transformers import DonutProcessor, VisionEncoderDecoderModel
from corruptions import to_model_res, LEVELS, FUNCS, TYPES
from infer import predict


def load(name):
    p = f"checkpoints/{name}/best"
    return DonutProcessor.from_pretrained(p), VisionEncoderDecoderModel.from_pretrained(p).to("cuda").eval()


MODELS = {n: load(n) for n in ("modelA", "modelB")}


def damage(img, kind, severity, seed):
    img = to_model_res(img)                       # same shrink step as the experiments
    if kind == "none" or severity <= 0:
        return img
    lo, hi = LEVELS[kind]["mild"][0], LEVELS[kind]["severe"][1]
    v = lo + severity * (hi - lo)
    if kind == "blur":
        v = int(round(v))
    return FUNCS[kind](img, v, random.Random(int(seed)))


def run(image, kind, severity, seed):
    if image is None:
        return None, {}, {}, "Upload a receipt first."
    img = damage(image.convert("RGB"), kind, severity, seed)
    outs, times = {}, {}
    for name, (proc, model) in MODELS.items():
        pv = proc(img, return_tensors="pt").pixel_values
        t = time.time()
        preds, _ = predict(model, proc, pv, batch_size=1)
        outs[name], times[name] = preds[0], time.time() - t
    note = f"A: {times['modelA']:.1f}s | B: {times['modelB']:.1f}s"
    return img, outs["modelA"], outs["modelB"], note


with gr.Blocks(title="Corruption-aware Donut") as demo:
    gr.Markdown("## Receipt parsing: Model A (clean-trained) vs Model B (corruption-aware)")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Receipt")
            kind = gr.Dropdown(["none"] + TYPES, value="none", label="Corruption")
            sev = gr.Slider(0, 1, value=0.5, step=0.05, label="Severity (1.0 = strongest used in the test sets)")
            seed = gr.Number(value=0, precision=0, label="Seed")
            btn = gr.Button("Parse", variant="primary")
        with gr.Column():
            shown = gr.Image(label="Image the models actually see")
            note = gr.Textbox(label="Inference time", interactive=False)
    with gr.Row():
        outA = gr.JSON(label="Model A (clean-trained)")
        outB = gr.JSON(label="Model B (corruption-aware)")
    btn.click(run, [inp, kind, sev, seed], [shown, outA, outB, note])
    gr.Examples([["data/test_clean/003.png"], ["data/test_clean/010.png"],
                 ["data/test_corrupted/noise_severe/023.png"]], inputs=[inp])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
