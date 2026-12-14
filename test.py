import torch, os
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("Memory (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
print("bf16 supported:", torch.cuda.is_bf16_supported())

for d in ["notebooks", "src", "data", "checkpoints", "results", "report"]:
    os.makedirs(f"donut-corruption/{d}", exist_ok=True)
os.chdir("donut-corruption")