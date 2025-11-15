from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = r"./MODELS/llama3-8b"  # <-- folder path

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,         # use fp16 if you have GPU
    device_map="auto"                  # automatically place on GPU / CPU
)

prompt = "Explain the Schelling segregation model in simple terms."

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=200)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
