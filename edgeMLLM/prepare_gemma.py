from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Download the model
model_name = "google/gemma-3n-e2b-it"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="cpu"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# # Save locally for conversion
model.save_pretrained("./gemma3n-e2b-local")
tokenizer.save_pretrained("./gemma3n-e2b-local")
print("Model and tokenizer saved locally")

#