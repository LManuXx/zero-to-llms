# LoRA con la librería peft sobre un Llama diminuto creado al azar (sin descargas) | LoRA with the peft library on a tiny randomly initialized Llama (no downloads)
from transformers import LlamaConfig, LlamaForCausalLM
from peft import LoraConfig, get_peft_model

config = LlamaConfig(vocab_size=32000, hidden_size=512, intermediate_size=1408,
                     num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=2)
modelo = LlamaForCausalLM(config)

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
modelo = get_peft_model(modelo, lora)
modelo.print_trainable_parameters()
