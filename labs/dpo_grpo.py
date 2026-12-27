# Las dos fórmulas clave del post-entrenamiento moderno, con números | The two key formulas of modern post-training, with numbers
import torch, torch.nn.functional as F

# DPO: log-probabilidades (suma sobre los tokens de cada respuesta) | DPO: log-probabilities (summed over each answer's tokens)
pol_buena, pol_mala = torch.tensor(-12.0), torch.tensor(-15.0)  # modelo que entrenamos | model being trained
ref_buena, ref_mala = torch.tensor(-13.0), torch.tensor(-14.0)  # copia congelada del inicio | frozen copy from the start
beta = 0.1
margen = (pol_buena - ref_buena) - (pol_mala - ref_mala)
loss_dpo = -F.logsigmoid(beta * margen)
print("DPO margin=%.1f  loss=%.4f  (log 2 = %.4f)" % (margen, loss_dpo, torch.log(torch.tensor(2.0))))

# GRPO: 8 respuestas a la misma pregunta, premio 1 si la respuesta final es correcta | GRPO: 8 answers to the same question, reward 1 if the final answer is correct
premios = torch.tensor([1., 0., 0., 1., 0., 0., 0., 1.])
ventaja = (premios - premios.mean()) / (premios.std() + 1e-6)
print("rewards  ", premios.tolist())
print("advantage", [round(a, 2) for a in ventaja.tolist()])
print("all wrong ->", ((torch.zeros(8) - 0) / (torch.zeros(8).std() + 1e-6)).tolist()[:3], "...  (no signal)")
