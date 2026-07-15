import torch
import matplotlib.pyplot as plt
import yaml

from modules.RIVA import RIVA
from data.diffusion_amortized_dataset import DiffusionAmortizedDataset
from torch.utils.data import DataLoader

##############################
# CONFIG
##############################

cfg_file = "configs/cfg_diffusion_amortized.yaml"

# choose checkpoint
ckpt = "results/cfg_diffusion_amortized-diffusion_amortized-locx-exp2026-07-10/RUN_/best_val_epoch98_loss-6.4894.pkl"

device = "cuda" if torch.cuda.is_available() else "cpu"


##############################
# LOAD CONFIG
##############################

with open(cfg_file) as f:
    args = yaml.safe_load(f)


##############################
# BUILD MODEL
##############################

model = RIVA(
    args["num_nodes"],
    args["input_dim"],
    args["hid_dim"],
    args["output_dim"],
    args["pred_steps"],
    args["num_heads"],
    args["enc_emb_type"],
    args["enc_num_layers"],
    args["tau"],
    args["dec_num_layers"],
    residual=args["residual"],
    PE=args["PE"],
    prop=args["prop"],
    predictor_type=args["predictor"],
)

model.load_state_dict(torch.load(ckpt, map_location=device))
model.to(device)
model.eval()


##############################
# LOAD DATA
##############################

dataset = DiffusionAmortizedDataset(
    args["data_path"],
    flag="valid",
    input_length=args["input_length"],
    label_length=args["pred_steps"],
)

loader = DataLoader(dataset, batch_size=128, shuffle=False)

x, y, g = next(iter(loader))

x = x.to(device)
x = x.squeeze(-1)
x = x.permute(0, 2, 1)


##############################
# RUN MODEL
##############################

with torch.no_grad():
    output, prob, adj, logits = model(x)


##############################
# HISTOGRAM
##############################

edge_logits = logits[..., 1] - logits[..., 0]

edge_logits = edge_logits.cpu().numpy().flatten()

plt.figure(figsize=(7,5))
plt.hist(edge_logits, bins=100)
plt.xlabel("Edge logit")
plt.ylabel("Count")
plt.title("Distribution of edge logits")
plt.grid(True)
plt.show()

print("mean =", edge_logits.mean())
print("std  =", edge_logits.std())
print("min  =", edge_logits.min())
print("max  =", edge_logits.max())