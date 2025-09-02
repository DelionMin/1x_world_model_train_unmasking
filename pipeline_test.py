# OVERFITTING THE FIRST BATCH TO CHECK STABILITY OF THE MODEL




import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from data import RawTokenDataset, get_maskgit_collator
from genie.st_mask_git import GenieConfig, STMaskGIT

train_data_dir = "data/train_v2.0"
window_size = 17
stride = 15
filter_overlaps = True
action_tokenization_mode = "sampling"

train_dataset = RawTokenDataset(
    train_data_dir,
    window_size=window_size,
    stride=stride,
    filter_overlaps=filter_overlaps,
    split="train",
    action_tokenization_mode=action_tokenization_mode
)

genie_config = "genie/configs/magvit_n32_h8_d256.json"
config = GenieConfig.from_pretrained(genie_config)
collate_fn = get_maskgit_collator(config)

train_dataloader = DataLoader(
    train_dataset,
    shuffle=True,
    collate_fn=collate_fn,
    batch_size=4,
    num_workers=4,
    pin_memory=True,
)

# === Grab one batch ===
batch = next(iter(train_dataloader))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Move ALL tensors in the batch to device
batch = {k: v.to(device) for k, v in batch.items()}

# === Model ===
model = STMaskGIT(config).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# === Train on one batch for 200 steps ===
for step in range(200):
    optimizer.zero_grad()

    # Forward pass (recompute each step!)
    outputs = model(**batch)
    B, C, T, H, W = outputs.logits.shape

    # ====================================== < LOGIT COMPARATION ISSUE > ======================================
    # < MIN > THIS CODE EXISTS TO TEST THIS PART


    # logits: [B, C, T, H, W]
    logits = outputs.logits[:, :, :-1, :, :]                 # [B, C, T-1, H, W]
    logits = logits.permute(0, 2, 3, 4, 1).reshape(B, -1, C) # [B, (T-1)*H*W, C]

    # labels: [B, T*H*W]
    labels = batch["labels"].reshape(B, T, H, W)             # [B, T, H, W]
    labels = labels[:, 1:, :, :]                             # drop first timestep → [B, T-1, H, W]
    labels = labels.reshape(B, -1)                           # [B, (T-1)*H*W]

    # ====================================== < LOGIT COMPARATION ISSUE > ======================================

    # Loss
    loss = criterion(logits.reshape(-1, C), labels.reshape(-1))
    loss.backward()
    optimizer.step()

    # Accuracy
    with torch.no_grad():
        preds = torch.argmax(logits, dim=-1)
        acc = (preds == labels).float().mean()
        

    if step % 20 == 0:
        print(f"Step {step}: loss={loss.item():.4f}, acc={acc.item():.4f}")
        
        for param_group in optimizer.param_groups:
            print("Current LR:", param_group['lr'])
