"""The causal bearing-time network (Section 3.5, Equation 8)."""
import numpy as np
import torch
from torch import nn

WIDTH, BLOCKS, DROPOUT = 48, 2, 0.2
EPOCHS, BATCH, LEARNING_RATE, WEIGHT_DECAY = 30, 8, 2e-3, 0.05
PROBIT = 1.7               # turns a normal margin into a logit


class Block(nn.Module):
    """Depthwise convolution over bearing, then a recurrent unit over time: only the past is used."""

    def __init__(self, width, dropout):
        super().__init__()
        self.conv = nn.Conv1d(width, width, 9, padding=4, groups=width)
        self.mix = nn.Linear(width, width)
        self.recurrent = nn.GRU(width, width, batch_first=True)
        self.norm_bearing, self.norm_time = nn.LayerNorm(width), nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                                        # (n, T, S, width)
        n, T, S, d = x.shape
        y = self.conv(self.norm_bearing(x).reshape(n * T, S, d).transpose(1, 2)).transpose(1, 2).reshape(n, T, S, d)
        x = x + self.dropout(self.mix(nn.functional.gelu(y)))
        y = self.recurrent(self.norm_time(x).transpose(1, 2).reshape(n * S, T, d))[0]
        return x + self.dropout(y.reshape(n, S, T, d).transpose(1, 2))


class BearingTimeNet(nn.Module):
    def __init__(self, inputs, thresholds=4):
        super().__init__()
        self.stem = nn.Linear(inputs, WIDTH)
        self.blocks = nn.Sequential(*[Block(WIDTH, DROPOUT) for _ in range(BLOCKS)])
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, thresholds))
        self.skip_weight = nn.Parameter(torch.tensor(1.0))                       # lambda in Equation 8

    def forward(self, inputs, margin):
        return self.head(self.blocks(self.stem(inputs))) + self.skip_weight * PROBIT * margin


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def fit_network(folds, device=None):
    """folds: list of (inputs, margin, events, missing) arrays. The number of epochs is fixed in advance."""
    device = device or default_device()
    x, margin, y, open_ = [torch.cat([torch.as_tensor(fold[i]) for fold in folds]) for i in range(4)]
    net = BearingTimeNet(x.shape[-1]).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS * -(-len(x) // BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, LEARNING_RATE, total_steps=steps)
    for _ in range(EPOCHS):
        net.train()
        for index in torch.randperm(len(x)).split(BATCH):
            batch = [v[index].to(device).float() for v in (x, margin, y, open_)]
            if np.random.rand() < 0.5:                                           # mirror the view
                batch = [v.flip(2) for v in batch]
            loss = nn.functional.binary_cross_entropy_with_logits(net(batch[0], batch[1]), batch[2], reduction="none")
            loss = (loss * batch[3]).sum() / batch[3].sum().clamp(min=1)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            schedule.step()
    return net.eval()


@torch.no_grad()
def predict_network(net, inputs, margin):
    """Posterior, averaged in logits over both orientations of the view."""
    device, out = next(net.parameters()).device, []
    for x, m in zip(torch.as_tensor(inputs).split(16), torch.as_tensor(margin).split(16)):
        x, m = x.to(device).float(), m.to(device).float()
        out.append(torch.sigmoid((net(x, m) + net(x.flip(2), m.flip(2)).flip(2)) / 2).cpu())
    return torch.cat(out).numpy()
