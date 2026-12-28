"""Camera network: image -> log range and "no return" logit in every bearing sector (Section 3.3).

The encoder is Depth Anything V2 Small (Apache-2.0, downloaded from Hugging Face on first use).
"""
import numpy as np
import torch
from torch import nn

ENCODER = "depth-anything/Depth-Anything-V2-Small-hf"
PATCH = 14


class CameraNet(nn.Module):
    """tilt=True adds the camera tilt and the sonar pitch by feature-wise modulation (used on SOVIS)."""

    def __init__(self, image_size, sectors, tilt=False):
        super().__init__()
        from transformers import AutoModelForDepthEstimation
        self.rows, self.columns = image_size[0] // PATCH, image_size[1] // PATCH
        self.enc = AutoModelForDepthEstimation.from_pretrained(ENCODER).backbone
        channels, width = 768, 192                                               # last two encoder stages
        self.att = nn.Conv2d(channels, 1, 1)
        self.val = nn.Conv2d(channels, width, 1)
        self.col = nn.Sequential(nn.Conv1d(width, width, 3, padding=1), nn.GELU(),
                                 nn.Conv1d(width, width, 3, padding=1), nn.GELU())
        self.to_sec = nn.Linear(self.columns, sectors)
        self.out = nn.Conv1d(width, 2, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.film = None
        if tilt:
            self.film = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 2 * width))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)

    def forward(self, image, tilt=None):
        """image (B, 3, H, W) in [0, 1] -> (B, 2, S): log range, logit of "no return" """
        maps = self.enc(pixel_values=(image - self.mean) / self.std).feature_maps
        tokens = torch.cat([maps[-1], maps[-2]], -1)[:, 1:]                      # drop the class token
        tokens = tokens.transpose(1, 2).reshape(len(image), -1, self.rows, self.columns)
        x = (self.val(tokens) * torch.softmax(self.att(tokens), 2)).sum(2)       # attention over image rows
        if self.film is not None:
            gain, bias = self.film(tilt).chunk(2, -1)
            x = x * (1 + gain[..., None]) + bias[..., None]
        return self.out(self.to_sec(self.col(x)))


def loss_function(output, range_m):
    """range_m: first return in metres, inf without a return"""
    log_range, free_logit = output[:, 0], output[:, 1]
    free = ~torch.isfinite(range_m)
    loss = 0.5 * nn.functional.binary_cross_entropy_with_logits(free_logit, free.float())
    if (~free).any():
        loss = loss + (log_range[~free] - torch.log(range_m[~free])).abs().mean()
    return loss


def optimiser(net, steps):
    encoder = list(net.enc.parameters())
    head = [p for name, p in net.named_parameters() if not name.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": encoder, "lr": 2e-5}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
    return opt, torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-5, 1e-3], total_steps=steps + 10, pct_start=0.1)


def to_batch(images, index, augment, device):
    x = torch.from_numpy(np.ascontiguousarray(images[index])).to(device).permute(0, 3, 1, 2).float() / 255
    if augment:                                                                  # random gain per colour channel
        x = x * (0.8 + 0.4 * torch.rand(len(index), 3, 1, 1, device=device))
    return x.clamp(0, 1)


@torch.no_grad()
def predict(net, images, tilt=None, index=None, batch=32):
    """(N, 2, S) predictions for images[index], in the order of index"""
    net.eval()
    device = next(net.parameters()).device
    index = np.arange(len(images)) if index is None else index
    out = []
    for i in range(0, len(index), batch):
        b = index[i:i + batch]
        t = None if tilt is None else torch.from_numpy(tilt[b]).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            out.append(net(to_batch(images, b, False, device), t).float().cpu().numpy())
    return np.concatenate(out)
