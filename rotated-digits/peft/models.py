"""An MLP and a residual adapter implemented from the course specification."""
import copy
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.hidden = nn.Linear(64, hidden_dim)
        self.output = nn.Linear(hidden_dim, 10)

    def forward(self, x):
        return self.output(torch.relu(self.hidden(x)))


class ResidualAdapter(nn.Module):
    def __init__(self, hidden_dim=64, bottleneck_dim=4):
        super().__init__()
        if not 0 < bottleneck_dim < hidden_dim:
            raise ValueError('Bottleneck must be positive and smaller than hidden size')
        self.down = nn.Linear(hidden_dim, bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, hidden_dim)
        nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        return h + self.up(torch.relu(self.down(h)))


class AdaptedMLP(nn.Module):
    def __init__(self, source, bottleneck_dim=4):
        super().__init__()
        self.base = copy.deepcopy(source)
        self.base.requires_grad_(False)  # Includes the original output layer.
        self.adapter = ResidualAdapter(source.hidden.out_features, bottleneck_dim)

    def forward(self, x):
        h = torch.relu(self.base.hidden(x))
        return self.base.output(self.adapter(h))


def parameter_inventory(model):
    return [dict(name=n, shape=list(p.shape), count=p.numel(), trainable=p.requires_grad)
            for n, p in model.named_parameters()]


def counts(model):
    return {'total': sum(p.numel() for p in model.parameters()),
            'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad)}
