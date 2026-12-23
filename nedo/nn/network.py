from dataclasses import dataclass
import math

import torch
from torch import nn

from ..state import History

MIN_LOG_SCALE = -20.0
LEAST_MOVE = 0.03  # of the step scale: the smallest move that may keep it
MOST_CUT = math.log(4)  # what smaller moves may take off the log of the scale in one iteration


def soft_clip(value: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(value / 10.0)


def free_rms(value: torch.Tensor, pinned: torch.Tensor) -> torch.Tensor:
    peak = value.abs().amax(dim=(1, 2), keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    count = ((~pinned).sum() * value.shape[-1]).clamp_min(1)
    mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


def free_mean(hidden: torch.Tensor, pinned: torch.Tensor) -> torch.Tensor:
    """Mean over free vertices only. Pinned vertices carry no gradient or history and would
    otherwise pull the pooled controller input toward a constant, inflating the step size."""
    free = (~pinned).to(hidden.dtype)[None, :, None]
    return (hidden * free).sum(dim=1, keepdim=True) / free.sum(dim=1, keepdim=True).clamp_min(1)


def tied_scale(log_scale: torch.Tensor, direction: torch.Tensor, pinned: torch.Tensor,
               most_cut: torch.Tensor | None = None) -> torch.Tensor:
    """The step scale to go on with: on each axis no more than 1 / LEAST_MOVE times the size of the
    moves just made with it, but never less than a quarter of what it was. An axis on which nothing
    moved keeps its scale.

    The network sees its last move divided by the scale. If the scale runs far ahead of the moves, it
    sees none, and what is left of its output is a small constant that no force asks for: times such a
    scale, a push. The size is sqrt(sum of d^4 / sum of d^2), which the vertices that move decide,
    however many rest beside them.

    most_cut: in place of MOST_CUT. With 0 the scale stays as it is, to the bit."""
    square = direction.float().square().masked_fill(pinned[None, :, None], 0)
    total = square.sum(1, keepdim=True)
    size = (square.square().sum(1, keepdim=True) / total.clamp_min(2.0**-40)).sqrt()
    cut = (size / LEAST_MOVE).clamp_min(1e-30).log()
    cut = cut.clamp(-MOST_CUT, 0) if most_cut is None else cut.maximum(-most_cut).clamp_max(0)
    return log_scale + torch.where(total > 2.0**-40, cut, 0).to(log_scale.dtype)


def feature_channels(raw_gradient, history, mask, gradient_rms, update_scale):
    return torch.cat((
        soft_clip(raw_gradient / gradient_rms),
        soft_clip(history.last_gradient.masked_fill(mask, 0) / gradient_rms),
        soft_clip(history.last_update.masked_fill(mask, 0) / update_scale),
    ), dim=-1)


def node_features(
    *, gradient: torch.Tensor, history: History, pinned: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = torch.finfo(history.last_update.dtype).tiny
    update_scale = history.log_scale.exp().clamp_min(tiny)
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


def packed_node_features(*, gradient, history, pinned, lengths, node_ids):
    mask = pinned[:, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    tiny = torch.finfo(raw_gradient.dtype).tiny
    peak = torch.segment_reduce(raw_gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
    scaled = raw_gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
    free_count = torch.segment_reduce((~pinned).to(raw_gradient.dtype), "sum", lengths=lengths, unsafe=True)
    count = (free_count * 3).clamp_min(1)
    mean_square = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True) / count
    gradient_rms = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids, None]
    update_scale = history.log_scale.exp().clamp_min(tiny).squeeze(1)[node_ids]
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


@dataclass(frozen=True)
class MeshGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int) -> "MeshGraph":
        sources, destinations = edges
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(neighbors, row_ptr)

    def neighbor_mean(self, values):
        mean = torch.nn.functional.embedding_bag(
            self.neighbors, values.flatten(1).float(), self.row_ptr,
            mode="mean", include_last_offset=True)
        return mean.to(values.dtype).reshape_as(values)


class NormalizeBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        dims = tuple(range(1, gradient.ndim))
        peak = gradient.abs().amax(dim=dims, keepdim=True)
        scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))
        norm = scaled.square().sum(dim=dims, keepdim=True).sqrt()
        return (scaled / torch.where(norm > 0, norm, torch.ones_like(norm)),)


class NormalizePackedBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, lengths, node_ids):
        ctx.save_for_backward(lengths, node_ids)
        return value

    @staticmethod
    def backward(ctx, gradient):
        lengths, node_ids = ctx.saved_tensors
        peak = torch.segment_reduce(gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
        norm = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt()
        return scaled / torch.where(norm > 0, norm, 1.0)[node_ids, None], None, None


class MeanGraphBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        mean = graph.neighbor_mean(self.norm1(x))
        x = x + self.projection(mean)
        return x + self.mlp(self.norm2(x))


class LearnedOptimizer(nn.Module):
    """Graph neural optimizer predicting per-vertex updates and adaptive log step scales."""

    def __init__(self, width: int = 96, depth: int = 1, initial_scale: float = 1e-4):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.input_encoder = nn.Sequential(nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    def forward(
        self, *, gradient: torch.Tensor, history: History,
        pinned: torch.Tensor, graph: MeshGraph, most_cut: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, History]:
        batch, vertices, _ = gradient.shape
        features, raw_gradient = node_features(gradient=gradient, history=history, pinned=pinned)
        hidden, direction = self.encode(features.flatten(0, 1), graph)
        hidden = hidden.reshape(batch, vertices, *hidden.shape[1:])
        direction = NormalizeBackward.apply(direction.reshape(batch, vertices, 3))
        controller = self.scale_controller(free_mean(hidden, pinned))
        log_scale = (history.log_scale + NormalizeBackward.apply(controller).to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * direction
        if not self.training:
            log_scale = tied_scale(log_scale, direction, pinned, most_cut).clamp_min(MIN_LOG_SCALE)
        return update, History(raw_gradient, update, log_scale)

    def forward_packed(self, features, graph, previous_log_scale, lengths, node_ids, pinned=None):
        hidden, direction = self.encode(features, graph)
        direction = NormalizePackedBackward.apply(direction, lengths, node_ids)
        if pinned is None:
            pinned = torch.zeros(hidden.shape[0], dtype=torch.bool, device=hidden.device)
        free = (~pinned).to(hidden.dtype)[:, None]
        pooled = hidden.new_zeros(lengths.shape[0], hidden.shape[1]).index_add(0, node_ids, hidden * free)
        counts = free.new_zeros(lengths.shape[0], 1).index_add(0, node_ids, free)
        pooled = pooled / counts.clamp_min(1)
        controller = NormalizeBackward.apply(self.scale_controller(pooled[:, None]))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        return log_scale.exp().squeeze(1)[node_ids] * direction, log_scale

    def encode(self, features: torch.Tensor, graph: MeshGraph) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.to(dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        normalized = self.output_norm(hidden)
        return normalized, torch.tanh(self.direction_head(normalized))

    def initial_history(self, positions):
        return History.zeros(positions, self.initial_scale)

    def scale_controller(self, features):
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0


def forward_packed(network: LearnedOptimizer, features, graph, previous_log_scale, lengths, node_ids, pinned=None):
    return network.forward_packed(features, graph, previous_log_scale, lengths, node_ids, pinned)
