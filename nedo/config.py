from dataclasses import dataclass, field
import os
from pathlib import Path

import torch
import yaml


@dataclass(frozen=True)
class NetworkConfig:
    width: int = 96
    depth: int = 1
    initial_scale: float = 1e-4


@dataclass(frozen=True)
class Material:
    density: float = 0.2
    tri_ke: float = 10.0  # N/m (includes thickness)
    tri_ka: float = 20.0
    edge_ke: float = 1e-3  # 0.5 * edge_ke * rest_length * angle^2
    friction: float = 0.6
    cloth_friction: float | None = None


@dataclass(frozen=True)
class TetMaterial:
    density: float = 1000.0
    young_modulus: float = 100000.0
    poisson_ratio: float = 0.4
    friction: float = 0.6
    cloth_friction: float | None = None
    lame_shift: bool = True

    @property
    def lame(self) -> tuple[float, float]:
        e, nu = self.young_modulus, self.poisson_ratio
        mu = e / (2.0 * (1.0 + nu))
        lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, (lam + mu if self.lame_shift else lam)


@dataclass(frozen=True)
class PhysicsConfig:
    dt: float = 1 / 300
    gravity: float = 9.81
    damping_rate: float = 0.0
    body_contact_radius: float = 0.002
    body_contact_stiffness: float = 1000.0
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    friction_eps: float = 0.01


@dataclass(frozen=True)
class SolverConfig:
    iterations: int = 30
    cuda_graph: bool = True
    reuse_contacts: bool = False
    dat: bool = False
    query_radius: float = 0.02
    dat_gamma: float = 0.85
    initialization: str = "adaptive"
    rest_exclusion_radius: float = 0.0
    filter_rings: int = 2
    edge_eps: float = 1e-5
    vt_buffer_size: int | None = None
    ee_buffer_size: int | None = None
    grid_row_reserve: tuple[int, int] | None = None
    graph_pair_reserve: tuple[int, int] | None = None
    collision_backend: str = "grid"
    # A recorded time step ends early once no force left over is larger than this, in weights of the point it acts on
    # (solver/guard.py). 0: it always takes all iterations.
    tolerance: float = 0.0
    # Sweeps for the inner friction of solids (solver/loss.py). None: as many as the solver's own mesh asks for. Solvers that
    # follow each other in one run need the same number, or the mesh that they begin with would change results.
    loss_sweeps: int | None = None
    # A second linear solve in the time steps whose first one leaves much, which costs those steps about 40% more
    # (solver/linear.py, look). Off: the same bits as without this setting. Scenes turn it on (engine/scene, steady_cloth).
    second_solve: bool = False
    # Whether the caller may ask for whole objects (solver/balance.py) in time steps of its choice, through Solver.called.
    # A blast does (engine/physics/blast.py): it squashes a soft thing far harder than it pushes it.
    whole_on_call: bool = False
    # The linear solve takes the push of each contact of a sheet at the depth that it is likely to have at the end of the time step, not
    # where its points are heading (solver/linear.py, expected_depth). Off: the same bits as without this setting. Scenes turn it on with the second solve.
    expected_contact_depth: bool = False
    # Whether a time step also ends with whole objects (solver/balance.py) if only held things ask for them: led bodies, and
    # soft objects whose rigid parts are all led. False: saves time where cloth lies on these, but cloth slides off more slowly.
    # Only together with second_solve.
    finish_held_objects: bool = True

    def __post_init__(self):
        if self.collision_backend not in ("grid", "counting"):
            raise ValueError(f"Unknown collision backend: {self.collision_backend!r}")
        if self.initialization not in ("inertial", "adaptive", "gravity"):
            raise ValueError(f"Unknown initialization mode: {self.initialization!r}")
        if not self.finish_held_objects and not self.second_solve:
            raise ValueError("finish_held_objects=False needs second_solve=True: without a second solve thin loose cloth on a led "
                             "body can then climb into the air for no reason, as a silk shawl did in 8 of 8 runs")
        if self.grid_row_reserve is not None:
            object.__setattr__(self, "grid_row_reserve", tuple(self.grid_row_reserve))
        if self.graph_pair_reserve is not None:
            object.__setattr__(self, "graph_pair_reserve", tuple(self.graph_pair_reserve))


@dataclass(frozen=True)
class Config:
    network: NetworkConfig = field(default_factory=NetworkConfig)
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    sections = {"network": NetworkConfig, "material": Material,
                "physics": PhysicsConfig, "solver": SolverConfig}
    return Config(**{name: cls(**(raw.get(name) or {})) for name, cls in sections.items()})


def resolve_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("NeDO requires a CUDA GPU")
    return torch.device("cuda", torch.cuda.current_device())


def inference_weights(checkpoint):
    network = {key: value.detach().cpu() for key, value in checkpoint["network"].items()}
    return {"network": network, "config": {"network": checkpoint["config"]["network"]}}


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        torch.save(payload, handle)
    os.replace(tmp, path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)
