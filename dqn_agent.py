"""
dqn_agent.py
============
Implementación de DQN para BriscaEnv (1 vs 1).

Componentes
-----------
- QNetwork          : red neuronal que estima Q(s, a)
- ReplayBuffer      : buffer de experiencias con muestreo uniforme
- DQNAgent          : agente completo con action masking, target network,
                      epsilon-greedy y actualización por minibatch

Action masking
--------------
Las acciones inválidas (huecos en la mano) se enmascaran poniendo su
Q-value a -inf antes del argmax, de modo que nunca se seleccionan.

Uso básico
----------
    from briscola_env import BriscaEnv
    from dqn_agent import DQNAgent

    env = BriscaEnv(num_players=2, opponent_policy="random", reward_shaping=True)
    agent = DQNAgent(obs_dim=82, n_actions=3)

    obs, info = env.reset()
    action = agent.select_action(obs, info["action_mask"])
    obs2, reward, terminated, _, info = env.step(action)
    agent.store(obs, action, reward, obs2, terminated, info["action_mask"])
    agent.update()
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Hiperparámetros por defecto ───────────────────────────────────────────

@dataclass
class DQNConfig:
    # Arquitectura
    hidden_sizes: list[int] = field(default_factory=lambda: [256, 256])

    # Replay buffer
    buffer_size: int = 50_000
    batch_size: int = 128
    min_buffer_size: int = 1_000   # mínimo de transiciones antes de entrenar

    # Aprendizaje
    lr: float = 1e-3
    gamma: float = 0.99            # factor de descuento
    tau: float = 0.005             # suavizado para actualización de target network

    # Exploración epsilon-greedy
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay: int = 50_000        # pasos hasta alcanzar eps_end (lineal)

    # Target network
    target_update_freq: int = 500  # pasos entre hard updates (si tau=None)

    # Dispositivo
    device: str = "auto"           # "auto" | "cpu" | "cuda" | "mps"


# ── Red neuronal ──────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    """MLP que mapea observación → Q-values para cada acción.

    Arquitectura: Linear → ReLU → … → Linear
    La capa de salida tiene tantas neuronas como acciones (HAND_SIZE = 3).
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Replay Buffer ─────────────────────────────────────────────────────────

class Transition(NamedTuple):
    obs:        np.ndarray
    action:     int
    reward:     float
    next_obs:   np.ndarray
    done:       bool
    next_mask:  np.ndarray   # máscara de acciones válidas en el estado siguiente


class ReplayBuffer:
    """Buffer circular de experiencias con muestreo uniforme."""

    def __init__(self, capacity: int):
        self._buf: deque[Transition] = deque(maxlen=capacity)

    def push(self, *args) -> None:
        self._buf.append(Transition(*args))

    def sample(self, batch_size: int) -> list[Transition]:
        return random.sample(self._buf, batch_size)

    def __len__(self) -> int:
        return len(self._buf)


# ── Agente DQN ────────────────────────────────────────────────────────────

class DQNAgent:
    """Agente DQN con action masking y target network suavizada (soft update).

    Parámetros
    ----------
    obs_dim   : dimensión del vector de observación (82 para BriscaEnv 2j)
    n_actions : número de acciones (3 para BriscaEnv)
    cfg       : instancia de DQNConfig con todos los hiperparámetros
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        cfg: DQNConfig | None = None,
    ):
        self.cfg = cfg or DQNConfig()
        self.n_actions = n_actions
        self.obs_dim = obs_dim

        # Dispositivo
        self.device = self._resolve_device(self.cfg.device)

        # Redes
        self.q_net = QNetwork(obs_dim, n_actions, self.cfg.hidden_sizes).to(self.device)
        self.target_net = QNetwork(obs_dim, n_actions, self.cfg.hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        # Optimizador
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.cfg.lr)

        # Replay buffer
        self.buffer = ReplayBuffer(self.cfg.buffer_size)

        # Contadores
        self.steps_done: int = 0    # pasos totales (para epsilon y target update)
        self.updates_done: int = 0  # actualizaciones de gradiente realizadas

        # Métricas del último update
        self.last_loss: float = 0.0

    # ──────────────────────────────────────────────────────────────────────
    # Selección de acción
    # ──────────────────────────────────────────────────────────────────────

    @property
    def epsilon(self) -> float:
        """Epsilon actual según el schedule lineal."""
        cfg = self.cfg
        progress = min(self.steps_done / cfg.eps_decay, 1.0)
        return cfg.eps_start + progress * (cfg.eps_end - cfg.eps_start)

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        """Selecciona acción con epsilon-greedy + action masking.

        Parámetros
        ----------
        obs          : observación actual (float32, shape [obs_dim])
        action_mask  : máscara binaria int8, shape [n_actions]
        deterministic: si True, siempre greedy (para evaluación)

        Retorna
        -------
        int : índice de acción válida
        """
        valid_actions = np.where(action_mask == 1)[0]

        # Exploración aleatoria
        if not deterministic and random.random() < self.epsilon:
            return int(np.random.choice(valid_actions))

        # Explotación con action masking
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(obs_t).squeeze(0)  # shape [n_actions]

        # Enmascarar acciones inválidas con -inf
        mask_t = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device)
        q_values[~mask_t] = float("-inf")

        return int(q_values.argmax().item())

    # ──────────────────────────────────────────────────────────────────────
    # Almacenamiento de experiencias
    # ──────────────────────────────────────────────────────────────────────

    def store(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        """Almacena una transición en el replay buffer."""
        self.buffer.push(
            obs.copy(),
            action,
            float(reward),
            next_obs.copy(),
            done,
            next_mask.copy(),
        )
        self.steps_done += 1

    # ──────────────────────────────────────────────────────────────────────
    # Actualización de la red
    # ──────────────────────────────────────────────────────────────────────

    def update(self) -> bool:
        """Realiza un paso de gradient descent si hay suficientes muestras.

        Retorna True si se realizó una actualización, False en caso contrario.
        """
        if len(self.buffer) < self.cfg.min_buffer_size:
            return False

        batch = self.buffer.sample(self.cfg.batch_size)

        obs_b      = torch.tensor(np.array([t.obs       for t in batch]), dtype=torch.float32, device=self.device)
        action_b   = torch.tensor([t.action              for t in batch], dtype=torch.long,    device=self.device)
        reward_b   = torch.tensor([t.reward              for t in batch], dtype=torch.float32, device=self.device)
        next_obs_b = torch.tensor(np.array([t.next_obs  for t in batch]), dtype=torch.float32, device=self.device)
        done_b     = torch.tensor([t.done                for t in batch], dtype=torch.float32, device=self.device)
        next_mask_b = torch.tensor(np.array([t.next_mask for t in batch]), dtype=torch.bool,  device=self.device)

        # Q(s, a) actual
        q_current = self.q_net(obs_b).gather(1, action_b.unsqueeze(1)).squeeze(1)

        # Q target con action masking en el estado siguiente
        with torch.no_grad():
            q_next = self.target_net(next_obs_b)
            q_next[~next_mask_b] = float("-inf")
            q_next_max = q_next.max(dim=1).values
            # Si done, el valor futuro es 0
            q_next_max = torch.where(done_b.bool(), torch.zeros_like(q_next_max), q_next_max)
            q_target = reward_b + self.cfg.gamma * q_next_max

        loss = F.smooth_l1_loss(q_current, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping para estabilidad
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # Soft update de la target network
        self._soft_update_target()

        self.updates_done += 1
        self.last_loss = float(loss.item())
        return True

    def _soft_update_target(self) -> None:
        """Actualización suave: θ_target ← τ·θ_online + (1-τ)·θ_target"""
        tau = self.cfg.tau
        for online, target in zip(self.q_net.parameters(), self.target_net.parameters()):
            target.data.copy_(tau * online.data + (1.0 - tau) * target.data)

    # ──────────────────────────────────────────────────────────────────────
    # Checkpoints
    # ──────────────────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Guarda el estado completo del agente."""
        torch.save({
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps_done": self.steps_done,
            "updates_done": self.updates_done,
            "cfg": self.cfg,
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
        }, path)

    def load(self, path: str) -> None:
        """Carga el estado del agente desde un checkpoint."""
        ckpt = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.steps_done = ckpt["steps_done"]
        self.updates_done = ckpt["updates_done"]

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "auto") -> "DQNAgent":
        """Crea un agente cargando directamente desde un checkpoint."""
        ckpt = torch.load(path, map_location="cpu")
        cfg = ckpt["cfg"]
        cfg.device = device
        agent = cls(ckpt["obs_dim"], ckpt["n_actions"], cfg)
        agent.load(path)
        return agent

    # ──────────────────────────────────────────────────────────────────────
    # Utilidades
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(device)

    def set_eval_mode(self) -> None:
        """Pone la red en modo evaluación (desactiva dropout si hubiera)."""
        self.q_net.eval()

    def set_train_mode(self) -> None:
        self.q_net.train()

    def __repr__(self) -> str:
        total_params = sum(p.numel() for p in self.q_net.parameters())
        return (
            f"DQNAgent(obs={self.obs_dim}, actions={self.n_actions}, "
            f"params={total_params:,}, device={self.device}, "
            f"steps={self.steps_done}, ε={self.epsilon:.3f})"
        )
