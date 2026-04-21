"""
drqn_agent.py
=============
Deep Recurrent Q-Network (DRQN) para BriscaEnv 1v1.

Referencia
----------
Hausknecht & Stone (2015). "Deep Recurrent Q-Learning for Partially
Observable MDPs". AAAI Workshop on Deep Learning for AI.

Diferencias clave respecto a DQN
---------------------------------
1. Red: MLP encoder → LSTM → cabeza lineal Q.
   La LSTM mantiene estado oculto (h, c) entre steps del mismo episodio,
   permitiendo inferir información no observable (cartas del rival, estilo
   de juego) a partir de la historia de observaciones.

2. Replay buffer: guarda episodios completos en vez de transiciones
   independientes. Al muestrear, extrae ventanas de longitud `seq_len`
   con zero-padding si el episodio es más corto. Esto preserva el orden
   temporal necesario para que la LSTM aprenda dependencias temporales.

3. Entrenamiento: el estado oculto se inicializa a cero al principio de
   cada secuencia muestreada (bootstrap de cero). Alternativa: propagar
   el estado desde el inicio del episodio (más fiel pero más costoso).

Action masking
--------------
Igual que DQN: Q-values de acciones inválidas → -inf antes del argmax,
tanto en selección como en el cálculo del target.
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


# ── Hiperparámetros ───────────────────────────────────────────────────────

@dataclass
class DRQNConfig:
    # Arquitectura
    encoder_sizes: list[int]  = field(default_factory=lambda: [128])
    lstm_hidden:   int        = 128
    # Nota: la cabeza Q es siempre Linear(lstm_hidden → n_actions)

    # Secuencias
    seq_len: int = 16          # longitud de ventana temporal muestreada

    # Replay buffer (de episodios, no transiciones)
    buffer_episodes: int = 2_000   # máximo de episodios almacenados
    batch_size:      int = 32      # episodios por minibatch (× seq_len steps)
    min_episodes:    int = 100     # mínimo antes de entrenar

    # Aprendizaje
    lr:    float = 1e-3
    gamma: float = 0.99
    tau:   float = 0.005          # soft update de target network

    # Exploración
    eps_start: float = 1.0
    eps_end:   float = 0.05
    eps_decay: int   = 50_000

    # Dispositivo
    device: str = "auto"


# ── Red neuronal ──────────────────────────────────────────────────────────

class DRQNetwork(nn.Module):
    """Encoder MLP + LSTM + cabeza Q lineal.

    Forward
    -------
    x      : (batch, seq_len, obs_dim)  — secuencia de observaciones
    hidden : tupla (h, c) de la LSTM, o None para inicializar a ceros

    Retorna
    -------
    q      : (batch, seq_len, n_actions)
    hidden : nuevo estado (h, c)
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        encoder_sizes: list[int],
        lstm_hidden: int,
    ):
        super().__init__()

        # Encoder: comprime obs antes de la LSTM
        enc_layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in encoder_sizes:
            enc_layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        self.encoder = nn.Sequential(*enc_layers)
        self.enc_out_dim = in_dim

        # Memoria recurrente
        self.lstm = nn.LSTM(self.enc_out_dim, lstm_hidden, batch_first=True)

        # Cabeza Q
        self.head = nn.Linear(lstm_hidden, n_actions)

    def forward(
        self,
        x: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # x: (batch, seq_len, obs_dim)
        batch, seq, _ = x.shape
        # Codifica cada paso de tiempo
        enc = self.encoder(x.reshape(batch * seq, -1))          # (B*T, enc)
        enc = enc.reshape(batch, seq, self.enc_out_dim)          # (B, T, enc)
        # LSTM
        lstm_out, hidden = self.lstm(enc, hidden)                # (B, T, lstm_h)
        # Q-values
        q = self.head(lstm_out)                                  # (B, T, n_act)
        return q, hidden

    def forward_step(
        self,
        obs: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Paso único (inferencia): obs shape (1, obs_dim) → q (n_actions,)."""
        x = obs.unsqueeze(0).unsqueeze(0)   # (1, 1, obs_dim)
        q, hidden = self.forward(x, hidden)
        return q.squeeze(0).squeeze(0), hidden  # (n_actions,), hidden


# ── Replay buffer de episodios ────────────────────────────────────────────

class Step(NamedTuple):
    obs:       np.ndarray   # observación en t
    action:    int
    reward:    float
    next_obs:  np.ndarray   # observación en t+1
    done:      bool
    next_mask: np.ndarray   # máscara válida en t+1


class EpisodeBuffer:
    """Buffer circular de episodios completos.

    Al muestrear, extrae ventanas de `seq_len` steps consecutivos de
    episodios aleatorios. Si el episodio es más corto que seq_len,
    se hace zero-padding al inicio (burn-in de ceros).

    Parámetros
    ----------
    capacity : número máximo de episodios almacenados
    seq_len  : longitud de la ventana temporal muestreada
    """

    def __init__(self, capacity: int, seq_len: int):
        self._buf: deque[list[Step]] = deque(maxlen=capacity)
        self.seq_len = seq_len
        self._current: list[Step] = []

    # ── API de escritura ──────────────────────────────────────────────────

    def push_step(self, *args) -> None:
        """Añade un step al episodio en curso."""
        self._current.append(Step(*args))

    def end_episode(self) -> None:
        """Cierra el episodio actual y lo añade al buffer."""
        if self._current:
            self._buf.append(self._current)
            self._current = []

    # ── API de lectura ────────────────────────────────────────────────────

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Muestrea `batch_size` ventanas de longitud `seq_len`.

        Retorna un dict con tensores ya apilados, listos para la red:
            obs       : (B, T, obs_dim)
            actions   : (B, T)
            rewards   : (B, T)
            next_obs  : (B, T, obs_dim)
            dones     : (B, T)
            next_masks: (B, T, n_actions)
        """
        episodes = random.choices(self._buf, k=batch_size)
        T = self.seq_len

        obs_list, act_list, rew_list = [], [], []
        nobs_list, done_list, nmask_list = [], [], []

        for ep in episodes:
            ep_len = len(ep)
            obs_dim   = ep[0].obs.shape[0]
            n_actions = ep[0].next_mask.shape[0]

            if ep_len >= T:
                # Ventana aleatoria dentro del episodio
                start = random.randint(0, ep_len - T)
                window = ep[start: start + T]
                pad = 0
            else:
                # El episodio completo con zero-padding al inicio
                window = ep
                pad = T - ep_len

            # Construye arrays de la ventana con padding
            obs_w   = np.zeros((T, obs_dim),   dtype=np.float32)
            nobs_w  = np.zeros((T, obs_dim),   dtype=np.float32)
            act_w   = np.zeros(T,              dtype=np.int64)
            rew_w   = np.zeros(T,              dtype=np.float32)
            done_w  = np.zeros(T,              dtype=np.float32)
            nmask_w = np.ones((T, n_actions),  dtype=np.float32)  # válidas por defecto

            for i, step in enumerate(window):
                idx = pad + i
                obs_w[idx]    = step.obs
                nobs_w[idx]   = step.next_obs
                act_w[idx]    = step.action
                rew_w[idx]    = step.reward
                done_w[idx]   = float(step.done)
                nmask_w[idx]  = step.next_mask.astype(np.float32)

            obs_list.append(obs_w)
            nobs_list.append(nobs_w)
            act_list.append(act_w)
            rew_list.append(rew_w)
            done_list.append(done_w)
            nmask_list.append(nmask_w)

        return {
            "obs":        torch.tensor(np.array(obs_list),    dtype=torch.float32),
            "actions":    torch.tensor(np.array(act_list),    dtype=torch.long),
            "rewards":    torch.tensor(np.array(rew_list),    dtype=torch.float32),
            "next_obs":   torch.tensor(np.array(nobs_list),   dtype=torch.float32),
            "dones":      torch.tensor(np.array(done_list),   dtype=torch.float32),
            "next_masks": torch.tensor(np.array(nmask_list),  dtype=torch.bool),
        }

    def __len__(self) -> int:
        return len(self._buf)

    @property
    def n_steps(self) -> int:
        """Total de steps almacenados (aproximado)."""
        return sum(len(ep) for ep in self._buf)


# ── Agente DRQN ───────────────────────────────────────────────────────────

class DRQNAgent:
    """Agente DRQN con action masking y target network suavizada.

    Durante la interacción con el entorno mantiene el estado oculto
    de la LSTM entre steps, reseteándolo al inicio de cada episodio.
    Durante el entrenamiento, los estados ocultos se inicializan a cero
    al inicio de cada ventana muestreada (estrategia estándar del paper).

    Parámetros
    ----------
    obs_dim   : dimensión del vector de observación (82 para BriscaEnv 2j)
    n_actions : número de acciones (3)
    cfg       : instancia de DRQNConfig
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        cfg: DRQNConfig | None = None,
    ):
        self.cfg = cfg or DRQNConfig()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.device = self._resolve_device(self.cfg.device)

        # Redes
        self.q_net = DRQNetwork(
            obs_dim, n_actions,
            self.cfg.encoder_sizes, self.cfg.lstm_hidden,
        ).to(self.device)
        self.target_net = DRQNetwork(
            obs_dim, n_actions,
            self.cfg.encoder_sizes, self.cfg.lstm_hidden,
        ).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.cfg.lr)

        # Buffer de episodios
        self.buffer = EpisodeBuffer(self.cfg.buffer_episodes, self.cfg.seq_len)

        # Estado oculto de la LSTM durante la interacción (1 episodio)
        self._hidden: tuple[torch.Tensor, torch.Tensor] | None = None

        # Contadores
        self.steps_done:   int = 0
        self.updates_done: int = 0
        self.last_loss:    float = 0.0

    # ──────────────────────────────────────────────────────────────────────
    # Gestión del estado oculto
    # ──────────────────────────────────────────────────────────────────────

    def reset_hidden(self) -> None:
        """Resetea el estado oculto de la LSTM al inicio de cada episodio."""
        self._hidden = None

    # ──────────────────────────────────────────────────────────────────────
    # Selección de acción
    # ──────────────────────────────────────────────────────────────────────

    @property
    def epsilon(self) -> float:
        progress = min(self.steps_done / self.cfg.eps_decay, 1.0)
        return self.cfg.eps_start + progress * (self.cfg.eps_end - self.cfg.eps_start)

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
    ) -> int:
        """Selección epsilon-greedy con action masking y estado oculto LSTM."""
        valid = np.where(action_mask == 1)[0]

        # Actualiza siempre el estado oculto para mantener coherencia temporal
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            q_values, self._hidden = self.q_net.forward_step(obs_t, self._hidden)

        if not deterministic and random.random() < self.epsilon:
            return int(np.random.choice(valid))

        # Masking seguro: suma penalización en vez de asignar -inf in-place
        invalid = torch.as_tensor(action_mask == 0, dtype=torch.float32, device=self.device)
        q_masked = q_values - invalid * 1e9
        return int(q_masked.argmax().item())

    # ──────────────────────────────────────────────────────────────────────
    # Almacenamiento
    # ──────────────────────────────────────────────────────────────────────

    def store_step(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        """Añade un step al episodio en curso del buffer."""
        self.buffer.push_step(
            obs.copy(), action, float(reward),
            next_obs.copy(), done, next_mask.copy(),
        )
        self.steps_done += 1

    def end_episode(self) -> None:
        """Cierra el episodio en el buffer y resetea el estado oculto."""
        self.buffer.end_episode()
        self.reset_hidden()

    # ──────────────────────────────────────────────────────────────────────
    # Actualización
    # ──────────────────────────────────────────────────────────────────────

    def update(self) -> bool:
        """Gradient descent sobre una ventana de secuencias.

        Retorna True si se realizó la actualización.

        Correcciones respecto a la versión anterior
        --------------------------------------------
        1. Action masking con suma de penalización (−1e9) en vez de
           asignación in-place de −inf, evitando NaN en la LSTM cuando
           los Q-values se propagan por el grafo computacional.
        2. Las posiciones de padding (obs == 0) se excluyen del loss
           mediante una máscara, evitando que gradientes ficticios
           interfieran con el aprendizaje.
        3. El tensor de next_masks se clona antes de operar para
           garantizar que no se modifica el buffer.
        """
        if len(self.buffer) < self.cfg.min_episodes:
            return False

        batch = self.buffer.sample(self.cfg.batch_size)

        obs_b    = batch["obs"].to(self.device)         # (B, T, obs_dim)
        act_b    = batch["actions"].to(self.device)     # (B, T)
        rew_b    = batch["rewards"].to(self.device)     # (B, T)
        nobs_b   = batch["next_obs"].to(self.device)    # (B, T, obs_dim)
        done_b   = batch["dones"].to(self.device)       # (B, T)
        nmask_b  = batch["next_masks"].to(self.device)  # (B, T, n_act) bool

        # Máscara de padding: posiciones donde obs es todo ceros (relleno)
        # shape (B, T) — True en posiciones reales, False en padding
        valid_b = obs_b.abs().sum(dim=2) > 0            # (B, T)

        # ── Q(s_t, a_t) ───────────────────────────────────────────────────
        q_all, _ = self.q_net(obs_b)                    # (B, T, n_act)
        q_current = q_all.gather(2, act_b.unsqueeze(2)).squeeze(2)  # (B, T)

        # ── Target con Double DQN + action masking seguro ─────────────────
        _MASK_VAL = -1e9   # penalización grande pero finita, sin NaN

        with torch.no_grad():
            q_next_online, _ = self.q_net(nobs_b)       # (B, T, n_act)
            q_next_target, _ = self.target_net(nobs_b)  # (B, T, n_act)

            # Masking: resta penalización en acciones inválidas (no in-place)
            invalid = ~nmask_b                           # (B, T, n_act)
            q_next_online  = q_next_online  + invalid.float() * _MASK_VAL
            q_next_target  = q_next_target  + invalid.float() * _MASK_VAL

            # Double DQN: online elige, target evalúa
            best_a = q_next_online.argmax(dim=2, keepdim=True)        # (B,T,1)
            q_next_val = q_next_target.gather(2, best_a).squeeze(2)   # (B, T)

            # Valor futuro es 0 en estados terminales
            q_next_val = q_next_val * (1.0 - done_b)
            q_target = rew_b + self.cfg.gamma * q_next_val

        # ── Loss solo en posiciones reales (sin padding) ──────────────────
        loss_raw = F.smooth_l1_loss(q_current, q_target, reduction="none")  # (B,T)
        loss = (loss_raw * valid_b.float()).sum() / valid_b.float().sum().clamp(min=1)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # Soft update de target
        tau = self.cfg.tau
        for p_online, p_target in zip(self.q_net.parameters(), self.target_net.parameters()):
            p_target.data.copy_(tau * p_online.data + (1.0 - tau) * p_target.data)

        self.updates_done += 1
        self.last_loss = float(loss.item())
        return True

    # ──────────────────────────────────────────────────────────────────────
    # Checkpoints
    # ──────────────────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        torch.save({
            "q_net":        self.q_net.state_dict(),
            "target_net":   self.target_net.state_dict(),
            "optimizer":    self.optimizer.state_dict(),
            "steps_done":   self.steps_done,
            "updates_done": self.updates_done,
            "cfg":          self.cfg,
            "obs_dim":      self.obs_dim,
            "n_actions":    self.n_actions,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.steps_done   = ckpt["steps_done"]
        self.updates_done = ckpt["updates_done"]

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "auto") -> "DRQNAgent":
        ckpt = torch.load(path, map_location="cpu")
        cfg = ckpt["cfg"]
        cfg.device = device
        agent = cls(ckpt["obs_dim"], ckpt["n_actions"], cfg)
        agent.load(path)
        return agent

    # ──────────────────────────────────────────────────────────────────────
    # Utilidades
    # ──────────────────────────────────────────────────────────────────────

    def set_eval_mode(self) -> None:
        self.q_net.eval()

    def set_train_mode(self) -> None:
        self.q_net.train()

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(device)

    def __repr__(self) -> str:
        total = sum(p.numel() for p in self.q_net.parameters())
        return (
            f"DRQNAgent(obs={self.obs_dim}, actions={self.n_actions}, "
            f"lstm={self.cfg.lstm_hidden}, seq={self.cfg.seq_len}, "
            f"params={total:,}, device={self.device}, "
            f"steps={self.steps_done}, ε={self.epsilon:.3f})"
        )