"""
briscola_env.py
===============
Entorno Gymnasium de Brisca por turnos para 2-4 jugadores.

Mejoras respecto al prototipo inicial:
  - Reward shaping: recompensa incremental por puntos + bonus/malus al final.
  - Observation más informativa: incluye lead_suit de la baza actual.
  - Info dict extendido con trick_cards codificadas.
  - Separación limpia de lógica de juego y render.
  - API Gymnasium 0.26+ (terminated / truncated).
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


# ---------------------------------------------------------------------------
# Constantes del dominio
# ---------------------------------------------------------------------------

RANKS = list(range(10))   # 0=As, 1=2, 2=3, …, 7=Sota, 8=Caballo, 9=Rey
SUITS = list(range(4))    # 0=oros, 1=copas, 2=espadas, 3=bastos

RANK_NAMES = {
    0: "As", 1: "2", 2: "3", 3: "4", 4: "5",
    5: "6", 6: "7", 7: "Sota", 8: "Caballo", 9: "Rey",
}
SUIT_NAMES = {0: "oros", 1: "copas", 2: "espadas", 3: "bastos"}

# Fuerza en baza (0 = más débil, 9 = más fuerte)
TRICK_STRENGTH: dict[int, int] = {
    1: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 2: 8, 0: 9
}

# Puntos por rango
CARD_POINTS: dict[int, int] = {0: 11, 2: 10, 9: 4, 8: 3, 7: 2}

HAND_SIZE = 3
TOTAL_CARDS = 40
MAX_POINTS = 120       # suma de todos los puntos del mazo
CAPOT_THRESHOLD = 100  # puntos mínimos para reward de capot (2.0 en vez de 1.0)


# ---------------------------------------------------------------------------
# Utilidades de carta
# ---------------------------------------------------------------------------

def card_name(card: tuple[int, int] | None) -> str:
    if card is None:
        return "--"
    r, s = card
    return f"{RANK_NAMES[r]} de {SUIT_NAMES[s]}"


def card_index(card: tuple[int, int]) -> int:
    """Índice único [0, 39]: suit*10 + rank."""
    return card[1] * 10 + card[0]


def card_to_vec(card: tuple[int, int] | None, trump_suit: int) -> np.ndarray:
    """Codifica carta en vector float32 de dimensión 7.

    [rank_norm, points_norm, is_trump, suit_oh×4]
    """
    if card is None:
        return np.zeros(7, dtype=np.float32)
    r, s = card
    suit_oh = np.zeros(4, dtype=np.float32)
    suit_oh[s] = 1.0
    return np.array(
        [r / 9.0,
         CARD_POINTS.get(r, 0) / 11.0,
         float(s == trump_suit),
         *suit_oh],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Entorno principal
# ---------------------------------------------------------------------------

class BriscaEnv(gym.Env):
    """Entorno de Brisca compatible con Gymnasium 0.26+.

    Parámetros
    ----------
    num_players : int
        Número de jugadores (2 ó 4).
    controlled_players : tuple[int, ...]
        IDs de jugadores controlados externamente (el resto son bots).
    opponent_policy : {'random', 'first', 'greedy'}
        Política de los bots.
        - 'random': carta aleatoria.
        - 'first':  siempre la primera carta de la mano.
        - 'greedy': juega el triunfo más bajo disponible si puede ganar,
                    o la carta con más puntos, o la más débil.
    reward_shaping : bool
        Si True, incluye recompensa incremental por puntos capturados en cada baza.
    render_mode : str | None
        'human', 'rgb_array' o 'ansi'.
    """

    metadata = {"render_modes": ["human", "rgb_array", "ansi"], "render_fps": 4}

    def __init__(
        self,
        num_players: int = 2,
        controlled_players: tuple[int, ...] | None = None,
        opponent_policy: str = "random",
        reward_shaping: bool = True,
        render_mode: str | None = None,
        seed: int | None = None,
    ):
        super().__init__()

        # ── Validaciones ──────────────────────────────────────────────────
        if not (2 == num_players or 4 == num_players):
            raise ValueError("num_players debe ser 2 o 4.")
        if controlled_players is None:
            controlled_players = (0,)
        controlled_players = tuple(sorted(set(controlled_players)))
        if not controlled_players:
            raise ValueError("controlled_players no puede estar vacío.")
        if any(p < 0 or p >= num_players for p in controlled_players):
            raise ValueError("Algún controlled_player está fuera de rango.")
        if opponent_policy not in {"random", "first", "greedy"}:
            raise ValueError("opponent_policy debe ser 'random', 'first' o 'greedy'.")

        self.num_players = num_players
        self.controlled_players = controlled_players
        self.opponent_policy = opponent_policy
        self.reward_shaping = reward_shaping
        self.render_mode = render_mode
        self.np_random = np.random.default_rng(seed)

        # ── Espacios ──────────────────────────────────────────────────────
        # Acción: índice de carta en la mano (0, 1, 2)
        self.action_space = spaces.Discrete(HAND_SIZE)

        # Observación:
        #   mano propia           : HAND_SIZE × 7
        #   mesa (baza actual)    : (num_players-1) × 7
        #   carta de triunfo      : 1 × 7
        #   lead_suit one-hot     : 4   (palo de salida de la baza)
        #   puntos normalizados   : num_players
        #   progreso (step/max)   : 1
        #   cartas vistas         : 40
        obs_dim = (
            HAND_SIZE * 7
            + (num_players - 1) * 7
            + 7
            + 4
            + num_players
            + 1
            + TOTAL_CARDS
        )
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        # ── Estado del juego ─────────────────────────────────────────────
        self.player_hands: list[list[tuple[int, int]]] = [[] for _ in range(num_players)]
        self.points = np.zeros(num_players, dtype=np.int32)
        self.current_player: int = 0
        self.trump_card: tuple[int, int] | None = None
        self.deck: list[tuple[int, int]] = []
        self.seen_cards = np.zeros(TOTAL_CARDS, dtype=np.float32)
        self.step_count: int = 0
        self.max_tricks: int = TOTAL_CARDS // num_players
        self._trick_cards: list[tuple[int, tuple[int, int]]] = []
        self.last_played_card: tuple[int, int] | None = None
        self.last_trick_winner: int | None = None
        self._lead_suit: int | None = None   # palo de salida de la baza en curso

        # ── Render ───────────────────────────────────────────────────────
        self._renderer = None   # se inicializa bajo demanda

    # ──────────────────────────────────────────────────────────────────────
    # Lógica de cartas
    # ──────────────────────────────────────────────────────────────────────

    def _beats(
        self,
        challenger: tuple[int, int],
        current_winner: tuple[int, int],
        lead_suit: int,
        trump_suit: int,
    ) -> bool:
        ch_r, ch_s = challenger
        wi_r, wi_s = current_winner

        if ch_s == wi_s:
            return TRICK_STRENGTH[ch_r] > TRICK_STRENGTH[wi_r]
        if ch_s == trump_suit and wi_s != trump_suit:
            return True
        if wi_s == trump_suit and ch_s != trump_suit:
            return False
        if ch_s == lead_suit and wi_s != lead_suit:
            return True
        return False

    def _resolve_trick(self) -> None:
        lead_suit = self._trick_cards[0][1][1]
        trump_suit = self.trump_card[1]
        winner_player, winner_card = self._trick_cards[0]

        for pid, card in self._trick_cards[1:]:
            if self._beats(card, winner_card, lead_suit, trump_suit):
                winner_player, winner_card = pid, card

        pts = sum(CARD_POINTS.get(card[0], 0) for _, card in self._trick_cards)
        self.points[winner_player] += pts
        self.last_trick_winner = winner_player
        self.current_player = winner_player
        self.step_count += 1
        self._trick_cards = []
        self._lead_suit = None

    def _draw_cards_after_trick(self) -> None:
        if not self.deck:
            return
        order = [(self.current_player + i) % self.num_players for i in range(self.num_players)]
        for pid in order:
            if not self.deck:
                break
            self.player_hands[pid].append(self.deck.pop())

    def _all_hands_empty(self) -> bool:
        return all(len(h) == 0 for h in self.player_hands)

    def _play_action(self, player_id: int, action: int) -> None:
        if action < 0 or action >= len(self.player_hands[player_id]):
            raise ValueError(f"Acción inválida {action} para jugador {player_id}.")

        card = self.player_hands[player_id].pop(action)
        self.seen_cards[card_index(card)] = 1.0
        self.last_played_card = card
        self._trick_cards.append((player_id, card))

        # Registra el palo de salida al inicio de la baza
        if len(self._trick_cards) == 1:
            self._lead_suit = card[1]

        if len(self._trick_cards) < self.num_players:
            self.current_player = (player_id + 1) % self.num_players
        else:
            self._resolve_trick()
            self._draw_cards_after_trick()

    # ──────────────────────────────────────────────────────────────────────
    # Bots
    # ──────────────────────────────────────────────────────────────────────

    def _bot_action(self, player_id: int) -> int:
        hand = self.player_hands[player_id]
        n = len(hand)
        if n == 0:
            raise RuntimeError("Bot sin cartas.")

        if self.opponent_policy == "first":
            return 0

        if self.opponent_policy == "random":
            return int(self.np_random.integers(0, n))

        # greedy: si puede ganar la baza, juega el triunfo más bajo;
        # si no puede, descarta la carta de menos valor
        trump_suit = self.trump_card[1]
        lead_suit = self._lead_suit

        def can_win(idx: int) -> bool:
            card = hand[idx]
            if not self._trick_cards:
                return True
            _, best = max(
                self._trick_cards,
                key=lambda x: (
                    x[1][1] == trump_suit,
                    x[1][1] == lead_suit,
                    TRICK_STRENGTH[x[1][0]],
                ),
            )
            return self._beats(card, best, lead_suit or card[1], trump_suit)

        winners = [i for i in range(n) if can_win(i)]
        if winners:
            # prefiere el triunfo más bajo; si no, la carta ganadora con menos puntos
            def win_key(i):
                r, s = hand[i]
                return (s != trump_suit, TRICK_STRENGTH[r])
            return min(winners, key=win_key)

        # No puede ganar: descarta la de menos puntos (y menos fuerza)
        def discard_key(i):
            r, s = hand[i]
            return (CARD_POINTS.get(r, 0), TRICK_STRENGTH[r])
        return min(range(n), key=discard_key)

    # ──────────────────────────────────────────────────────────────────────
    # Observación y máscara
    # ──────────────────────────────────────────────────────────────────────

    def _encode_state(self, player_id: int) -> np.ndarray:
        trump_suit = self.trump_card[1]
        parts: list[np.ndarray] = []

        # Mano propia
        hand = self.player_hands[player_id]
        for i in range(HAND_SIZE):
            parts.append(card_to_vec(hand[i] if i < len(hand) else None, trump_suit))

        # Mesa (baza actual)
        table = [c for _, c in self._trick_cards]
        for i in range(self.num_players - 1):
            parts.append(card_to_vec(table[i] if i < len(table) else None, trump_suit))

        # Carta de triunfo
        parts.append(card_to_vec(self.trump_card, trump_suit))

        # Lead suit one-hot
        lead_oh = np.zeros(4, dtype=np.float32)
        if self._lead_suit is not None:
            lead_oh[self._lead_suit] = 1.0
        parts.append(lead_oh)

        # Puntos normalizados
        parts.append(self.points / MAX_POINTS)

        # Progreso
        parts.append(np.array([self.step_count / max(1, self.max_tricks)], dtype=np.float32))

        # Cartas vistas
        parts.append(self.seen_cards)

        return np.concatenate(parts).astype(np.float32)

    def action_mask(self, player_id: int | None = None) -> np.ndarray:
        """Máscara binaria int8 de tamaño HAND_SIZE."""
        pid = player_id if player_id is not None else self.current_player
        mask = np.zeros(HAND_SIZE, dtype=np.int8)
        n = len(self.player_hands[pid])
        mask[:n] = 1
        return mask

    # ──────────────────────────────────────────────────────────────────────
    # Equipos
    # ──────────────────────────────────────────────────────────────────────

    def _is_team_mode(self) -> bool:
        return self.num_players == 4

    def _team_of(self, player_id: int) -> int:
        return player_id % 2

    def _team_scores(self) -> np.ndarray | None:
        if not self._is_team_mode():
            return None
        return np.array(
            [int(self.points[0]) + int(self.points[2]),
             int(self.points[1]) + int(self.points[3])],
            dtype=np.int32,
        )

    # ──────────────────────────────────────────────────────────────────────
    # Recompensa
    # ──────────────────────────────────────────────────────────────────────

    def _compute_reward(
        self,
        acting_player: int,
        before_points: np.ndarray,
        terminated: bool,
    ) -> float:
        reward = 0.0

        if self.reward_shaping:
            delta = float(self.points[acting_player] - before_points[acting_player])
            reward += delta / MAX_POINTS

        if terminated:
            if self._is_team_mode():
                team_pts = self._team_scores()
                t = self._team_of(acting_player)
                my_team_pts = int(team_pts[t])
                if my_team_pts > int(team_pts[1 - t]):
                    reward += 2.0 if my_team_pts >= CAPOT_THRESHOLD else 1.0
                elif my_team_pts == int(team_pts[1 - t]):
                    reward += 0.0
                else:
                    reward -= 1.0
            else:
                my_pts = int(self.points[acting_player])
                max_pts = int(np.max(self.points))
                if my_pts == max_pts and int(np.sum(self.points == max_pts)) == 1:
                    reward += 2.0 if my_pts >= CAPOT_THRESHOLD else 1.0
                elif my_pts < max_pts:
                    reward -= 1.0

        return reward

    # ──────────────────────────────────────────────────────────────────────
    # Info dict
    # ──────────────────────────────────────────────────────────────────────

    def _build_info(self) -> dict:
        team_pts = self._team_scores()
        return {
            "current_player": self.current_player,
            "controlled_players": self.controlled_players,
            "action_mask": self.action_mask(self.current_player),
            "points": team_pts.copy() if self._is_team_mode() else self.points.copy(),
            "player_points": self.points.copy(),
            "team_mode": self._is_team_mode(),
            "teams": ((0, 2), (1, 3)) if self._is_team_mode() else None,
            "team_points": team_pts.copy() if self._is_team_mode() else None,
            "last_trick_winner": self.last_trick_winner,
            "trick_cards": list(self._trick_cards),
            "trump_card": self.trump_card,
            "deck_size": len(self.deck),
        }

    # ──────────────────────────────────────────────────────────────────────
    # API Gymnasium
    # ──────────────────────────────────────────────────────────────────────

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        # Reinicia estado
        self.points[:] = 0
        self.step_count = 0
        self.seen_cards[:] = 0.0
        self.last_played_card = None
        self.last_trick_winner = None
        self._trick_cards = []
        self._lead_suit = None

        # Construye y baraja mazo
        self.deck = [(r, s) for s in SUITS for r in RANKS]
        self.np_random.shuffle(self.deck)

        # Reparte manos
        self.player_hands = [
            [self.deck.pop() for _ in range(HAND_SIZE)] for _ in range(self.num_players)
        ]

        # Carta de triunfo: la última del mazo queda visible en el fondo
        self.trump_card = self.deck.pop()
        self.deck.insert(0, self.trump_card)

        # Jugador inicial aleatorio
        self.current_player = int(self.np_random.integers(0, self.num_players))

        # Avanza hasta que sea el turno de un jugador controlado
        terminated = self._all_hands_empty()
        while not terminated and self.current_player not in self.controlled_players:
            self._play_action(self.current_player, self._bot_action(self.current_player))
            terminated = self._all_hands_empty()

        if self.render_mode in {"human", "ansi"}:
            self._do_render()

        return self._encode_state(self.current_player), self._build_info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self.current_player not in self.controlled_players:
            raise RuntimeError(
                "step() invocado cuando el turno corresponde a un bot."
            )

        acting_player = self.current_player
        before_points = self.points.copy()

        self._play_action(acting_player, int(action))

        terminated = self._all_hands_empty()
        while not terminated and self.current_player not in self.controlled_players:
            self._play_action(self.current_player, self._bot_action(self.current_player))
            terminated = self._all_hands_empty()

        reward = self._compute_reward(acting_player, before_points, terminated)

        if self.render_mode in {"human", "ansi"}:
            self._do_render()

        return (
            self._encode_state(self.current_player),
            reward,
            terminated,
            False,
            self._build_info(),
        )

    # ──────────────────────────────────────────────────────────────────────
    # Render (delega en BriscaRenderer)
    # ──────────────────────────────────────────────────────────────────────

    def _do_render(self):
        out = self.render()
        if self.render_mode == "ansi" and out is not None:
            print(out)

    def render(self):
        if self.render_mode is None:
            gym.logger.warn("render() invocado sin render_mode.")
            return None
        if self.render_mode == "ansi":
            return self._render_ansi()
        if self.render_mode in {"human", "rgb_array"}:
            return self._get_renderer().render(self)
        raise NotImplementedError(f"render_mode '{self.render_mode}' no soportado.")

    def _get_renderer(self):
        if self._renderer is None:
            from briscola_gui import BriscaRenderer
            self._renderer = BriscaRenderer(
                window_size=(1100, 750),
                render_mode=self.render_mode,
                fps=self.metadata["render_fps"],
            )
        return self._renderer

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ──────────────────────────────────────────────────────────────────────
    # Render ANSI (texto)
    # ──────────────────────────────────────────────────────────────────────

    def _render_ansi(self) -> str:
        lines = [
            "╔══════════════════════════════╗",
            f"║  BRISCA  baza {self.step_count:02d}/{self.max_tricks:02d}           ║",
            "╚══════════════════════════════╝",
            f"Triunfo : {card_name(self.trump_card)}",
            f"Mazo    : {len(self.deck)} cartas",
            f"Turno   : jugador {self.current_player}",
            "",
        ]
        if self._trick_cards:
            trick_str = "  ".join(
                f"J{pid}:{card_name(c)}" for pid, c in self._trick_cards
            )
            lines.append(f"Mesa : {trick_str}")
        else:
            lines.append("Mesa : (vacía)")
        lines.append("")
        lines.append("Puntos:")
        if self._is_team_mode():
            tp = self._team_scores()
            lines.append(f"  Equipo 0 (J0,J2): {tp[0]}")
            lines.append(f"  Equipo 1 (J1,J3): {tp[1]}")
        else:
            for pid in range(self.num_players):
                lines.append(f"  J{pid}: {self.points[pid]}")
        lines.append("")
        lines.append("Manos:")
        for pid, hand in enumerate(self.player_hands):
            mark = " ←" if pid == self.current_player else ""
            tag = "[RL]" if pid in self.controlled_players else "[BOT]"
            hand_str = ", ".join(card_name(c) for c in hand) if hand else "(sin cartas)"
            lines.append(f"  J{pid} {tag}: {hand_str}{mark}")
        return "\n".join(lines)