"""
briscola_gui.py
===============
Renderizador Pygame para BriscaEnv.

Diseño: tapete de casino oscuro, cartas ilustradas con palos españoles,
animaciones de carta jugada, indicadores visuales de turno y puntuación.

Importado dinámicamente desde briscola_env.py cuando render_mode != None.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pygame

from card_assets import CardAssets

if TYPE_CHECKING:
    from briscola_env import BriscaEnv

# ── Paleta ────────────────────────────────────────────────────────────────

C_FELT       = (22, 85, 48)      # verde tapete
C_FELT_DARK  = (15, 62, 35)      # bordes / zonas oscuras
C_FELT_LIGHT = (30, 105, 60)     # highlight sutil
C_GOLD       = (212, 175, 55)    # dorado principal
C_GOLD_DARK  = (160, 130, 30)
C_CREAM      = (250, 243, 220)   # fondo de carta
C_CARD_BACK  = (35, 55, 130)     # reverso de carta
C_TEXT_LIGHT = (240, 235, 215)
C_TEXT_DARK  = (40, 30, 15)
C_TRUMP_GLOW = (255, 210, 60)
C_WINNER_HL  = (80, 200, 120)
C_TURN_HL    = (255, 215, 50)

CARD_W, CARD_H = 90, 128
CARD_R = 7   # radio de bordes


# ── Panel de jugador ──────────────────────────────────────────────────────

def draw_player_panel(
    surf: pygame.Surface,
    x: int, y: int,
    w: int, h: int,
    player_id: int,
    is_controlled: bool,
    is_turn: bool,
    points: int,
    font: pygame.font.Font,
    font_small: pygame.font.Font,
    team_mode: bool = False,
) -> None:
    """Dibuja el panel de información de un jugador."""
    panel = pygame.Surface((w, h), pygame.SRCALPHA)

    bg = (0, 0, 0, 100)
    if is_turn:
        bg = (*C_TURN_HL, 40)
    pygame.draw.rect(panel, bg, (0, 0, w, h), border_radius=8)

    border_col = C_TURN_HL if is_turn else (C_GOLD if is_controlled else (120, 120, 120))
    pygame.draw.rect(panel, border_col, (0, 0, w, h), width=2, border_radius=8)

    tag = "🎮 TÚ" if is_controlled else "🤖 BOT"
    if team_mode:
        team = player_id % 2
        tag += f" [E{team}]"

    label = font_small.render(f"J{player_id}  {tag}", True, C_TEXT_LIGHT)
    pts_surf = font.render(f"{points} pts", True, C_GOLD)

    panel.blit(label, (8, 4))
    panel.blit(pts_surf, (8, 4 + label.get_height()))

    if is_turn:
        arrow = font.render("▶", True, C_TURN_HL)
        panel.blit(arrow, (w - arrow.get_width() - 6, h // 2 - arrow.get_height() // 2))

    surf.blit(panel, (x, y))


# ── Renderizador principal ────────────────────────────────────────────────

class BriscaRenderer:
    """Renderizador Pygame desacoplado de BriscaEnv."""

    def __init__(
        self,
        window_size: tuple[int, int] = (1100, 750),
        render_mode: str = "human",
        fps: int = 4,
        assets_dir: str = "assets/cards",
    ):
        self.W, self.H = window_size
        self.render_mode = render_mode
        self.fps = fps
        self._assets_dir = assets_dir

        self._initialized = False
        self.window: pygame.Surface | None = None
        self.clock: pygame.time.Clock | None = None
        self.assets: CardAssets | None = None
        self._font_title: pygame.font.Font | None = None
        self._font_body: pygame.font.Font | None = None
        self._font_small: pygame.font.Font | None = None
        self._font_mono: pygame.font.Font | None = None

        self._anim_card: tuple[int, int] | None = None
        self._anim_alpha = 255

    def _init(self):
        if self._initialized:
            return
        pygame.init()
        pygame.font.init()
        if self.render_mode == "human":
            self.window = pygame.display.set_mode((self.W, self.H))
            pygame.display.set_caption("♠ Brisca ♠")
        self.clock = pygame.time.Clock()

        # ── CardAssets: tamaño base y tamaño escalado al 0.7 ─────────────
        self.assets      = CardAssets(self._assets_dir, card_size=(CARD_W, CARD_H))
        self.assets_small = CardAssets(self._assets_dir, card_size=(
            int(CARD_W * 0.7), int(CARD_H * 0.7)
        ))

        def try_font(names, size, bold=False):
            for name in names:
                try:
                    f = pygame.font.SysFont(name, size, bold=bold)
                    if f:
                        return f
                except Exception:
                    pass
            return pygame.font.Font(None, size)

        self._font_title = try_font(["georgiabold", "garamond", "timesnewroman"], 28, bold=True)
        self._font_body  = try_font(["georgia", "palatino", "timesnewroman"], 22)
        self._font_small = try_font(["georgia", "palatino", "timesnewroman"], 17)
        self._font_mono  = try_font(["consolas", "couriernew", "courier"], 16)

        self._initialized = True

    def render(self, env: "BriscaEnv") -> None | np.ndarray:
        self._init()
        canvas = pygame.Surface((self.W, self.H))
        self._draw(canvas, env)

        if self.render_mode == "human":
            self.window.blit(canvas, (0, 0))
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.fps)
            return None

        return np.transpose(
            np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
        )

    def _draw(self, canvas: pygame.Surface, env: "BriscaEnv"):
        canvas.fill(C_FELT)
        self._draw_table_texture(canvas)
        self._draw_header(canvas, env)
        self._draw_trump(canvas, env)
        self._draw_deck(canvas, env)
        self._draw_trick_zone(canvas, env)
        self._draw_players(canvas, env)
        self._draw_score_bar(canvas, env)
        self._draw_action_hint(canvas, env)

    # ── Textura de tapete ─────────────────────────────────────────────────

    def _draw_table_texture(self, canvas: pygame.Surface):
        for row in range(0, self.H, 30):
            for col in range(0, self.W, 30):
                cx, cy = col + 15, row + 15
                pts = [(cx, cy - 8), (cx + 8, cy), (cx, cy + 8), (cx - 8, cy)]
                pygame.draw.polygon(canvas, C_FELT_DARK, pts, width=1)
        pygame.draw.rect(canvas, C_GOLD_DARK, (0, 0, self.W, self.H), width=4)

    # ── Cabecera ──────────────────────────────────────────────────────────

    def _draw_header(self, canvas: pygame.Surface, env: "BriscaEnv"):
        title = self._font_title.render("✦ BRISCA ✦", True, C_GOLD)
        canvas.blit(title, ((self.W - title.get_width()) // 2, 10))

        baza_txt = self._font_small.render(
            f"Baza  {env.step_count} / {env.max_tricks}", True, C_TEXT_LIGHT
        )
        canvas.blit(baza_txt, (self.W // 2 - baza_txt.get_width() // 2, 42))

    # ── Triunfo ───────────────────────────────────────────────────────────

    def _draw_trump(self, canvas: pygame.Surface, env: "BriscaEnv"):
        from briscola_env import card_name
        lbl = self._font_small.render("TRIUNFO", True, C_GOLD)
        canvas.blit(lbl, (130, 70))

        tr = env.trump_card
        # Halo dorado (igual que antes, pero usando get_trump_glow)
        glow = self.assets.get_trump_glow()
        canvas.blit(glow, (130 - 7, 92 - 7))
        canvas.blit(self.assets.get(tr[0], tr[1], is_trump=True), (130, 92))

        txt = self._font_small.render(card_name(tr), True, C_TEXT_LIGHT)
        canvas.blit(txt, (130, 92 + CARD_H + 4))

    # ── Mazo ──────────────────────────────────────────────────────────────

    def _draw_deck(self, canvas: pygame.Surface, env: "BriscaEnv"):
        deck_x = 20
        deck_y = 92

        lbl = self._font_small.render("MAZO", True, C_TEXT_LIGHT)
        canvas.blit(lbl, (deck_x + (CARD_W - lbl.get_width()) // 2, 70))

        n = len(env.deck)
        if n == 0:
            canvas.blit(self.assets.get_empty(), (deck_x, deck_y))
        else:
            for i in range(min(n, 5)):
                offset = min(n, 5) - i - 1
                pygame.draw.rect(
                    canvas,
                    (20, 60, 35),
                    (deck_x + offset, deck_y + offset, CARD_W, CARD_H),
                    border_radius=CARD_R,
                )
            canvas.blit(self.assets.get_back(), (deck_x, deck_y))

        cnt = self._font_small.render(f"{n} cartas", True, C_TEXT_LIGHT)
        canvas.blit(cnt, (deck_x + (CARD_W - cnt.get_width()) // 2, deck_y + CARD_H + 4))

    # ── Zona de baza ──────────────────────────────────────────────────────

    def _draw_trick_zone(self, canvas: pygame.Surface, env: "BriscaEnv"):
        zone_w = 420
        zone_h = CARD_H + 100
        zone_x = (self.W - zone_w) // 2
        zone_y = (self.H - zone_h) // 2 - 0

        zone_surf = pygame.Surface((zone_w, zone_h), pygame.SRCALPHA)
        pygame.draw.ellipse(zone_surf, (*C_FELT_DARK, 200), (0, 0, zone_w, zone_h))
        pygame.draw.ellipse(zone_surf, (*C_GOLD_DARK, 120), (0, 0, zone_w, zone_h), width=2)
        canvas.blit(zone_surf, (zone_x, zone_y))

        lbl = self._font_small.render("— BAZA EN JUEGO —", True, C_GOLD)
        canvas.blit(lbl, (zone_x + (zone_w - lbl.get_width()) // 2, zone_y + 6))

        trick = env._trick_cards
        n_cards = len(trick)

        if n_cards == 0:
            empty = self._font_small.render("(vacía)", True, (150, 170, 150))
            canvas.blit(empty, (zone_x + (zone_w - empty.get_width()) // 2, zone_y + zone_h // 2))
            return

        total_w = n_cards * CARD_W + (n_cards - 1) * 20
        start_x = zone_x + (zone_w - total_w) // 2
        card_y = zone_y + 55

        trump_suit = env.trump_card[1]
        for i, (pid, card) in enumerate(trick):
            cx = start_x + i * (CARD_W + 20)

            pid_lbl = self._font_small.render(
                f"J{pid} {'🎮' if pid in env.controlled_players else '🤖'}",
                True, C_GOLD,
            )
            canvas.blit(pid_lbl, (cx + (CARD_W - pid_lbl.get_width()) // 2, card_y - 20))

            hl = C_WINNER_HL if (env.last_trick_winner == pid and n_cards == env.num_players) else None
            is_trump = card[1] == trump_suit

            canvas.blit(
                self.assets.get(card[0], card[1], highlight=hl, is_trump=is_trump),
                (cx, card_y),
            )

    # ── Jugadores ─────────────────────────────────────────────────────────

    def _draw_players(self, canvas: pygame.Surface, env: "BriscaEnv"):
        positions = self._player_positions(env.num_players)
        trump_suit = env.trump_card[1]

        for pid in range(env.num_players):
            px, py, orientation = positions[pid]
            hand = env.player_hands[pid]
            is_controlled = pid in env.controlled_players
            is_turn = pid == env.current_player

            draw_player_panel(
                canvas,
                px - 5, py - 55 if orientation == "bottom" else py + int(CARD_H * 0.7) + 8,
                160, 50,
                player_id=pid,
                is_controlled=is_controlled,
                is_turn=is_turn,
                points=int(env.points[pid]),
                font=self._font_body,
                font_small=self._font_small,
                team_mode=env._is_team_mode(),
            )

            # Halo de turno
            if is_turn:
                for i in range(len(hand)):
                    cx = px + i * (int(CARD_W * 0.7) + 8)
                    halo = pygame.Surface((int(CARD_W * 0.7) + 14, int(CARD_H * 0.7) + 14), pygame.SRCALPHA)
                    pygame.draw.rect(halo, (*C_TURN_HL, 60), (0, 0, *halo.get_size()), border_radius=CARD_R + 3)
                    canvas.blit(halo, (cx - 7, py - 7))

            # Cartas de la mano (tamaño 0.7 → assets_small)
            # Solo el jugador 0 (el humano) ve sus cartas boca arriba.
            # Todos los demás — bots, modelos y compañeros — muestran reverso.
            is_human = (pid == 0)
            mask = env.action_mask(pid)
            for i in range(3):
                cx = px + i * (int(CARD_W * 0.7) + 8)
                if i < len(hand):
                    card = hand[i]
                    if is_human:
                        hl = C_TURN_HL if (is_turn and mask[i] == 1) else None
                        canvas.blit(
                            self.assets_small.get(
                                card[0], card[1],
                                highlight=hl,
                                is_trump=(card[1] == trump_suit),
                            ),
                            (cx, py),
                        )
                        if is_turn:
                            idx_surf = self._font_small.render(f"[{i}]", True, C_GOLD)
                            canvas.blit(idx_surf, (
                                cx + int(CARD_W * 0.35) - idx_surf.get_width() // 2,
                                py + int(CARD_H * 0.7) + 2,
                            ))
                    else:
                        canvas.blit(self.assets_small.get_back(), (cx, py))
                else:
                    canvas.blit(self.assets_small.get_empty(), (cx, py))

    def _player_positions(self, num_players: int) -> dict[int, tuple[int, int, str]]:
        hand_w = 3 * int(CARD_W * 0.7) + 2 * 8

        bottom_x = (self.W - hand_w) // 2
        bottom_y = self.H - int(CARD_H * 0.7) - 100

        top_x = (self.W - hand_w) // 2
        top_y = 100

        left_x = 100
        left_y = (self.H - int(CARD_H * 0.7)) // 2

        right_x = self.W - hand_w - 100
        right_y = (self.H - int(CARD_H * 0.7)) // 2

        if num_players == 2:
            return {
                0: (bottom_x, bottom_y, "bottom"),
                1: (top_x, top_y, "top"),
            }
        if num_players == 3:
            return {
                0: (bottom_x, bottom_y, "bottom"),
                1: (left_x, left_y, "left"),
                2: (right_x, right_y, "right"),
            }
        return {
            0: (bottom_x, bottom_y, "bottom"),
            1: (left_x, left_y, "left"),
            2: (top_x, top_y, "top"),
            3: (right_x, right_y, "right"),
        }

    # ── Barra de puntuación ───────────────────────────────────────────────

    def _draw_score_bar(self, canvas: pygame.Surface, env: "BriscaEnv"):
        bar_h = 32
        bar_y = self.H - bar_h - 2

        pygame.draw.rect(canvas, C_FELT_DARK, (4, bar_y, self.W - 8, bar_h), border_radius=6)
        pygame.draw.rect(canvas, C_GOLD_DARK, (4, bar_y, self.W - 8, bar_h), width=1, border_radius=6)

        if env._is_team_mode():
            ts = env._team_scores()
            txt = (
                f"Equipo 0 (J0+J2): {ts[0]} pts    |    "
                f"Equipo 1 (J1+J3): {ts[1]} pts    |    "
                f"Mazo: {len(env.deck)}"
            )
        else:
            parts = [f"J{i}: {int(env.points[i])} pts" for i in range(env.num_players)]
            txt = "   |   ".join(parts) + f"   |   Mazo: {len(env.deck)}"

        s = self._font_small.render(txt, True, C_TEXT_LIGHT)
        canvas.blit(s, (self.W // 2 - s.get_width() // 2, bar_y + (bar_h - s.get_height()) // 2))

    # ── Hint de acción ────────────────────────────────────────────────────

    def _draw_action_hint(self, canvas: pygame.Surface, env: "BriscaEnv"):
        cp = env.current_player
        if cp in env.controlled_players:
            msg = f"Turno: tú (J{cp})  ·  Elige carta con acción 0 / 1 / 2"
            col = C_TURN_HL
        else:
            msg = f"Turno: J{cp} (bot)"
            col = (180, 200, 180)

        hint = self._font_small.render(msg, True, col)
        canvas.blit(hint, (self.W // 2 - hint.get_width() // 2, self.H - 62))

    # ── Cierre ────────────────────────────────────────────────────────────

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            self.window = None
        if pygame.get_init():
            pygame.quit()
        self._initialized = False