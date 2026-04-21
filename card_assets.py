"""
card_assets.py
==============
Gestor de assets de cartas para Pygame.

Carga los PNGs generados por download_assets.py, los escala bajo demanda
y los cachea en memoria. Si los assets no están disponibles, genera una
carta de fallback dibujada con formas básicas.

Uso desde briscola_gui.py
-------------------------
    from card_assets import CardAssets
    assets = CardAssets("assets/cards", card_size=(80, 116))
    surf = assets.get(rank, suit)          # cara
    surf = assets.get_back()               # reverso
    surf = assets.get_empty()              # hueco vacío
"""

from __future__ import annotations

import math
from pathlib import Path
from functools import lru_cache
from typing import Optional

import pygame

# Nombres igual que en download_assets.py
_RANK_NAMES = {
    0: "as", 1: "2", 2: "3", 3: "4", 4: "5",
    5: "6", 6: "7", 7: "sota", 8: "caballo", 9: "rey",
}
_SUIT_NAMES = {0: "oros", 1: "copas", 2: "espadas", 3: "bastos"}
_SUIT_COLORS = {
    0: (200, 140, 20),   # oros - dorado
    1: (180, 50, 50),    # copas - rojo
    2: (50, 80, 180),    # espadas - azul
    3: (60, 130, 60),    # bastos - verde
}
_RANK_SHORT = {
    0: "1", 1: "2", 2: "3", 3: "4", 4: "5",
    5: "6", 6: "7", 7: "10", 8: "11", 9: "12",
}
_SUIT_SYM = {0: "🥇", 1: "🏆", 2: "⚔️", 3: "🌲"}


class CardAssets:
    """Carga, escala y cachea superficies Pygame para cada carta.

    Parámetros
    ----------
    assets_dir : str | Path
        Directorio con los PNGs generados por download_assets.py.
    card_size : tuple[int, int]
        (ancho, alto) deseado para las cartas en la pantalla.
    """

    def __init__(
        self,
        assets_dir: str | Path = "assets/cards",
        card_size: tuple[int, int] = (84, 122),
    ):
        self._dir = Path(assets_dir)
        self.card_size = card_size
        self._cache: dict[tuple, pygame.Surface] = {}
        self._has_assets = self._check_assets()
        self._back_surf: Optional[pygame.Surface] = None
        self._empty_surf: Optional[pygame.Surface] = None

        if not self._has_assets:
            print(
                f"[CardAssets] Assets no encontrados en '{self._dir}'.\n"
                "  Usando cartas de fallback (dibujadas)."
            )

    def _check_assets(self) -> bool:
        """Comprueba si al menos la mitad de los PNGs están presentes."""
        if not self._dir.exists():
            return False
        pngs = list(self._dir.glob("??.png")) + list(self._dir.glob("??_*.png"))
        return len(pngs) >= 20   # al menos la mitad de la baraja

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def get(
        self,
        rank: int,
        suit: int,
        highlight: Optional[tuple[int, int, int]] = None,
        is_trump: bool = False,
        alpha: int = 255,
    ) -> pygame.Surface:
        """Superficie de la cara de una carta, con efectos opcionales."""
        key = (rank, suit, highlight, is_trump, alpha)
        if key not in self._cache:
            base = self._load_face(rank, suit)
            surf = self._apply_effects(base, highlight, is_trump, alpha)
            self._cache[key] = surf
        return self._cache[key]

    def get_back(self) -> pygame.Surface:
        """Superficie del reverso de carta."""
        if self._back_surf is None:
            self._back_surf = self._load_back()
        return self._back_surf

    def get_empty(self) -> pygame.Surface:
        """Superficie de hueco vacío (placeholder)."""
        if self._empty_surf is None:
            self._empty_surf = self._make_empty()
        return self._empty_surf

    def get_trump_glow(self) -> pygame.Surface:
        """Superficie de halo dorado para triunfo (más grande que la carta)."""
        w, h = self.card_size
        pw, ph = w + 14, h + 14
        glow = pygame.Surface((pw, ph), pygame.SRCALPHA)
        pygame.draw.rect(glow, (212, 175, 55, 80), (0, 0, pw, ph), border_radius=10)
        return glow

    def invalidate_effects_cache(self) -> None:
        """Limpia entradas con efectos pero mantiene las bases."""
        to_del = [k for k in self._cache if k[2] is not None or k[3] or k[4] < 255]
        for k in to_del:
            del self._cache[k]

    # ------------------------------------------------------------------
    # Carga de archivos
    # ------------------------------------------------------------------

    def _png_path(self, rank: int, suit: int) -> Path:
        return self._dir / f"{rank:02d}_{_RANK_NAMES[rank]}_{_SUIT_NAMES[suit]}.png"

    def _load_face(self, rank: int, suit: int) -> pygame.Surface:
        key = (rank, suit, None, False, 255)
        if key in self._cache:
            return self._cache[key]

        if self._has_assets:
            path = self._png_path(rank, suit)
            if path.exists():
                raw = pygame.image.load(str(path)).convert_alpha()
                surf = pygame.transform.smoothscale(raw, self.card_size)
                self._cache[key] = surf
                return surf

        # Fallback dibujado
        surf = self._draw_fallback(rank, suit)
        self._cache[key] = surf
        return surf

    def _load_back(self) -> pygame.Surface:
        back_path = self._dir / "back.png"
        if back_path.exists():
            raw = pygame.image.load(str(back_path)).convert_alpha()
            return pygame.transform.smoothscale(raw, self.card_size)
        return self._draw_fallback_back()

    # ------------------------------------------------------------------
    # Efectos visuales
    # ------------------------------------------------------------------

    def _apply_effects(
        self,
        base: pygame.Surface,
        highlight: Optional[tuple[int, int, int]],
        is_trump: bool,
        alpha: int,
    ) -> pygame.Surface:
        """Aplica borde coloreado y/o transparencia."""
        w, h = self.card_size
        result = base.copy()

        # Borde de highlight (turno o triunfo)
        if highlight or is_trump:
            col = highlight if highlight else (212, 175, 55)
            bw = 3 if is_trump else 2
            pygame.draw.rect(result, col, (0, 0, w, h), width=bw, border_radius=7)

        if alpha < 255:
            result.set_alpha(alpha)

        return result

    # ------------------------------------------------------------------
    # Fallback: carta dibujada con formas básicas
    # ------------------------------------------------------------------

    def _draw_fallback(self, rank: int, suit: int) -> pygame.Surface:
        """Carta de fallback cuando no hay assets PNG."""
        w, h = self.card_size
        surf = pygame.Surface((w, h), pygame.SRCALPHA)

        # Fondo blanco crema
        pygame.draw.rect(surf, (250, 245, 230), (0, 0, w, h), border_radius=7)
        pygame.draw.rect(surf, (160, 150, 130), (0, 0, w, h), width=1, border_radius=7)

        col = _SUIT_COLORS[suit]
        sym = _SUIT_SYM[suit]
        rank_txt = _RANK_SHORT[rank]

        try:
            f_big = pygame.font.SysFont("segoeuisymbol,freesans,dejavusans", max(10, w // 4), bold=True)
            f_sm  = pygame.font.SysFont("segoeuisymbol,freesans,dejavusans", max(8, w // 6))
            f_center = pygame.font.SysFont("segoeuisymbol,freesans,dejavusans", max(14, w // 3), bold=True)
        except Exception:
            f_big = pygame.font.Font(None, max(12, w // 3))
            f_sm  = pygame.font.Font(None, max(10, w // 5))
            f_center = f_big

        r_s = f_big.render(rank_txt, True, col)
        s_s = f_sm.render(sym, True, col)
        surf.blit(r_s, (4, 3))
        surf.blit(s_s, (4, 3 + r_s.get_height()))

        r_flip = pygame.transform.rotate(r_s, 180)
        s_flip = pygame.transform.rotate(s_s, 180)
        surf.blit(r_flip, (w - r_flip.get_width() - 4, h - r_flip.get_height() - 3))
        surf.blit(s_flip, (w - s_flip.get_width() - 4, h - r_flip.get_height() - s_flip.get_height() - 3))

        c_s = f_center.render(sym, True, col)
        surf.blit(c_s, ((w - c_s.get_width()) // 2, (h - c_s.get_height()) // 2))

        return surf

    def _draw_fallback_back(self) -> pygame.Surface:
        """Reverso compatible con draw_card(): patrón de rombos y bordes dorados."""
        w, h = self.card_size
        surf = pygame.Surface((w, h), pygame.SRCALPHA)

        # Colores equivalentes
        C_CARD_BACK = (28, 48, 120)      # mismo azul oscuro que ya usas
        C_GOLD = (212, 175, 55)          # borde dorado
        PATTERN = (50, 75, 160)          # rombos azul claro

        # Fondo
        pygame.draw.rect(surf, C_CARD_BACK, (0, 0, w, h), border_radius=7)

        # Patrón de rombos pequeños
        for dy in range(0, h, 14):
            for dx in range(0, w, 14):
                cx, cy = dx + 7, dy + 7
                pts = [
                    (cx, cy - 5),
                    (cx + 5, cy),
                    (cx, cy + 5),
                    (cx - 5, cy)
                ]
                pygame.draw.polygon(surf, PATTERN, pts)

        # Borde exterior dorado
        pygame.draw.rect(surf, C_GOLD, (0, 0, w, h), width=2, border_radius=7)

        return surf

    def _make_empty(self) -> pygame.Surface:
        """Placeholder para hueco vacío."""
        w, h = self.card_size
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(surf, (0, 0, 0, 50), (0, 0, w, h), border_radius=7)
        pygame.draw.rect(surf, (80, 130, 80, 90), (0, 0, w, h), width=1, border_radius=7)
        return surf
        
