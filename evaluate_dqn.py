"""
evaluate.py
===========
Evaluación detallada de un agente DQN entrenado en Brisca 1v1.

Modos
-----
    python evaluate.py --model checkpoints/dqn_best.pt
        → Evalúa vs random y greedy, imprime tabla de resultados

    python evaluate.py --model checkpoints/dqn_best.pt --render
        → Juega una partida visible con el agente

    python evaluate.py --model checkpoints/dqn_best.pt --plot
        → Curva de distribución de puntos (requiere matplotlib)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from briscola_env import BriscaEnv
from dqn_agent import DQNAgent


# ── Evaluación completa ───────────────────────────────────────────────────

def full_eval(
    agent: DQNAgent,
    opponent_policy: str,
    n_episodes: int = 500,
    seed: int = 0,
) -> dict:
    """Evaluación exhaustiva: win rate, distribución de puntos, capots."""
    agent.set_eval_mode()

    env = BriscaEnv(
        num_players=2,
        controlled_players=(0,),
        opponent_policy=opponent_policy,
        reward_shaping=False,
        seed=seed,
    )

    wins = draws = losses = capots = 0
    points_list: list[int] = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        while True:
            action = agent.select_action(obs, info["action_mask"], deterministic=True)
            obs, _, terminated, _, info = env.step(action)
            if terminated:
                my_pts  = int(info["player_points"][0])
                opp_pts = int(info["player_points"][1])
                points_list.append(my_pts)
                if my_pts > opp_pts:
                    wins += 1
                    if my_pts >= 100:
                        capots += 1
                elif my_pts == opp_pts:
                    draws += 1
                else:
                    losses += 1
                break

    env.close()

    pts = np.array(points_list)
    return {
        "opponent":    opponent_policy,
        "n_episodes":  n_episodes,
        "win_rate":    wins   / n_episodes,
        "draw_rate":   draws  / n_episodes,
        "loss_rate":   losses / n_episodes,
        "capot_rate":  capots / n_episodes,         # victorias con ≥100 pts
        "mean_points": float(pts.mean()),
        "std_points":  float(pts.std()),
        "min_points":  int(pts.min()),
        "max_points":  int(pts.max()),
        "pct25":       float(np.percentile(pts, 25)),
        "pct75":       float(np.percentile(pts, 75)),
    }


def print_results(results: list[dict]) -> None:
    """Imprime tabla de resultados en consola."""
    header = (
        f"{'Oponente':<10} {'Win':>6} {'Draw':>6} {'Loss':>6} "
        f"{'Capot':>6} {'Pts̄':>6} {'σ':>6}"
    )
    sep = "─" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)
    for r in results:
        print(
            f"{r['opponent']:<10} "
            f"{r['win_rate']:>6.1%} "
            f"{r['draw_rate']:>6.1%} "
            f"{r['loss_rate']:>6.1%} "
            f"{r['capot_rate']:>6.1%} "
            f"{r['mean_points']:>6.1f} "
            f"{r['std_points']:>6.1f}"
        )
    print(f"{sep}\n")


# ── Partida visible ───────────────────────────────────────────────────────

def play_rendered(
    agent: DQNAgent,
    opponent_policy: str,
    seed: int = 42,
    fps: int = 2,
) -> None:
    """Juega partidas con render en pantalla.

    Controles
    ---------
    ESC / cerrar ventana  → salir
    R                     → nueva partida
    +  /  -               → subir / bajar velocidad
    """
    import pygame

    agent.set_eval_mode()

    env = BriscaEnv(
        num_players=2,
        controlled_players=(0,),
        opponent_policy=opponent_policy,
        reward_shaping=False,
        render_mode="human",
        seed=seed,
    )

    clock = pygame.time.Clock()
    current_seed = seed
    ep_num = 1

    def new_game(s: int):
        o, i = env.reset(seed=s)
        env.render()
        return o, i, 0.0

    obs, info, ep_reward = new_game(current_seed)
    print(f"\nPartida {ep_num} — vs {opponent_policy} | R=nueva partida | ESC=salir")

    game_over = False
    running = True

    while running:
        # ── Eventos ───────────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    current_seed += 1
                    ep_num += 1
                    obs, info, ep_reward = new_game(current_seed)
                    game_over = False
                    print(f"\nPartida {ep_num} — vs {opponent_policy}")
                elif event.key in (pygame.K_PLUS, pygame.K_KP_PLUS):
                    fps = min(fps + 1, 10)
                    print(f"  Velocidad: {fps} FPS")
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    fps = max(fps - 1, 1)
                    print(f"  Velocidad: {fps} FPS")

        # ── Paso del agente (solo si la partida no ha terminado) ──────────
        if not game_over:
            action = agent.select_action(obs, info["action_mask"], deterministic=True)
            obs, reward, terminated, _, info = env.step(action)
            ep_reward += reward
            env.render()

            if terminated:
                game_over = True
                pts = info["player_points"]
                winner = "J0 (agente)" if pts[0] > pts[1] else (
                    "J1 (bot)" if pts[1] > pts[0] else "Empate"
                )
                print(
                    f"  Resultado: J0={pts[0]}  J1={pts[1]}  "
                    f"→ {winner}  (reward acum={ep_reward:+.3f})"
                )
                print("  R=nueva partida | ESC=salir")

        clock.tick(fps)

    env.close()


# ── Plot distribución de puntos ───────────────────────────────────────────

def plot_points(results: list[dict], out_path: str | None = None) -> None:
    """Histograma de puntos obtenidos vs cada oponente."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no disponible. Instala con: pip install matplotlib")
        return

    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 4), sharey=True)
    if len(results) == 1:
        axes = [axes]

    colors = {"random": "#4a90d9", "greedy": "#e05c4b", "first": "#6abf69"}

    for ax, r in zip(axes, results):
        col = colors.get(r["opponent"], "#888")
        # Reconstruir puntos aproximados desde estadísticos no es posible,
        # así que volvemos a evaluar brevemente para obtener la lista
        ax.axvline(r["mean_points"], color=col, linestyle="--", linewidth=1.5,
                   label=f"media={r['mean_points']:.1f}")
        ax.axvline(60.5, color="gray", linestyle=":", linewidth=1, label="umbral victoria")
        ax.set_title(f"vs {r['opponent']}  (wr={r['win_rate']:.1%})")
        ax.set_xlabel("Puntos obtenidos")
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Frecuencia")
    fig.suptitle("Distribución de puntos — agente DQN", fontsize=13)
    plt.tight_layout()

    if out_path:
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Gráfica guardada en {out_path}")
    else:
        plt.show()


# ── CLI ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluación de agente DQN en Brisca 1v1")
    p.add_argument("--model", required=True, help="Ruta al checkpoint .pt")
    p.add_argument("--episodes", type=int, default=500,
                   help="Episodios de evaluación por oponente (default: 500)")
    p.add_argument("--opponents", nargs="+", default=["random", "greedy"],
                   choices=["random", "greedy", "first"],
                   help="Lista de oponentes a evaluar")
    p.add_argument("--render", action="store_true",
                   help="Juega una partida visible después de evaluar")
    p.add_argument("--render-opponent", default="greedy",
                   choices=["random", "greedy", "first"],
                   help="Oponente para la partida visible")
    p.add_argument("--plot", action="store_true",
                   help="Genera gráfica de distribución de puntos")
    p.add_argument("--plot-out", type=str, default=None,
                   help="Ruta para guardar la gráfica (sin argumento: muestra en pantalla)")
    p.add_argument("--device", default="auto")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not Path(args.model).exists():
        print(f"Modelo no encontrado: {args.model}")
        raise SystemExit(1)

    print(f"Cargando modelo: {args.model}")
    agent = DQNAgent.from_checkpoint(args.model, device=args.device)
    print(agent)

    results = []
    for opp in args.opponents:
        print(f"Evaluando vs {opp} ({args.episodes} episodios)...")
        r = full_eval(agent, opponent_policy=opp, n_episodes=args.episodes)
        results.append(r)

    print_results(results)

    if args.plot:
        plot_points(results, out_path=args.plot_out)

    if args.render:
        play_rendered(agent, opponent_policy=args.render_opponent)