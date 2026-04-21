"""
train_dqn.py
============
Bucle de entrenamiento DQN para BriscaEnv 1v1.

Características
---------------
- Currículo automático: empieza contra bot random, pasa a greedy cuando
  el win rate supera un umbral configurable.
- Logging por consola y opcionalmente a TensorBoard / W&B.
- Checkpoints periódicos y guardado del mejor modelo.
- Evaluación intercalada cada N episodios.

Uso
---
    python train_dqn.py
    python train_dqn.py --episodes 200000 --bot greedy --no-shaping
    python train_dqn.py --resume checkpoints/dqn_ep50000.pt
"""

from __future__ import annotations

import argparse
import os
import time
from collections import deque
from pathlib import Path

import numpy as np

from briscola_env import BriscaEnv, HAND_SIZE, TOTAL_CARDS
from dqn_agent import DQNAgent, DQNConfig


# ── Dimensión de observación para 2 jugadores ─────────────────────────────
# 3×7 (mano) + 1×7 (mesa) + 7 (triunfo) + 4 (lead_suit) + 2 (puntos) + 1 (progreso) + 40 (vistas)
OBS_DIM_2P = BriscaEnv(num_players=2).observation_space.shape[0]  # 82


# ── Evaluación ────────────────────────────────────────────────────────────

def evaluate(
    agent: DQNAgent,
    opponent_policy: str = "random",
    n_episodes: int = 200,
    seed_offset: int = 90000,
) -> dict:
    """Evalúa el agente en modo determinista.

    Retorna
    -------
    dict con win_rate, draw_rate, loss_rate, mean_points, mean_reward
    """
    agent.set_eval_mode()
    wins = draws = losses = 0
    total_points: list[float] = []
    total_rewards: list[float] = []

    env = BriscaEnv(
        num_players=2,
        controlled_players=(0,),
        opponent_policy=opponent_policy,
        reward_shaping=False,   # reward limpio para evaluar
        seed=seed_offset,
    )

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed_offset + ep)
        ep_reward = 0.0
        while True:
            action = agent.select_action(obs, info["action_mask"], deterministic=True)
            obs, reward, terminated, _, info = env.step(action)
            ep_reward += reward
            if terminated:
                pts = int(info["player_points"][0])
                total_points.append(pts)
                total_rewards.append(ep_reward)
                if pts > int(info["player_points"][1]):
                    wins += 1
                elif pts == int(info["player_points"][1]):
                    draws += 1
                else:
                    losses += 1
                break

    env.close()
    agent.set_train_mode()

    return {
        "win_rate":   wins   / n_episodes,
        "draw_rate":  draws  / n_episodes,
        "loss_rate":  losses / n_episodes,
        "mean_points": float(np.mean(total_points)),
        "mean_reward": float(np.mean(total_rewards)),
    }


# ── Bucle de entrenamiento ────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Configuración ─────────────────────────────────────────────────────
    cfg = DQNConfig(
        hidden_sizes=[256, 256],
        buffer_size=50_000,
        batch_size=128,
        min_buffer_size=1_000,
        lr=1e-3,
        gamma=0.99,
        tau=0.005,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=50_000,
        device=args.device,
    )

    # ── Agente ────────────────────────────────────────────────────────────
    agent = DQNAgent(obs_dim=OBS_DIM_2P, n_actions=HAND_SIZE, cfg=cfg)
    start_ep = 0

    if args.resume:
        print(f"Cargando checkpoint: {args.resume}")
        agent.load(args.resume)
        start_ep = int(Path(args.resume).stem.split("ep")[-1])
        print(f"Reanudando desde episodio {start_ep}")

    # ── TensorBoard opcional ──────────────────────────────────────────────
    writer = None
    if args.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=str(out_dir / "tb"))
            print(f"TensorBoard activo: {out_dir / 'tb'}")
        except ImportError:
            print("TensorBoard no disponible, se omite.")

    # ── Currículo ─────────────────────────────────────────────────────────
    # Empieza contra random; cambia a greedy cuando win_rate > umbral
    current_opponent = args.bot if args.bot != "curriculum" else "random"
    curriculum_promoted = current_opponent != "random"

    # ── Entorno de entrenamiento ──────────────────────────────────────────
    def make_env(opponent: str) -> BriscaEnv:
        return BriscaEnv(
            num_players=2,
            controlled_players=(0,),
            opponent_policy=opponent,
            reward_shaping=not args.no_shaping,
        )

    env = make_env(current_opponent)

    # ── Métricas de ventana deslizante ────────────────────────────────────
    window = 500
    recent_rewards: deque[float]  = deque(maxlen=window)
    recent_wins:    deque[int]    = deque(maxlen=window)
    recent_losses_val: deque[float] = deque(maxlen=200)

    best_win_rate = 0.0
    t0 = time.time()

    print(f"\n{'='*60}")
    print(f"  DQN Brisca 1v1")
    print(f"  Episodios  : {args.episodes:,}")
    print(f"  Oponente   : {current_opponent}")
    print(f"  Dispositivo: {agent.device}")
    print(f"  Obs dim    : {OBS_DIM_2P}")
    print(f"  Salida     : {out_dir}/")
    print(f"{'='*60}\n")

    for ep in range(start_ep, start_ep + args.episodes):
        obs, info = env.reset()
        ep_reward = 0.0

        # ── Episodio ──────────────────────────────────────────────────────
        while True:
            action = agent.select_action(obs, info["action_mask"])
            next_obs, reward, terminated, _, next_info = env.step(action)

            agent.store(
                obs, action, reward, next_obs, terminated,
                next_info["action_mask"],
            )
            updated = agent.update()
            if updated:
                recent_losses_val.append(agent.last_loss)

            obs = next_obs
            info = next_info
            ep_reward += reward

            if terminated:
                pts = int(info["player_points"][0])
                rival_pts = int(info["player_points"][1])
                recent_rewards.append(ep_reward)
                recent_wins.append(1 if pts > rival_pts else 0)
                break

        # ── Currículo: promoción a greedy ─────────────────────────────────
        if (
            args.bot == "curriculum"
            and not curriculum_promoted
            and len(recent_wins) == window
            and np.mean(recent_wins) >= args.curriculum_threshold
        ):
            print(f"\n  ▶  Currículo: win rate {np.mean(recent_wins):.1%} "
                  f"→ promoviendo a oponente GREEDY (ep {ep})\n")
            env.close()
            current_opponent = "greedy"
            env = make_env(current_opponent)
            curriculum_promoted = True

        # ── Log periódico ─────────────────────────────────────────────────
        if (ep + 1) % args.log_freq == 0:
            wr   = float(np.mean(recent_wins))   if recent_wins   else 0.0
            mr   = float(np.mean(recent_rewards)) if recent_rewards else 0.0
            ml   = float(np.mean(recent_losses_val)) if recent_losses_val else 0.0
            elapsed = time.time() - t0
            eps_per_s = (ep - start_ep + 1) / elapsed

            print(
                f"ep {ep+1:>7,} | "
                f"wr {wr:.2%} | "
                f"r̄ {mr:+.3f} | "
                f"loss {ml:.4f} | "
                f"ε {agent.epsilon:.3f} | "
                f"buf {len(agent.buffer):>6,} | "
                f"opp {current_opponent[:4]} | "
                f"{eps_per_s:.0f} ep/s"
            )

            if writer:
                writer.add_scalar("train/win_rate",    wr,  ep)
                writer.add_scalar("train/mean_reward", mr,  ep)
                writer.add_scalar("train/loss",        ml,  ep)
                writer.add_scalar("train/epsilon",     agent.epsilon, ep)

        # ── Evaluación periódica ──────────────────────────────────────────
        if (ep + 1) % args.eval_freq == 0:
            metrics_rnd = evaluate(agent, opponent_policy="random",  n_episodes=300)
            metrics_grd = evaluate(agent, opponent_policy="greedy",  n_episodes=300)

            print(
                f"\n  ── Eval ep {ep+1:,} ──────────────────────────────\n"
                f"  vs random : wr={metrics_rnd['win_rate']:.2%}  "
                f"pts={metrics_rnd['mean_points']:.1f}\n"
                f"  vs greedy : wr={metrics_grd['win_rate']:.2%}  "
                f"pts={metrics_grd['mean_points']:.1f}\n"
            )

            if writer:
                writer.add_scalar("eval/wr_vs_random", metrics_rnd["win_rate"], ep)
                writer.add_scalar("eval/wr_vs_greedy", metrics_grd["win_rate"], ep)
                writer.add_scalar("eval/pts_vs_random", metrics_rnd["mean_points"], ep)
                writer.add_scalar("eval/pts_vs_greedy", metrics_grd["mean_points"], ep)

            # Guarda el mejor modelo (vs greedy, más exigente)
            if metrics_grd["win_rate"] > best_win_rate:
                best_win_rate = metrics_grd["win_rate"]
                best_path = str(out_dir / "dqn_best.pt")
                agent.save(best_path)
                print(f"  ★  Nuevo mejor modelo: wr_greedy={best_win_rate:.2%} → {best_path}\n")

        # ── Checkpoint periódico ──────────────────────────────────────────
        if (ep + 1) % args.save_freq == 0:
            ckpt_path = str(out_dir / f"dqn_ep{ep+1}.pt")
            agent.save(ckpt_path)

    # ── Final ─────────────────────────────────────────────────────────────
    env.close()
    final_path = str(out_dir / "dqn_final.pt")
    agent.save(final_path)
    print(f"\nEntrenamiento completado. Modelo final: {final_path}")
    print(f"Mejor win rate vs greedy: {best_win_rate:.2%}")

    if writer:
        writer.close()


# ── CLI ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entrenamiento DQN para Brisca 1v1")

    p.add_argument("--episodes",   type=int,   default=100_000,
                   help="Número total de episodios (default: 100 000)")
    p.add_argument("--bot",        type=str,   default="curriculum",
                   choices=["random", "greedy", "curriculum"],
                   help="Oponente: random | greedy | curriculum (default)")
    p.add_argument("--curriculum-threshold", type=float, default=0.60,
                   help="Win rate para promover de random a greedy (default: 0.60)")
    p.add_argument("--no-shaping", action="store_true",
                   help="Desactiva reward shaping incremental")
    p.add_argument("--device",     type=str,   default="auto",
                   help="Dispositivo PyTorch: auto | cpu | cuda | mps")
    p.add_argument("--out",        type=str,   default="checkpoints",
                   help="Directorio de salida para checkpoints")
    p.add_argument("--resume",     type=str,   default=None,
                   help="Ruta a un checkpoint para reanudar entrenamiento")
    p.add_argument("--log-freq",   type=int,   default=500,
                   help="Frecuencia de log en consola (episodios)")
    p.add_argument("--eval-freq",  type=int,   default=5_000,
                   help="Frecuencia de evaluación (episodios)")
    p.add_argument("--save-freq",  type=int,   default=10_000,
                   help="Frecuencia de checkpoint periódico (episodios)")
    p.add_argument("--tensorboard", action="store_true",
                   help="Activa logging a TensorBoard")

    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())