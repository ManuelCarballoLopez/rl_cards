"""
train_drqn.py
=============
Bucle de entrenamiento DRQN para BriscaEnv 1v1.

Idéntico en estructura a train_dqn.py para facilitar la comparación,
con las diferencias propias de DRQN:
  - store_step / end_episode en vez de store
  - reset_hidden() al inicio de cada episodio
  - buffer mínimo en episodios, no en transiciones

Uso
---
    python train_drqn.py
    python train_drqn.py --episodes 100000 --bot curriculum
    python train_drqn.py --resume checkpoints/drqn_ep50000.pt
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np

from briscola_env import BriscaEnv, HAND_SIZE, TOTAL_CARDS
from drqn_agent import DRQNAgent, DRQNConfig

OBS_DIM_2P = BriscaEnv(num_players=2).observation_space.shape[0]  # 82


# ── Evaluación ────────────────────────────────────────────────────────────

def evaluate(
    agent: DRQNAgent,
    opponent_policy: str = "random",
    n_episodes: int = 200,
    seed_offset: int = 90000,
) -> dict:
    """Evalúa el agente en modo determinista."""
    agent.set_eval_mode()
    wins = draws = losses = 0
    total_points: list[float] = []
    total_rewards: list[float] = []

    env = BriscaEnv(
        num_players=2,
        controlled_players=(0,),
        opponent_policy=opponent_policy,
        reward_shaping=False,
        seed=seed_offset,
    )

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed_offset + ep)
        agent.reset_hidden()   # ← diferencia clave respecto a DQN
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
        "win_rate":    wins   / n_episodes,
        "draw_rate":   draws  / n_episodes,
        "loss_rate":   losses / n_episodes,
        "mean_points": float(np.mean(total_points)),
        "mean_reward": float(np.mean(total_rewards)),
    }


# ── Entrenamiento ─────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = DRQNConfig(
        encoder_sizes=[128],
        lstm_hidden=128,
        seq_len=16,
        buffer_episodes=2_000,
        batch_size=32,
        min_episodes=100,
        lr=1e-3,
        gamma=0.99,
        tau=0.005,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=50_000,
        device=args.device,
    )

    agent = DRQNAgent(obs_dim=OBS_DIM_2P, n_actions=HAND_SIZE, cfg=cfg)
    start_ep = 0

    if args.resume:
        print(f"Cargando checkpoint: {args.resume}")
        agent.load(args.resume)
        start_ep = int(Path(args.resume).stem.split("ep")[-1])
        print(f"Reanudando desde episodio {start_ep}")

    writer = None
    if args.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=str(out_dir / "tb"))
            print(f"TensorBoard activo: {out_dir / 'tb'}")
        except ImportError:
            print("TensorBoard no disponible.")

    current_opponent = args.bot if args.bot != "curriculum" else "random"
    curriculum_promoted = current_opponent != "random"

    def make_env(opponent: str) -> BriscaEnv:
        return BriscaEnv(
            num_players=2,
            controlled_players=(0,),
            opponent_policy=opponent,
            reward_shaping=not args.no_shaping,
        )

    env = make_env(current_opponent)

    window = 500
    recent_rewards:  deque[float] = deque(maxlen=window)
    recent_wins:     deque[int]   = deque(maxlen=window)
    recent_losses_v: deque[float] = deque(maxlen=200)

    best_win_rate = 0.0
    t0 = time.time()

    print(f"\n{'='*62}")
    print(f"  DRQN Brisca 1v1")
    print(f"  Episodios   : {args.episodes:,}")
    print(f"  Oponente    : {current_opponent}")
    print(f"  LSTM hidden : {cfg.lstm_hidden}  seq_len={cfg.seq_len}")
    print(f"  Dispositivo : {agent.device}")
    print(f"  Salida      : {out_dir}/")
    print(f"{'='*62}\n")

    for ep in range(start_ep, start_ep + args.episodes):
        obs, info = env.reset()
        agent.reset_hidden()       # ← resetear estado LSTM al inicio del episodio
        ep_reward = 0.0

        while True:
            action = agent.select_action(obs, info["action_mask"])
            next_obs, reward, terminated, _, next_info = env.step(action)

            agent.store_step(
                obs, action, reward, next_obs, terminated,
                next_info["action_mask"],
            )

            obs = next_obs
            info = next_info
            ep_reward += reward

            if terminated:
                pts = int(info["player_points"][0])
                rival = int(info["player_points"][1])
                recent_rewards.append(ep_reward)
                recent_wins.append(1 if pts > rival else 0)
                break

        # Cierra el episodio en el buffer (necesario para DRQN)
        agent.end_episode()

        # Actualización tras cada episodio
        updated = agent.update()
        if updated:
            recent_losses_v.append(agent.last_loss)

        # Currículo
        if (
            args.bot == "curriculum"
            and not curriculum_promoted
            and len(recent_wins) == window
            and np.mean(recent_wins) >= args.curriculum_threshold
        ):
            print(f"\n  ▶  Currículo: wr={np.mean(recent_wins):.1%} "
                  f"→ promoviendo a GREEDY (ep {ep})\n")
            env.close()
            current_opponent = "greedy"
            env = make_env(current_opponent)
            curriculum_promoted = True

        # Log
        if (ep + 1) % args.log_freq == 0:
            wr  = float(np.mean(recent_wins))    if recent_wins    else 0.0
            mr  = float(np.mean(recent_rewards)) if recent_rewards else 0.0
            ml  = float(np.mean(recent_losses_v)) if recent_losses_v else 0.0
            elapsed = time.time() - t0
            eps_s = (ep - start_ep + 1) / elapsed

            print(
                f"ep {ep+1:>7,} | "
                f"wr {wr:.2%} | "
                f"r̄ {mr:+.3f} | "
                f"loss {ml:.4f} | "
                f"ε {agent.epsilon:.3f} | "
                f"buf {len(agent.buffer):>5} ep | "
                f"opp {current_opponent[:4]} | "
                f"{eps_s:.0f} ep/s"
            )

            if writer:
                writer.add_scalar("train/win_rate",    wr,  ep)
                writer.add_scalar("train/mean_reward", mr,  ep)
                writer.add_scalar("train/loss",        ml,  ep)
                writer.add_scalar("train/epsilon",     agent.epsilon, ep)

        # Evaluación
        if (ep + 1) % args.eval_freq == 0:
            m_rnd = evaluate(agent, "random", n_episodes=300)
            m_grd = evaluate(agent, "greedy", n_episodes=300)

            print(
                f"\n  ── Eval ep {ep+1:,} ──────────────────────────────\n"
                f"  vs random : wr={m_rnd['win_rate']:.2%}  "
                f"pts={m_rnd['mean_points']:.1f}\n"
                f"  vs greedy : wr={m_grd['win_rate']:.2%}  "
                f"pts={m_grd['mean_points']:.1f}\n"
            )

            if writer:
                writer.add_scalar("eval/wr_vs_random",  m_rnd["win_rate"], ep)
                writer.add_scalar("eval/wr_vs_greedy",  m_grd["win_rate"], ep)
                writer.add_scalar("eval/pts_vs_random", m_rnd["mean_points"], ep)
                writer.add_scalar("eval/pts_vs_greedy", m_grd["mean_points"], ep)

            if m_grd["win_rate"] > best_win_rate:
                best_win_rate = m_grd["win_rate"]
                best_path = str(out_dir / "drqn_best.pt")
                agent.save(best_path)
                print(f"  ★  Nuevo mejor: wr_greedy={best_win_rate:.2%} → {best_path}\n")

        # Checkpoint periódico
        if (ep + 1) % args.save_freq == 0:
            agent.save(str(out_dir / f"drqn_ep{ep+1}.pt"))

    env.close()
    final = str(out_dir / "drqn_final.pt")
    agent.save(final)
    print(f"\nEntrenamiento completado. Modelo: {final}")
    print(f"Mejor win rate vs greedy: {best_win_rate:.2%}")
    if writer:
        writer.close()


# ── CLI ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entrenamiento DRQN para Brisca 1v1")
    p.add_argument("--episodes",   type=int,   default=100_000)
    p.add_argument("--bot",        type=str,   default="curriculum",
                   choices=["random", "greedy", "curriculum"])
    p.add_argument("--curriculum-threshold", type=float, default=0.60)
    p.add_argument("--no-shaping", action="store_true")
    p.add_argument("--device",     type=str,   default="auto")
    p.add_argument("--out",        type=str,   default="checkpoints")
    p.add_argument("--resume",     type=str,   default=None)
    p.add_argument("--log-freq",   type=int,   default=500)
    p.add_argument("--eval-freq",  type=int,   default=5_000)
    p.add_argument("--save-freq",  type=int,   default=10_000)
    p.add_argument("--tensorboard", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())