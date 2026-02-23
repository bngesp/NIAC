"""Entry point for running NIAC prototype simulations."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict

from niac_prototype.environment.number_game import NumberGameModel
from niac_prototype.utils.metrics import EpisodeMetrics, MetricsSink

DEFAULT_CONFIG: Dict[str, Any] = {
    "num_agents": 3,
    "episodes": 5,
    "communication_rounds": 2,
    "latent_dim": 128,
    "seed": 42,
}


def load_config(path: Path | None) -> Dict[str, Any]:
    if path is None or not path.exists():
        return dict(DEFAULT_CONFIG)
    try:
        import yaml  # type: ignore
    except ImportError:
        print("PyYAML indisponible, configuration par défaut utilisée.", file=sys.stderr)
        return dict(DEFAULT_CONFIG)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    config = dict(DEFAULT_CONFIG)
    config.update(data.get("simulation", {}))
    return config


def simulate_variant(mode: str, config: Dict[str, Any]) -> MetricsSink:
    metrics = MetricsSink()
    seed = config.get("seed")
    for episode_idx in range(config["episodes"]):
        episode_seed = None if seed is None else seed + episode_idx
        model = NumberGameModel(
            num_agents=config["num_agents"],
            mode=mode,
            latent_dim=config["latent_dim"],
            seed=episode_seed,
        )
        start = time.perf_counter()
        for _ in range(config["communication_rounds"]):
            model.step()
            if model.episode_over:
                break
        duration = time.perf_counter() - start
        guesses = model.current_guesses
        success = any(value == model.true_sum() for value in guesses.values())
        if not guesses:
            # Force one guess based on agent zero observation to keep stats comparable
            guesses[0] = model.current_numbers[0]
        text_tokens = 0
        latent_messages = 0
        if mode == "text":
            for message in model.channel.text_history():
                text_tokens += len(message.content.split())
        else:
            latent_messages = len(model.channel.neural_history())
        metrics.log_episode(
            EpisodeMetrics(
                episode_id=episode_idx,
                success=success,
                text_tokens=text_tokens,
                latent_messages=latent_messages,
                latency_seconds=duration,
                notes={"true_sum": model.true_sum(), "guesses": len(guesses)},
            )
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="NIAC number-game simulation runner")
    parser.add_argument("--config", type=Path, default=None, help="Chemin vers config.yaml")
    parser.add_argument(
        "--mode",
        choices=["neural", "text", "both"],
        default="both",
        help="Type de simulation à exécuter",
    )
    args = parser.parse_args()
    config = load_config(args.config)

    variants = [args.mode] if args.mode != "both" else ["text", "neural"]
    for variant in variants:
        metrics = simulate_variant(variant, config)
        summary = metrics.summary()
        print(f"=== Résultats mode {variant} ===")
        if summary:
            for key, value in summary.items():
                print(f"{key}: {value}")
        else:
            print("Aucune donnée collectée.")


if __name__ == "__main__":
    main()
