import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
import pytest
pytest.importorskip("mesa")
from niac_prototype.environment.number_game import NumberGameModel


def test_number_game_successful_sum_text_mode():
    model = NumberGameModel(num_agents=3, mode="text", seed=1)
    # Run enough steps for agents to exchange information
    for _ in range(3):
        model.step()
        if model.episode_over:
            break
    assert model.current_guesses
    true_sum = model.true_sum()
    assert any(value == true_sum for value in model.current_guesses.values())


def test_number_game_neural_registry_decode():
    model = NumberGameModel(num_agents=2, mode="neural", seed=2, latent_dim=8)
    # Force both agents to broadcast and decode
    for _ in range(2):
        model.step()
        if model.episode_over:
            break
    assert model.current_guesses
    true_sum = model.true_sum()
    assert any(value == true_sum for value in model.current_guesses.values())
