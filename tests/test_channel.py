import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from niac_prototype.communication.neural_channel import NeuralChannel


def test_neural_channel_broadcast_and_receive():
    channel = NeuralChannel(dim_latent=4, agent_ids=[0, 1])
    channel.broadcast(0, [1.0, 0.0, 0.0, 0.0])
    messages_agent1 = channel.receive(1)
    assert len(messages_agent1) == 1
    assert messages_agent1[0].sender_id == 0
    assert messages_agent1[0].content[0] == 1.0
    # Sender should not receive its own message
    assert channel.receive(0) == []
