import json
import logging
import socket
from unittest.mock import Mock

import pytest

from gameplay.agent import AlphaZeroAgent as GameplayAgent
from python.agent import AlphaZeroAgent


@pytest.fixture(params=[AlphaZeroAgent, GameplayAgent])
def agent(request, monkeypatch):
    sock = Mock(spec=socket.socket)
    monkeypatch.setattr(socket, "socket", Mock(return_value=sock))
    instance = request.param("/tmp/test-inference.sock")
    yield instance
    instance.close()


def set_response(agent, payload):
    body = json.dumps(payload).encode()
    headers = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode()
    agent.sock.recv.side_effect = [headers + body, b""]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "Response must be a JSON object"),
        ({"status": "success", "policy": {}}, "Policy must be a list"),
        ({"status": "success", "policy": [True]}, r"Policy\[0\] must be numeric"),
        ({"status": "success", "policy": [[1]]}, r"Policy\[0\] must be numeric"),
    ],
)
def test_invalid_response_types_are_rejected(agent, payload, message):
    set_response(agent, payload)
    with pytest.raises(TypeError, match=message):
        agent._send_inference_request({"board": []})


def test_numeric_policy_is_preserved(agent):
    policy = [0, 0.25, 0.75]
    set_response(agent, {"status": "success", "policy": policy})
    assert agent._send_inference_request({"board": []}) == policy


def test_socket_close_failure_is_logged(agent, caplog):
    agent.sock.close.side_effect = OSError("already closed")
    with caplog.at_level(logging.DEBUG):
        agent.close()
    assert "Failed to close inference socket" in caplog.text
