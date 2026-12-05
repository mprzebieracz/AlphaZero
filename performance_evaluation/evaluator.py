import argparse
import http.client
import json
import logging
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from python.utils import PROJ_ROOT

logger = logging.getLogger(__name__)


class UnixSocketHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path, timeout=10):
        super().__init__("localhost", timeout=timeout)
        self.socket_path = socket_path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.socket_path)


def make_unix_request(socket_path, method, path, body=None):
    conn = UnixSocketHTTPConnection(socket_path)
    headers = {}
    if body is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(body)
    conn.request(method, path, body=body, headers=headers)
    response = conn.getresponse()
    res_body = response.read().decode("utf-8")
    conn.close()
    if res_body:
        return json.loads(res_body)
    return {}


def wait_for_server(socket_path, timeout=30):
    start_time = time.time()
    while time.time() - start_time < timeout:
        if os.path.exists(socket_path):
            try:
                res = make_unix_request(socket_path, "GET", "/health")
                if res.get("status") == "healthy":
                    return True
            except (OSError, http.client.HTTPException, json.JSONDecodeError):
                logger.debug("Inference server is not ready", exc_info=True)
        time.sleep(0.5)
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate AlphaZero on Connect4 puzzles."
    )
    parser.add_argument(
        "--network-path", required=True, help="Path to the trained network file"
    )
    parser.add_argument(
        "--inference-binary", required=True, help="Path to the inference server binary"
    )
    parser.add_argument(
        "--mcts-search-depth", type=int, default=800, help="MCTS search depth"
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print verbose output (individual PASS results)",
    )
    args = parser.parse_args()

    temp_dir = tempfile.mkdtemp(prefix="inference_service_connect4_")
    socket_path = str(Path(temp_dir) / f"socket_{uuid.uuid4().hex[:8]}.sock")

    cmd = [args.inference_binary]
    if args.inference_binary.endswith(".py"):
        cmd = [sys.executable, args.inference_binary]

    cmd.extend(
        [
            "--network-path",
            args.network_path,
            "--device",
            "cuda",
            "--socket",
            socket_path,
            "--mcts-search-depth",
            str(args.mcts_search_depth),
        ]
    )

    results = []
    logger.info(f"Starting inference server: {' '.join(cmd)}")
    kwargs = {}
    if not args.verbose:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE

    server_process = subprocess.Popen(cmd, **kwargs)

    try:
        logger.info(f"Waiting for inference server to start at {socket_path}...")
        if not wait_for_server(socket_path):
            stdout_data, stderr_data = server_process.communicate()
            error_msg = "Inference server failed to start or become healthy.\n"
            if not args.verbose:
                if stdout_data:
                    error_msg += f"Stdout:\n{stdout_data.decode('utf-8')}\n"
                if stderr_data:
                    error_msg += f"Stderr:\n{stderr_data.decode('utf-8')}\n"
            raise RuntimeError(error_msg)

        logger.info("Server is ready. Starting evaluation...")

        game_files = list(
            (PROJ_ROOT / "performance_evaluation" / "games" / "connect4").glob(
                "*/*.json"
            )
        )
        for file_path in sorted(game_files):
            category = file_path.parent.name
            test_name = file_path.name

            with open(file_path, "r") as f:
                data = json.load(f)

            board = data["board"]
            expected_moves = data["expected_moves"]

            payload = {"game_state": {"board": board}}

            response = make_unix_request(socket_path, "POST", "/predict", payload)

            if "policy" not in response:
                logger.info(f"Error for {file_path}: Invalid response {response}")
                continue

            policy = response["policy"]
            chosen_move = max(range(len(policy)), key=lambda i: policy[i])

            value = response.get("value", 0.0)

            passed = chosen_move in expected_moves

            results.append(
                {
                    "test_name": test_name,
                    "category": category,
                    "board": board,
                    "expected_moves": expected_moves,
                    "network_policy": policy,
                    "network_value": value,
                    "chosen_move": chosen_move,
                    "passed": passed,
                }
            )

            if passed:
                if args.verbose:
                    logger.info(
                        f"\033[92m[PASS]\033[0m {category}/{test_name}: Expected {expected_moves}, Got {chosen_move}"
                    )
            else:
                logger.info(
                    f"\033[91m[FAIL]\033[0m {category}/{test_name}: Expected {expected_moves}, Got {chosen_move}"
                )

    finally:
        logger.info("Cleaning up inference server...")
        server_process.terminate()
        try:
            server_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.info("Server didn't terminate gracefully, killing it...")
            server_process.kill()
            server_process.wait()

        # Write results
        results_path = PROJ_ROOT / "performance_evaluation" / "results.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Evaluation complete. Results written to {results_path}")

        if results:
            passed_count = sum(1 for r in results if r["passed"])
            total_count = len(results)
            percentage = (passed_count / total_count) * 100

            if percentage == 100.0:
                color = "\033[92m"  # Green
            elif percentage > 50.0:
                color = "\033[93m"  # Yellow
            else:
                color = "\033[91m"  # Red

            logger.info(
                f"{color}Tests Passed: {passed_count}/{total_count} ({percentage:.2f}%)\033[0m"
            )

        # Cleanup socket dir
        try:
            if os.path.exists(socket_path):
                os.remove(socket_path)
            os.rmdir(temp_dir)
        except OSError:
            logger.exception("Failed to clean up temporary directory")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
