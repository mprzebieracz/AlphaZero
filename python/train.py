import logging
import sys
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm as base_tqdm
from tqdm.notebook import tqdm as notebook_tqdm

from .checkpoint_manager import CheckpointManager
from .network import AlphaZeroNetwork
from .pybind.engine_bind import Game, ReplayBuffer  # pyright: ignore
from .pybind.self_play_bind import self_play  # pyright: ignore

logger = logging.getLogger(__name__)

tqdm = notebook_tqdm if "ipykernel" in sys.modules else base_tqdm


class AlphaZeroTrainer:
    def __init__(
        self,
        model: nn.Module,
        replay_buffer: ReplayBuffer,
        optimizer: torch.optim.Optimizer,
        device: torch.device | None = None,
        minibatch_size=4096,
    ):
        device = torch.device("cpu") if device is None else device
        self.model = model
        self.replay_buffer = replay_buffer
        self.optimizer = optimizer
        self.minibatch_size = minibatch_size
        self.device = device
        assert (
            torch.device(device).type == next(model.parameters()).device.type
            # and device.index == next(model.parameters()).device.index
        ), (
            f"device par: {device} should be the same as {next(model.parameters()).device}"
        )

    def train(self, batch_size=64, train_steps=1000):
        self.model.train()
        # torch.autograd.detect_anomaly()
        accum_steps = self.minibatch_size // batch_size
        assert self.minibatch_size % batch_size == 0
        # print(self.replay_buffer.size, self.minibatch_size)

        progress_bar: Any = range(train_steps)

        policy_loss: torch.Tensor = torch.tensor(0.0)
        value_loss: torch.Tensor = torch.tensor(0.0)

        if __debug__:
            progress_bar = tqdm(progress_bar)

        for step in progress_bar:
            states, target_policies, target_values = self.replay_buffer.sample(
                self.minibatch_size
            )

            minibatch = TensorDataset(
                states.to(self.device),
                target_policies.to(self.device),
                target_values.to(self.device),
            )
            dataloader = DataLoader(minibatch, batch_size=batch_size)

            # print(states.shape, target_policies.shape, target_values.shape)
            # print(states, target_policies, target_values)
            # print(target_policies, target_values)
            if states.shape[0] < self.minibatch_size:
                # Not enough data yet — skip training this step.
                logger.info(
                    f"Not enough data to train yet ({states.shape[0]} < {self.minibatch_size}). Skipping training step."
                )
                return

            for debug_counter, (s_batch, pi_batch, v_batch) in enumerate(dataloader):
                assert s_batch.shape[0] != 0, (
                    f"s_batch shouldn't be empty, {debug_counter}"
                )

                p_logits, v_preds = self.model(s_batch)
                v_preds = v_preds.squeeze(-1)

                logp = F.log_softmax(p_logits, dim=1)

                # Cross-entropy: -sum(pi * log_softmax(p)), matching AlphaZero paper.
                # Only average over entries where pi > 0 to avoid distorting targets.
                policy_loss = -(pi_batch * logp).sum(dim=1).mean()
                value_loss = F.mse_loss(v_preds, v_batch)

                loss = policy_loss + value_loss
                loss /= accum_steps
                loss.backward()

            self.optimizer.step()
            self.optimizer.zero_grad()

            if __debug__ and step % 100 == 0:
                progress_bar.set_postfix(
                    {
                        "policy loss": f"{policy_loss.item():.4f}",  # pyright: ignore
                        "value loss": f"{value_loss.item():.4f}",  # pyright: ignore
                    }
                )


def self_play_and_train_loop(
    # """
    # Main orchestrator for the AlphaZero training pipeline.
    #
    # Args:
    #     checkpoint_manager: Handles tracking, saving, and rotating network history. Must be initialized and populated before passing.
    # """
    checkpoint_manager: CheckpointManager,
    network_type: type[AlphaZeroNetwork],
    network_device: torch.device,
    game_type: type[Game],
    trainer_factory: Callable[
        [nn.Module, torch.device, ReplayBuffer, int], AlphaZeroTrainer
    ],
    loop_iterations: int,
    games_in_each_iteration: int,
    batch_size: int,
    training_iterations: int,
    thread_count: int,
    replay_buffer_size: int,
    minibatch_size: int,
):
    # We MUST pass network_device here so the C++ clone() inherits the same device.
    # Otherwise, it defaults to CPU, causing a CUDA/CPU mismatch during batched inference.
    game = game_type(network_device)
    replay_buffer = ReplayBuffer(replay_buffer_size)

    network = network_type.load_az_network(
        checkpoint_manager.get_latest_checkpoint_file(), network_device
    )

    for _ in range(loop_iterations):
        self_play(
            game,
            checkpoint_manager.get_latest_scripted_checkpoint_file(),
            replay_buffer,
            games_in_each_iteration,
            thread_count,
        )

        trainer = trainer_factory(
            network, network_device, replay_buffer, minibatch_size
        )
        trainer.train(batch_size, training_iterations)

        checkpoint_manager.add_checkpoint(network)
