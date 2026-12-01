"""Environment and reward definitions for the Tetris value-learning agent."""

from dataclasses import dataclass

import numpy as np

from features import board_features
from tetris_sim import COLS, ROWS, PieceSequence, get_placements


@dataclass(frozen=True)
class RewardConfig:
    """Reward function used by one training run."""

    name: str = "quadratic_default"
    placement: float = 0.1
    line_weight: float = 1.0
    game_over: float = -10.0
    line_rewards: tuple | None = None
    shaping_weight: float = 0.0

    def __post_init__(self):
        if self.line_rewards is not None and len(self.line_rewards) != 5:
            raise ValueError("line_rewards must contain rewards for 0 through 4 lines")

        scalar_values = (
            self.placement,
            self.line_weight,
            self.game_over,
            self.shaping_weight,
        )
        if not all(np.isfinite(value) for value in scalar_values):
            raise ValueError("reward parameters must be finite numbers")

        if self.line_rewards is not None and not all(
            np.isfinite(value) for value in self.line_rewards
        ):
            raise ValueError("line_rewards must contain only finite numbers")

    @staticmethod
    def _board_potential(board):
        """Return a bounded negative safety potential for shaping."""
        aggregate_height, holes, bumpiness, max_height = board_features(board)

        normalized = np.clip(
            np.array(
                [
                    aggregate_height / 200.0,
                    holes / 200.0,
                    bumpiness / 180.0,
                    max_height / 20.0,
                ],
                dtype=np.float32,
            ),
            0.0,
            1.0,
        )

        aggregate, hole_count, bump, tallest = normalized

        risk = (
            0.20 * aggregate
            + 0.50 * hole_count
            + 0.15 * bump
            + 0.15 * tallest
        )

        return -float(risk)

    def calculate(
        self,
        lines_cleared,
        terminated,
        previous_board=None,
        next_board=None,
    ):
        """Calculate the transition reward for one placed piece."""
        if not isinstance(lines_cleared, (int, np.integer)):
            raise ValueError("lines_cleared must be an integer from 0 to 4")

        if not 0 <= lines_cleared <= 4:
            raise ValueError("lines_cleared must be an integer from 0 to 4")

        if self.line_rewards is None:
            line_reward = self.line_weight * lines_cleared**2
        else:
            line_reward = self.line_rewards[lines_cleared]

        reward = self.placement + line_reward

        if terminated:
            reward += self.game_over

        if self.shaping_weight:
            if previous_board is None or next_board is None:
                raise ValueError(
                    "feature shaping requires previous_board and next_board"
                )

            reward += self.shaping_weight * (
                self._board_potential(next_board)
                - self._board_potential(previous_board)
            )

        return float(reward)


def reward_variants():
    """Return the five reward schemes used in the controlled comparison."""
    linear = (0.0, 1.0, 2.0, 3.0, 4.0)
    nes_scaled = (0.0, 1.0, 2.5, 7.5, 30.0)

    return {
        "linear_lines": RewardConfig(
            name="linear_lines",
            placement=0.0,
            game_over=-10.0,
            line_rewards=linear,
        ),
        "nes_scaled": RewardConfig(
            name="nes_scaled",
            placement=0.0,
            game_over=-10.0,
            line_rewards=nes_scaled,
        ),
        "linear_plus_survival": RewardConfig(
            name="linear_plus_survival",
            placement=0.1,
            game_over=-10.0,
            line_rewards=linear,
        ),
        "nes_survival_terminal": RewardConfig(
            name="nes_survival_terminal",
            placement=0.1,
            game_over=-30.0,
            line_rewards=nes_scaled,
        ),
        "linear_safety_shaping": RewardConfig(
            name="linear_safety_shaping",
            placement=0.0,
            game_over=-10.0,
            line_rewards=linear,
            shaping_weight=2.0,
        ),
    }


def get_reward_config(name):
    """Return one named reward configuration with a clear error message."""
    variants = reward_variants()

    try:
        return variants[name]
    except KeyError as error:
        available = ", ".join(variants)

        raise ValueError(
            f"Unknown reward variant {name!r}. Choose one of: {available}"
        ) from error


class TetrisRLEnv:
    """Small deterministic Tetris environment built on tetris_sim."""

    def __init__(self, max_pieces=1000, reward_config=None):
        if not isinstance(max_pieces, int) or max_pieces <= 0:
            raise ValueError("max_pieces must be a positive integer")

        self.max_pieces = max_pieces
        self.reward_config = reward_config or RewardConfig()
        self._sequence = None
        self._candidates = []
        self._finished = True

    def reset(self, seed=0):
        self._seed = seed
        self._sequence = PieceSequence(seed)
        self._board = np.zeros((ROWS, COLS), dtype=int)
        self._pieces = 0
        self._lines = 0
        self._episode_reward = 0.0
        self._finished = False

        self._candidates = get_placements(
            self._board,
            self._sequence.current,
        )

        return self._observation(), self._info()

    def available_actions(self):
        return [
            (orient, x)
            for orient, x, _, _ in self._candidates
        ]

    def candidate_placements(self):
        return [
            (orient, x, board.copy(), lines)
            for orient, x, board, lines in self._candidates
        ]

    def step(self, action):
        if self._finished:
            raise RuntimeError(
                "Call reset() before starting or after ending a game"
            )

        chosen = next(
            (
                placement
                for placement in self._candidates
                if (placement[0], placement[1]) == action
            ),
            None,
        )

        if chosen is None:
            raise ValueError("Choose an action from available_actions()")

        _, _, board, lines = chosen

        previous_board = self._board.copy()
        self._board = board.copy()
        self._pieces += 1
        self._lines += lines

        self._sequence.advance()

        self._candidates = get_placements(
            self._board,
            self._sequence.current,
        )

        terminated = not self._candidates
        truncated = self._pieces >= self.max_pieces and not terminated

        reward = self.reward_config.calculate(
            lines,
            terminated,
            previous_board=previous_board,
            next_board=self._board,
        )

        self._episode_reward += reward
        self._finished = terminated or truncated

        if self._finished:
            self._candidates = []

        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            self._info(lines, terminated, truncated),
        )

    def _observation(self):
        return {
            "board": self._board.copy(),
            "features": board_features(self._board),
            "current_piece": self._sequence.current,
            "next_piece": self._sequence.next,
        }

    def _info(self, lines_cleared=0, terminated=False, truncated=False):
        return {
            "seed": self._seed,
            "pieces_placed": self._pieces,
            "total_lines": self._lines,
            "lines_cleared": lines_cleared,
            "episode_reward": self._episode_reward,
            "game_over": terminated,
            "piece_limit_reached": truncated,
        }