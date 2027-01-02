"""The task: where is the tool of a six-joint robot arm, given its six joint angles?

The arm is the ABB IRB120 of the paper. It plays the part of a real robot that can only be measured: the motors are not
exact, so every joint angle is off by up to NOISE radians, and the networks learn from the positions measured that way.
What they should find is the true arm, the same equations without the noise.

One data set is a new set of random poses with new noise. Inputs: the six joint angles, each scaled to [0, 1] over its
range. Outputs: x, y and z of the tool, in metres.
"""
from dataclasses import dataclass

import numpy as np

from common.seeds import single_seed

NOISE = 0.1                                     # radians: every joint is off by a random amount within +-NOISE
TRAIN, VALIDATION, TEST = 12_000, 3_000, 5_000  # poses, as in the paper
SEEDS = 4                                       # first number of this study's seed addresses (common/seeds.py)
STREAMS = ("poses", "noise", "start", "batches")

# Each joint: smallest angle and range (radians), then the geometry of its link, as in the published code of the paper:
# length and offset (metres), twist (radians)
JOINTS = (
    (-2.88, 5.76, 0.000, 0.290, -np.pi / 2),
    (-1.92, 3.84, 0.270, 0.000, 0.0),
    (1.22, 0.70, 0.070, 0.134, -np.pi / 2),
    (-2.79, 5.58, 0.000, 0.168, np.pi / 2),
    (-2.09, 4.18, 0.072, 0.000, -np.pi / 2),
    (0.00, 6.28, 0.000, 0.000, 0.0),
)


@dataclass
class DataSet:
    x: np.ndarray               # [pose, joint], each between 0 and 1: training, then validation, then test poses
    measured: np.ndarray        # [pose, 3]: positions with the noise of the motors
    true: np.ndarray            # [pose, 3]: positions without it


def seed_of(stream, *address):
    return single_seed((SEEDS, STREAMS.index(stream), *address))


def position(angles):
    """Position of the tool for joint angles in radians, [pose, joint]: one rotation and one shift for each link
    (Denavit-Hartenberg)."""
    link_to_base = np.tile(np.eye(4), (len(angles), 1, 1))
    for j, (_, _, length, offset, twist) in enumerate(JOINTS):
        cos, sin = np.cos(angles[:, j]), np.sin(angles[:, j])
        link = np.zeros((len(angles), 4, 4))
        link[:, 0] = np.stack([cos, -np.cos(twist) * sin, np.sin(twist) * sin, length * cos], axis=1)
        link[:, 1] = np.stack([sin, np.cos(twist) * cos, -np.sin(twist) * cos, length * sin], axis=1)
        link[:, 2, 1], link[:, 2, 2], link[:, 2, 3] = np.sin(twist), np.cos(twist), offset
        link[:, 3, 3] = 1
        link_to_base = link_to_base @ link
    return link_to_base[:, :3, 3]


def joint_angles(x):
    """Inputs in [0, 1] to angles in radians."""
    smallest = np.array([joint[0] for joint in JOINTS])
    span = np.array([joint[1] for joint in JOINTS])
    return smallest + span * x


def data_set(number):
    """Data set `number`. Every network that learns from it gets exactly the same poses and the same noise."""
    count = TRAIN + VALIDATION + TEST
    x = np.random.default_rng(seed_of("poses", number)).random((count, len(JOINTS)))
    noise = np.random.default_rng(seed_of("noise", number)).uniform(-NOISE, NOISE, x.shape)
    angles = joint_angles(x)
    return DataSet(x, position(angles + noise), position(angles))
