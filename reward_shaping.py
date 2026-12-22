"""Auxiliary PushT rewards. These measurements never enter the actor or critic inputs."""
import numpy as np

from autonomous import VERTICES

# Maximum distance between any two points on the rigid T.
DIAMETER = float(np.linalg.norm(VERTICES[:, None] - VERTICES, axis=-1).max())
# (maximum alignment bonus, cost when outside one diameter), per simulator move
WEIGHTS = {'overlap': (0., 0.), 'align': (.01, 0.), 'near': (0., .001),
           'both': (.01, .001)}


def angle_error(theta, target):
    """Shortest unsigned angle in radians. An upside-down T is a full pi away."""
    return np.abs((theta - target + np.pi) % (2*np.pi) - np.pi)


def separation(states):
    """Center-to-center distance using the same rotation center as random_start."""
    s = np.asarray(states, dtype=float)
    theta = s[..., 4]
    offset = 45 * np.stack((-np.sin(theta), np.cos(theta)), axis=-1)
    return np.linalg.norm(s[..., :2] - (s[..., 2:4] + offset), axis=-1)


def bonus_table(states, goals, mode):
    """Score the resulting state against each possible HER goal and the requested goal.

    Shape [episode, resulting frame, goal frame + one extra requested-goal slot].
    The blue dot is compared only with the actual T, regardless of goal relabeling.
    """
    rotation, distance = WEIGHTS[mode]
    angles = np.asarray(states[..., 4], dtype=float)
    targets = angles if goals is None else np.column_stack((angles, goals[:, 4]))
    alignment = 1 - angle_error(angles[:, :, None], targets[:, None, :]) / np.pi
    far = separation(states) > DIAMETER
    return (rotation * alignment - distance * far[..., None]).astype(np.float32)
