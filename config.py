"""Shared random seed for repeatable experiments."""

import random

import numpy as np


RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)