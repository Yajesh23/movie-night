import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from recommender import average, least_misery, fair


# movie 0: one person loves it, one hates it. movie 1: both are fine with it.
scores = np.array([[1.0, 0.7],
                   [0.1, 0.7]])

def test_average_prefers_safe_movie():
    assert average(scores).argmax() == 1

def test_least_misery_prefers_safe_movie():
    assert least_misery(scores).argmax() == 1

def test_fair_punishes_disagreement():
    assert fair(scores).argmax() == 1
