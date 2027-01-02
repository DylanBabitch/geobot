import torch
from ml.data.smoke_test import memorize


def test_learn(images, tmp_path):
    torch.set_num_threads(2)
    assert memorize(images, tmp_path)["history"][-1][1] == 1
