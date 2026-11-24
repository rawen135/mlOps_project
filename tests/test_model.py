import numpy as np
import pandas as pd
import pytest

from model_pipeline import train_model


def test_train_model_k_invalide():
    X = pd.DataFrame(np.random.rand(10, 3))
    with pytest.raises(ValueError):
        train_model(X, k=1)
