import math
import numpy as np
import pandas as pd
from src.analysis.similarity import (distance_matrix, gower_matrix,
                                     hamming_jaccard_binary, knn_outlier_scores)

X = np.array([[0.0, 0.0], [3.0, 4.0]])


def test_basic_distances():
    assert math.isclose(distance_matrix(X, "euclidean")[0, 1], 5.0)
    assert math.isclose(distance_matrix(X, "manhattan")[0, 1], 7.0)
    assert math.isclose(distance_matrix(X, "supremum")[0, 1], 4.0)
    assert math.isclose(distance_matrix(X, "minkowski", p=3)[0, 1], (27 + 64) ** (1 / 3))


def test_cosine_parallel_is_zero():
    D = distance_matrix(np.array([[1.0, 2.0], [2.0, 4.0]]), "cosine")
    assert abs(D[0, 1]) < 1e-12


def test_matrix_symmetric_zero_diagonal():
    D = distance_matrix(np.random.default_rng(0).normal(size=(20, 4)), "euclidean")
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)


def test_gower_two_categorical_columns():
    df = pd.DataFrame({"a": ["x", "x"], "b": ["u", "v"]})
    assert math.isclose(gower_matrix(df)[0, 1], 0.5)


def test_gower_mixed_numeric_and_categorical():
    df = pd.DataFrame({"n": [0.0, 10.0, 5.0], "c": ["a", "a", "b"]})
    G = gower_matrix(df)
    assert math.isclose(G[0, 1], 0.5)          # sayısal: 10/10 = 1, kategorik: 0 -> ort. 0.5
    assert math.isclose(G[0, 2], (0.5 + 1) / 2)


def test_binary_hamming_and_jaccard():
    B = pd.DataFrame({"p": [1, 1], "q": [1, 0], "r": [0, 0]})
    H, J = hamming_jaccard_binary(B)
    assert math.isclose(H[0, 1], 1 / 3) and math.isclose(J[0, 1], 0.5)


def test_knn_outlier_scores_flag_far_point():
    pts = np.r_[np.random.default_rng(0).normal(size=(30, 2)), [[50.0, 50.0]]]
    s = knn_outlier_scores(distance_matrix(pts, "euclidean"), k=3)
    assert int(np.argmax(s)) == 30
