import math
from src.features.move_quality import (cp_to_win_pct, mate_to_cp, win_pct_loss,
                                       classify_loss, move_accuracy, mover_win_pct)


def test_win_pct_even_position():
    assert cp_to_win_pct(0) == 50


def test_win_pct_plus_100cp():
    assert 59 < cp_to_win_pct(100) < 60


def test_win_pct_symmetric():
    assert math.isclose(cp_to_win_pct(-100), 100 - cp_to_win_pct(100), abs_tol=1e-9)


def test_mate_to_cp_sign_and_size():
    assert mate_to_cp(3) == 10000 and mate_to_cp(-4) == -10000
    assert cp_to_win_pct(mate_to_cp(3)) > 99.9


def test_classify_bands():
    assert classify_loss(0.0) == "best"
    assert classify_loss(0.02) == "excellent"
    assert classify_loss(0.05) == "good"
    assert classify_loss(0.10) == "inaccuracy"
    assert classify_loss(0.15) == "mistake"
    assert classify_loss(0.5) == "blunder"


def test_loss_never_negative():
    assert win_pct_loss(50, 60) == 0.0
    assert math.isclose(win_pct_loss(60, 40), 0.20)


def test_accuracy_values():
    assert math.isclose(move_accuracy(50, 50), 100, abs_tol=0.01)
    assert move_accuracy(50, 20) < 40


def test_black_perspective():
    # Beyaz bakışı +0.5 -> +3.0: Siyah için konum kötüleşti (blunder), kayıp pozitif
    before = mover_win_pct(50, is_white=False)
    after = mover_win_pct(300, is_white=False)
    assert win_pct_loss(before, after) > 0.2
    assert classify_loss(win_pct_loss(before, after)) == "blunder"
    # aynı eval değişimi Beyaz için kazanç: kayıp 0
    assert win_pct_loss(mover_win_pct(50, True), mover_win_pct(300, True)) == 0.0
