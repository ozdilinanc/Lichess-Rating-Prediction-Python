import math
import numpy as np
from src.data.pgn_reader import iter_games, parse_game
from src.features.game_features import build_rows, build_table, CLASS_COLS, CORE_COLS

SAMPLE = "DATA/samples/sample.pgn"


def _pgn(moves):
    head = ['[Event "Rated Blitz game"]\n', '[Site "https://lichess.org/abcdefgh"]\n',
            '[White "wa"]\n', '[Black "bb"]\n', '[Result "0-1"]\n',
            '[WhiteElo "1500"]\n', '[BlackElo "1400"]\n', '[TimeControl "60+0"]\n',
            '[ECO "C20"]\n', '[Opening "King\'s Pawn Game"]\n', '[Termination "Normal"]\n', '\n']
    return parse_game(head + [moves + "\n"])


def test_two_rows_two_players():
    g = next(iter_games(SAMPLE))
    rows = build_rows(g)
    assert len(rows) == 2
    assert {r["player"] for r in rows} == {"XXX_VirenMehta_XXX", "malamot2950"}


def test_target_is_own_elo():
    rows = build_rows(next(iter_games(SAMPLE)))
    by_color = {r["color"]: r for r in rows}
    assert by_color["white"]["target"] == 1390
    assert by_color["black"]["target"] == 1338


def test_class_percentages_sum_to_one():
    for g in iter_games(SAMPLE):
        for r in build_rows(g):
            assert math.isclose(sum(r[c] for c in CLASS_COLS), 1.0, abs_tol=1e-9)


def test_black_blunder_counts_for_black():
    g = _pgn("1. e4 { [%eval 0.2] [%clk 0:01:00] } 1... e5 { [%eval 5.0] [%clk 0:01:00] } "
             "2. Nf3 { [%eval 5.0] [%clk 0:00:59] } 2... Nc6 { [%eval 5.0] [%clk 0:00:59] } 0-1")
    by = {r["color"]: r for r in build_rows(g)}
    assert by["white"]["pct_blunder"] == 0
    assert by["black"]["pct_blunder"] == 0.5
    assert by["white"]["opp_pct_blunder"] == 0.5


def test_mate_game_no_inf():
    g = _pgn("1. e4 { [%eval 0.2] [%clk 0:01:00] } 1... e5 { [%eval #3] [%clk 0:01:00] } "
             "2. Qh5 { [%eval #-2] [%clk 0:00:59] } 2... Nc6 { [%eval #2] [%clk 0:00:59] } 0-1")
    for r in build_rows(g):
        for c in CORE_COLS:
            assert np.isfinite(r[c]), c


def test_core_features_have_no_nan_on_sample():
    import pandas as pd
    rows = [r for g in iter_games(SAMPLE) for r in build_rows(g)]
    df = pd.DataFrame(rows)
    assert df[CORE_COLS].isna().sum().sum() == 0
    assert len(df) == 952


def test_time_class_parsed():
    r = build_rows(_pgn("1. e4 { [%eval 0.2] [%clk 0:01:00] } 1... e5 { [%eval 0.2] [%clk 0:01:00] } 0-1"))[0]
    assert r["time_class"] == "Blitz" and r["time_control_base"] == 60
