from src.data.pgn_reader import iter_games, parse_game

SAMPLE = "DATA/samples/sample.pgn"


def test_first_game_headers():
    g = next(iter_games(SAMPLE))
    assert g["headers"]["White"] == "XXX_VirenMehta_XXX"
    assert g["headers"]["WhiteElo"] == "1390"
    assert g["headers"]["ECO"] == "D30"


def test_first_moves():
    m = next(iter_games(SAMPLE))["moves"]
    assert m[0]["san"] == "d4"
    assert m[0]["eval_cp"] == 25.0
    assert m[0]["clk"] == 300.0
    assert m[0]["ply"] == 0
    assert m[7]["san"] == "Nc6"
    assert m[7]["mark"] == "?!"
    assert m[26]["san"] == "Rd1" and m[26]["mark"] == "??"


def test_game_count():
    assert sum(1 for _ in iter_games(SAMPLE)) == 476


def test_mate_eval():
    pgn = ['[Event "x"]\n', '[White "a"]\n', '\n',
           '1. e4 { [%eval #-4] [%clk 0:01:00] } 1... e5 { [%clk 0:00:59] } 0-1\n']
    g = parse_game(pgn)
    assert g["moves"][0]["mate"] == -4
    assert g["moves"][0]["eval_cp"] is None
    assert g["moves"][1]["eval_cp"] is None and g["moves"][1]["mate"] is None
