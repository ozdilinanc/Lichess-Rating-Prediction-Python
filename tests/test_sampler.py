import copy
from src.data.pgn_reader import iter_games, parse_game
from src.data.sampler import qualifies, reservoir_sample, write_pgn

SAMPLE = "DATA/samples/sample.pgn"


def _good():
    # örnekten tam analizli, kısa olmayan bir oyun
    for g in iter_games(SAMPLE):
        if qualifies(g):
            return g
    raise AssertionError("örnekte uygun oyun yok")


def test_qualifies_accepts_some_sample_games():
    n = sum(qualifies(g) for g in iter_games(SAMPLE))
    assert n > 300


def test_qualifies_rejects_bot():
    g = copy.deepcopy(_good())
    g["headers"]["WhiteTitle"] = "BOT"
    assert not qualifies(g)


def test_qualifies_rejects_missing_eval():
    g = copy.deepcopy(_good())
    g["moves"][5]["eval_cp"] = None
    g["moves"][5]["mate"] = None
    assert not qualifies(g)


def test_qualifies_allows_missing_eval_on_last_move_only():
    g = copy.deepcopy(_good())
    g["moves"][-1]["eval_cp"] = None
    g["moves"][-1]["mate"] = None
    assert qualifies(g)


def test_qualifies_rejects_unknown_elo():
    g = copy.deepcopy(_good())
    g["headers"]["WhiteElo"] = "?"
    assert not qualifies(g)


def test_qualifies_rejects_short_game():
    g = copy.deepcopy(_good())
    g["moves"] = g["moves"][:8]
    assert not qualifies(g)


def test_reservoir_size_and_determinism():
    items = list(range(100))
    a = reservoir_sample(iter(items), 10, seed=42)
    b = reservoir_sample(iter(items), 10, seed=42)
    assert a == b and len(set(a)) == 10


def test_write_roundtrip(tmp_path):
    games = [g for g in iter_games(SAMPLE)][:7]
    out = tmp_path / "o.pgn"
    write_pgn(games, str(out))
    assert sum(1 for _ in iter_games(str(out))) == 7
