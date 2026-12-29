"""Örnekleme (Aşama 1): 93 GB PGN'den tek geçişte 100 bin oyunluk düzgün örnek.

Yöntem: Rezervuar örnekleme (Algorithm R). Dosya boyunca her uygun oyunun
örneğe girme olasılığı eşittir, yani ayın sadece ilk günleri gelmez.
"""
import random
from typing import Iterable, Iterator, List

from src.data.pgn_reader import iter_raw_games, parse_game

MIN_PLIES = 10


def _has_eval(m):
    return m["eval_cp"] is not None or m["mate"] is not None


def qualifies(game: dict) -> bool:
    """Oyun analiz kriterlerini sağlıyor mu?

    - Bot yok, iki Elo da sayı, en az MIN_PLIES hamle
    - Son hamle HARİÇ her hamlede eval var (mat ile biten oyunlarda son hamlede
      eval yazılmıyor), her hamlede saat (clk) var
    """
    h, mv = game["headers"], game["moves"]
    if h.get("WhiteTitle") == "BOT" or h.get("BlackTitle") == "BOT":
        return False
    if not (h.get("WhiteElo", "?").isdigit() and h.get("BlackElo", "?").isdigit()):
        return False
    if len(mv) < MIN_PLIES:
        return False
    if not all(_has_eval(m) for m in mv[:-1]):
        return False
    if any(m["clk"] is None for m in mv):
        return False
    return True


def reservoir_sample(items: Iterable, k: int, seed: int = 42) -> List:
    """Akıştan k elemanlık düzgün rastgele örnek (Algorithm R)."""
    rng = random.Random(seed)
    res = []
    for i, it in enumerate(items):
        if i < k:
            res.append(it)
        else:
            j = rng.randint(0, i)
            if j < k:
                res[j] = it
    return res


def stream_qualifying_raw(path: str, stats: dict, progress_every: int = 1_000_000) -> Iterator[str]:
    """Uygun oyunların HAM metnini verir (bellek için ayrıştırılmış hali tutulmaz)."""
    for lines in iter_raw_games(path):
        stats["read"] += 1
        text = "".join(lines)
        # hızlı ön süzgeç: analiz yoksa ya da bot varsa ayrıştırmaya gerek yok
        if "[%eval" in text and 'Title "BOT"' not in text:
            stats["prefilter"] += 1
            if qualifies(parse_game(lines)):
                stats["qualified"] += 1
                yield text
        if stats["read"] % progress_every == 0:
            print("okunan:", stats["read"], "uygun:", stats["qualified"], flush=True)


def write_pgn(games: List, out_path: str) -> None:
    """Oyunları (dict ya da ham metin) tek PGN dosyasına yazar."""
    with open(out_path, "w", encoding="utf-8") as f:
        for g in games:
            text = g["raw"] if isinstance(g, dict) else g
            f.write(text if text.endswith("\n") else text + "\n")
            f.write("\n")
