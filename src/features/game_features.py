"""Özellik üretme (Aşama 2): bir oyunu iki satıra (Beyaz ve Siyah oyuncu) çevirir.

Her satır = bir oyuncunun bir oyunu. Hedef (target) o oyuncunun o oyundaki
Lichess Glicko-2 rating'i. Rating'in kendisi, RatingDiff ve rakibin rating'i
ÖZELLİK OLARAK KULLANILMAZ (sızıntı).
"""
import re
import statistics

import numpy as np
import pandas as pd

from src.data.pgn_reader import iter_games
from src.features.move_quality import (CLASSES, classify_loss, cp_to_win_pct,
                                       mate_to_cp, mover_win_pct, move_accuracy,
                                       win_pct_loss)

CLASS_COLS = ["pct_" + c for c in CLASSES]
CORE_COLS = (CLASS_COLS + ["acc_mean", "acc_median", "acc_harmonic", "cp_loss_mean",
                           "cp_loss_median", "weighted_loss", "blunders_when_ahead",
                           "eval_volatility", "num_plies", "opp_pct_best",
                           "opp_pct_blunder", "opp_acc_mean", "opp_cp_loss_mean"])

CP_CLIP = 1000.0            # centipawn kaybı hesabında eval kırpma sınırı
AHEAD_WIN = 70.0            # "önde" sayılma eşiği (kazanma olasılığı %)
WEIGHT_WHEN_WINNING = 0.25  # zaten çok önde (%90+) iken yapılan hatanın ağırlığı


def _eval_cp(m):
    """Hamlenin eval'i (Beyaz bakışı centipawn) ya da None."""
    if m["eval_cp"] is not None:
        return m["eval_cp"]
    if m["mate"] is not None:
        return mate_to_cp(m["mate"])
    return None


def _score_moves(moves):
    """Her hamle için (ply, kayıp, sınıf, doğruluk, cp_kaybı, önceki_olasılık) üretir.

    Hamleden önceki eval = bir önceki hamlenin eval'i (ilk hamlede 0).
    Son hamlede eval yoksa (mat ile biten oyun) o hamle puanlanmaz.
    """
    out = []
    prev = 0.0
    for i, m in enumerate(moves):
        ev = _eval_cp(m)
        if ev is None:
            continue
        is_white = (i % 2 == 0)
        wb = mover_win_pct(prev, is_white)
        wa = mover_win_pct(ev, is_white)
        loss = win_pct_loss(wb, wa)
        sign = 1 if is_white else -1
        cb = float(np.clip(sign * prev, -CP_CLIP, CP_CLIP))
        ca = float(np.clip(sign * ev, -CP_CLIP, CP_CLIP))
        acc = float(np.clip(move_accuracy(wb, wa), 0, 100))
        out.append({"ply": i, "white": is_white, "loss": loss, "cls": classify_loss(loss),
                    "acc": acc, "cp_loss": max(0.0, cb - ca), "wb": wb})
        prev = ev
    return out


def _side_stats(scored, color):
    """Bir tarafın (white/black) hamle kalitesi özetleri."""
    mine = [s for s in scored if s["white"] == (color == "white")]
    n = len(mine)
    res = {}
    for c in CLASSES:
        res["pct_" + c] = sum(s["cls"] == c for s in mine) / n
    accs = [s["acc"] for s in mine]
    res["acc_mean"] = float(np.mean(accs))
    res["acc_median"] = float(np.median(accs))
    res["acc_harmonic"] = statistics.harmonic_mean([max(a, 0.01) for a in accs])
    cps = [s["cp_loss"] for s in mine]
    res["cp_loss_mean"] = float(np.mean(cps))
    res["cp_loss_median"] = float(np.median(cps))
    res["weighted_loss"] = float(np.mean([s["loss"] * (WEIGHT_WHEN_WINNING if s["wb"] > 90 else 1.0)
                                          for s in mine]))
    res["blunders_when_ahead"] = sum(s["cls"] == "blunder" and s["wb"] > AHEAD_WIN for s in mine)
    # oyun evreleri: açılış (ply 0-19), orta oyun (20-59), son oyun (60+)
    for name, lo, hi in (("opening", 0, 20), ("middle", 20, 60), ("end", 60, 10 ** 9)):
        v = [s["loss"] for s in mine if lo <= s["ply"] < hi]
        res["loss_" + name] = float(np.mean(v)) if v else np.nan
    return res


def _time_stats(moves, color, base, inc):
    """Hamle başına harcanan süre ve zaman baskısı oranı (süre kontrolü yoksa NaN)."""
    if base is None:
        return {"time_mean_per_move": np.nan, "time_pressure_share": np.nan}
    start = 0 if color == "white" else 1
    prev, spent, pressure = float(base), [], 0
    own = moves[start::2]
    for m in own:
        if m["clk"] is None:
            continue
        spent.append(max(0.0, prev - m["clk"] + inc))
        pressure += m["clk"] < 0.1 * base
        prev = m["clk"]
    if not spent:
        return {"time_mean_per_move": np.nan, "time_pressure_share": np.nan}
    return {"time_mean_per_move": float(np.mean(spent)),
            "time_pressure_share": pressure / len(own)}


def _volatility(moves):
    """Ardışık eval'lerin kazanma olasılığındaki değişimlerinin standart sapması
    (pozisyonun ne kadar çalkantılı/karmaşık olduğunun yaklaşık göstergesi)."""
    w = [cp_to_win_pct(_eval_cp(m)) for m in moves if _eval_cp(m) is not None]
    return float(np.std(np.diff(w))) if len(w) > 2 else 0.0


def _parse_tc(tc):
    m = re.match(r"^(\d+)\+(\d+)$", tc or "")
    return (int(m.group(1)), int(m.group(2))) if m else (None, 0)


def build_rows(game: dict) -> list:
    """Bir oyundan iki satır (Beyaz, Siyah) üretir."""
    h, moves = game["headers"], game["moves"]
    scored = _score_moves(moves)
    base, inc = _parse_tc(h.get("TimeControl"))
    ev = re.match(r"Rated (\w+)", h.get("Event", ""))
    vol = _volatility(moves)
    stats = {c: _side_stats(scored, c) for c in ("white", "black")}
    rows = []
    for color, opp in (("white", "black"), ("black", "white")):
        res = h.get("Result", "*")
        if res == "1/2-1/2":
            outcome = "draw"
        elif res in ("1-0", "0-1"):
            outcome = "win" if (res == "1-0") == (color == "white") else "loss"
        else:
            outcome = "other"
        o = stats[opp]
        row = {
            "game_id": h.get("Site", "").rsplit("/", 1)[-1],
            "player": h["White"] if color == "white" else h["Black"],
            "color": color,
            "target": int(h["WhiteElo"] if color == "white" else h["BlackElo"]),
            "time_class": ev.group(1) if ev else "Unknown",
            "time_control_base": base, "time_increment": inc,
            "num_plies": len(moves), "result": outcome,
            "termination": h.get("Termination", ""),
            "eco": h.get("ECO", ""), "eco_family": h.get("ECO", "?")[:1],
            "opening": h.get("Opening", ""),
            "eval_volatility": vol,
            "opp_pct_best": o["pct_best"], "opp_pct_blunder": o["pct_blunder"],
            "opp_acc_mean": o["acc_mean"], "opp_cp_loss_mean": o["cp_loss_mean"],
        }
        row.update(stats[color])
        row.update(_time_stats(moves, color, base, inc))
        rows.append(row)
    return rows


def build_table(pgn_path: str) -> pd.DataFrame:
    """PGN dosyasındaki tüm oyunlardan özellik tablosu (oyun başına 2 satır)."""
    rows = []
    for g in iter_games(pgn_path):
        rows.extend(build_rows(g))
    return pd.DataFrame(rows)
