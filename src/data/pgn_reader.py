"""PGN okuyucu: Lichess PGN dosyasını oyun oyun (akış olarak) okur.

Dosya 93 GB olduğu için belleğe alınmaz; satır satır okunur ve her oyun
bittiğinde tek tek verilir (generator).
"""
import re
from typing import Iterator

# [Anahtar "Değer"] biçimindeki başlık satırı
_HEADER = re.compile(r'\[(\w+)\s+"(.*)"\]')
# Hamle: numara, SAN (hamle yazımı) ve ardından { ... } yorum bloğu
_MOVE = re.compile(r'(\d+)\.{1,3}\s*(\S+?)\s*(?:\{([^}]*)\})?(?=\s|$)')
_EVAL = re.compile(r'\[%eval\s+(#?-?\d+(?:\.\d+)?)\]')
_CLK = re.compile(r'\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]')
_MARK = re.compile(r'(\?\?|\?!|!\?|\?|!!|!)$')


def _clean_san(token):
    """SAN'dan işareti (?, ??, ?! ...) ayırır: ('Nc6', '?!')."""
    m = _MARK.search(token)
    if not m:
        return token, ""
    return token[:m.start()], m.group(1)


def parse_game(lines: list) -> dict:
    """Bir oyunun satırlarından {headers, moves, raw} sözlüğü üretir.

    eval_cp: centipawn (Beyaz bakış açısı, dosyada pawn olarak yazar, x100 yaparız)
    mate:    mat skoru (#-4 -> -4), eval_cp bu durumda None
    clk:     hamleden sonra oyuncunun kalan süresi (saniye)
    """
    headers, move_text = {}, []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("["):
            h = _HEADER.match(s)
            if h:
                headers[h.group(1)] = h.group(2)
        else:
            move_text.append(s)
    text = " ".join(move_text)

    moves = []
    # Oyun sonucu ("1-0" vb.) hamle desenine uymaz, regex onu atlar.
    for m in re.finditer(r'(\d+)\.{1,3}\s*(\S+)\s*(?:\{([^}]*)\})?', text):
        san_raw = m.group(2)
        if san_raw in ("1-0", "0-1", "1/2-1/2", "*") or san_raw.startswith("{"):
            continue
        comment = m.group(3) or ""
        san, mark = _clean_san(san_raw)
        ev = _EVAL.search(comment)
        eval_cp, mate = None, None
        if ev:
            v = ev.group(1)
            if v.startswith("#"):
                mate = int(v[1:])
            else:
                eval_cp = round(float(v) * 100, 2)
        clk = None
        c = _CLK.search(comment)
        if c:
            clk = int(c.group(1)) * 3600 + int(c.group(2)) * 60 + float(c.group(3))
        moves.append({"san": san, "ply": len(moves), "eval_cp": eval_cp,
                      "mate": mate, "clk": clk, "mark": mark})
    return {"headers": headers, "moves": moves, "raw": "".join(lines)}


def iter_raw_games(path: str) -> Iterator[list]:
    """PGN dosyasını akış olarak okuyup her oyunun HAM satır listesini verir.

    Ayrıştırmadan önce hızlı ön süzgeç uygulayabilmek için ayrı tutuldu
    (20 milyon oyunun hepsini regex ile ayrıştırmak çok yavaş olurdu).
    """
    buf = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("[Event ") and buf:
                yield buf
                buf = []
            buf.append(line)
    if buf:
        yield buf


def iter_games(path: str) -> Iterator[dict]:
    """PGN dosyasını akış olarak okuyup oyunları tek tek verir."""
    for lines in iter_raw_games(path):
        yield parse_game(lines)
