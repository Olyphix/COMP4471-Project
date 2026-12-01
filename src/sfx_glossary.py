"""Small, hand-made Japanese SFX -> English glossary for the first Calligrapher samples.

This is a stand-in for the context-aware VLM translation step. Two tables:
  GLOSSARY  hand-picked, manga-context renderings (checked first)
  SITE      ~390 entries from Jan Mitsuko Cash's Japanese SFX Database,
            loaded from sfx_glossary_janmitsuko.tsv
Edit freely, or put an explicit "en" field in the manifest.

Keys are katakana. A key ending in "*" means "this unit repeated 2+ times"
(e.g. "ゴ*" matches ゴゴ, ゴゴゴ, ゴゴゴゴゴ).
"""

import os
import re

GLOSSARY = {
    # impacts / hits
    "ドン": "BOOM",
    "バン": "BANG",
    "ドカン": "KABOOM",
    "ドカ": "WHAM",
    "ガン": "WHAM",
    "ガツン": "WHAM",
    "バキ": "CRACK",
    "ボキ": "SNAP",
    "ドサ": "THUD",
    "バタン": "SLAM",
    "ガシャン": "CRASH",
    "バシャ": "SPLASH",
    # rumbling / menace / crowds
    "ゴ*": "RUMBLE",
    "ド*": "RUMBLE",
    "ゴロゴロ": "RUMBLE",
    "ザワ*": "MURMUR",
    "ワア": "WAAAH",           # crowd cheering (わあー)
    "ワ": "WAAAH",             # ワー
    "バシ": "WHAP",
    "ザワザワ": "MURMUR",
    # body / heart
    "ドキ": "BA-DUMP",
    "ドキドキ": "BA-DUMP",
    "ドクン": "BA-DUMP",
    "ゴクリ": "GULP",
    "ゴク": "GULP",
    "ハッ": "GASP",
    "ハ": "GASP",
    "ハ*": "HA HA",
    "ハァハァ": "PANT PANT",
    "ビク": "FLINCH",
    "ギク": "FLINCH",
    "ピク": "TWITCH",
    "ゾク": "SHIVER",
    "ズキ": "THROB",
    "ギュ": "SQUEEZE",
    # mimetic (gitaigo) -> descriptive words
    "シーン": "SILENCE",
    "ジー": "STARE",
    "ジロ": "GLARE",
    "ニコ": "SMILE",
    "キラ*": "SPARKLE",
    "キラキラ": "SPARKLE",
    "ガーン": "SHOCK",
    # objects / movement
    "ガタ*": "RATTLE",
    "ガタガタ": "RATTLE",
    "ガチャ": "CLICK",
    "カチャ": "CLICK",
    "コツコツ": "TAP TAP",
    "ドタドタ": "STOMP STOMP",
    "パチパチ": "CLAP CLAP",
    "ピンポン": "DING DONG",
    "ヒュー": "WHOOSH",
    "ブン": "WHOOSH",
    "シュ": "SWISH",
    "ポン": "POP",
    "ポタ": "DRIP",
    "バサ": "FLAP",
    # frequent large COO SFX missing from both tables (hand-picked, review later)
    "オオ": "OOOH",
    "アア": "AAAH",
    "ゴッ": "WHAM",
    "ガラッ": "SHHK",          # sliding door
    "ガラ": "SHHK",
    "ゴリ": "GRIND",
    "ガターン": "CLATTER",
    "ガタン": "CLUNK",
    "バリ": "CRACK",
    "ピーポー": "WEE-OO",
    "カーン": "CLANG",
    "カキン": "CLANG",
    "パン": "BANG",
    "ビュン": "WHOOSH",
    "キャー": "EEK",
    "キーン": "VWEEEN",
    "ビッ": "ZIP",
    "ビー": "BEEP",
    "ブオ": "VROOM",
    "バルン": "VROOM",
    "ズバーン": "KA-BLAM",
    "ドドーン": "BOOOM",
    "ドオン": "BOOOM",
    "ボーン": "BOOM",
    "ゴオ": "ROAR",
}

# trailing characters that don't change which word it is
_TRAILING = set("ッっーｰ〜～~!！?？…・。、 　")


def _to_katakana(s: str) -> str:
    out = []
    for ch in s:
        c = ord(ch)
        if 0x3041 <= c <= 0x3096:  # hiragana -> katakana
            out.append(chr(c + 0x60))
        else:
            out.append(ch)
    return "".join(out)


def normalize(ja: str) -> str:
    s = _to_katakana(ja.strip())
    while s and s[-1] in _TRAILING:
        s = s[:-1]
    # drop small tsu / long marks that sit between repeated units (ドッドッ -> ドド)
    return s


def _repeat_unit(s: str):
    """Return the smallest unit u (len 1-3) with s == u * k, k >= 2, else None."""
    for n in range(1, 4):
        if len(s) >= 2 * n and len(s) % n == 0 and s == s[:n] * (len(s) // n):
            return s[:n]
    return None


def _load_tsv(path):
    """Load '<kana variants>\t<English>' lines; first entry for a key wins."""
    table = {}
    if not os.path.exists(path):
        return table
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#") or "\t" not in line:
                continue
            ja, en = line.split("\t", 1)
            for v in re.split(r"[・/]", ja):
                k = normalize(v)
                if k and k not in table:
                    table[k] = en.strip()
    return table


def _normalize_keys(table):
    """Hand keys are written naturally (ゴッ, ジー); store them normalized like queries."""
    out = {}
    for k, v in table.items():
        star = k.endswith("*")
        nk = normalize(k.rstrip("*")) + ("*" if star else "")
        if nk and nk not in out:
            out[nk] = v
    return out


GLOSSARY = _normalize_keys(GLOSSARY)
SITE = _load_tsv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sfx_glossary_janmitsuko.tsv"))


def _lookup_in(table, s):
    if s in table:
        return table[s]
    s2 = s.replace("ッ", "").replace("ー", "")
    if s2 in table:
        return table[s2]
    for cand in (s, s2):
        u = _repeat_unit(cand)
        if u is not None:
            for k in (u + "*", u + u):
                if k in table:
                    return table[k]
    return None


_SMALL_VOWELS = str.maketrans({"ァ": "", "ィ": "", "ゥ": "", "ェ": "", "ォ": ""})
_VOWELS = set("アイウエオ")


_SMALL_TO_FULL = str.maketrans({"ァ": "ア", "ィ": "イ", "ゥ": "ウ", "ェ": "エ", "ォ": "オ"})


def _collapse_vowels(s):
    out = []
    for ch in s:
        if out and ch == out[-1] and ch in _VOWELS:
            continue
        out.append(ch)
    return "".join(out)


def loose(s: str, small: str = "full") -> str:
    """Looser key: drop long marks / wave dashes / dots, turn small vowels into full
    vowels (small="full") or drop them (small="drop"), and collapse runs of the same
    vowel. ゴォォォォ -> ゴオ, ゴオオオオ -> ゴオ, ジ~ッ -> ジ, パァン -> パアン / パン."""
    s = normalize(s)
    for ch in "ーｰ〜～~・…":
        s = s.replace(ch, "")
    s = s.translate(_SMALL_TO_FULL if small == "full" else _SMALL_VOWELS)
    return _collapse_vowels(s)


_LOOSE = {}


def _loose_table(name, table):
    if name not in _LOOSE:
        lt = {}
        for k, v in table.items():
            lk = loose(k.rstrip("*")) + ("*" if k.endswith("*") else "")
            if lk and lk not in lt:
                lt[lk] = v
        _LOOSE[name] = lt
    return _LOOSE[name]


def lookup(ja: str, with_source: bool = False):
    """English word for a Japanese SFX transcription, or None if unknown.
    The hand-made GLOSSARY wins over the Jan Mitsuko Cash database (SITE).
    A bare single kana (e.g. "ド", "バ") is skipped: in COO these are usually
    one piece of a larger SFX."""
    raw = "".join(ja.split())
    s = normalize(ja)
    if not s or (len(s) == 1 and len(raw) == 1):
        return (None, None) if with_source else None
    tables = (("hand", GLOSSARY), ("janmitsuko", SITE))
    for name, table in tables:                      # strict match first
        en = _lookup_in(table, s)
        if en:
            return (en, name) if with_source else en
    for variant in ("full", "drop"):                # then loose spelling match
        ls = loose(ja, variant)
        if len(ls) < 2:                             # too little left to match safely
            continue
        for name, table in tables:
            en = _lookup_in(_loose_table(name, table), ls)
            if en:
                return (en, name + "~loose") if with_source else en
    return (None, None) if with_source else None


if __name__ == "__main__":
    for t in ["ドン", "どーん", "ゴゴゴゴ", "ドドドドド", "ざわざわ", "シーン", "ドキッ", "ガタガタッ", "ハッ", "ぱちぱち", "ゴゴゴゴゴ！", "ドッドッ", "未知"]:
        print(t, "->", lookup(t))
