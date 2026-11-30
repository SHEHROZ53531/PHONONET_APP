"""Pure-Python helpers (no TensorFlow): noise generator, character encoder, attention highlighting."""
import json, random, re

# ---------------------------------------------------------------- noise (same rules as the paper, Table IV)
VOWELS = set("aeiou")
SIMILAR_SOUND = {"k": "q", "q": "k", "s": "c", "c": "s", "z": "j", "j": "z",
                 "i": "e", "e": "i", "o": "u", "u": "o"}

def perturb_word(word, severity, rng):
    if len(word) < 3:
        return word
    chars = list(word)
    n_perturb = max(1, int(len(chars) * severity)) if severity > 0 else 0
    idxs = rng.sample(range(len(chars)), min(n_perturb, len(chars)))
    for i in sorted(idxs):
        ch = chars[i]
        move = rng.random()
        if ch in VOWELS and move < 0.4:
            chars[i] = ""                         # vowel deletion
        elif ch in SIMILAR_SOUND and 0.4 <= move < 0.75:
            chars[i] = SIMILAR_SOUND[ch]          # similar-sound substitution
        elif move >= 0.75:
            chars[i] = ch * 2                     # letter repetition
    return "".join(chars)

def inject_noise(texts, severity, seed=42):
    """Each word is selected with probability 0.7; n = max(1, floor(s*len)) characters are altered."""
    rng = random.Random(seed)
    return [" ".join(perturb_word(w, severity, rng) if rng.random() < 0.7 else w
                     for w in t.split(" ")) for t in texts]

# ---------------------------------------------------------------- character encoder
class Encoder:
    def __init__(self, path):
        d = json.load(open(path, encoding="utf-8"))
        self.c2i, self.unk = d["char_to_idx"], int(d["unk_idx"])
        self.max_len, self.pad_side = int(d["max_len"]), d["pad_side"]

    def encode(self, text):
        import numpy as np
        ids = [self.c2i.get(ch, self.unk) for ch in text][: self.max_len]
        pad = [0] * (self.max_len - len(ids))
        arr = ids + pad if self.pad_side == "post" else pad + ids
        return np.array([arr], dtype="int32"), len(ids)

# ---------------------------------------------------------------- attention -> HTML
def word_scores(text, char_weights):
    """Sum character attention inside each word. Returns [(token, score or None)] covering the whole text."""
    kept = text[: len(char_weights)]
    out, pos = [], 0
    for tok in re.split(r"(\s+)", kept):
        if tok == "":
            continue
        if tok.isspace():
            out.append((tok, None))
        else:
            out.append((tok, float(sum(char_weights[pos:pos + len(tok)]))))
        pos += len(tok)
    if len(text) > len(kept):
        out.append((text[len(kept):], -1.0))      # truncated part (never seen by the model)
    return out

def highlight_html(text, char_weights, color="255,99,71"):
    items = word_scores(text, char_weights)
    top = max([s for _, s in items if s is not None and s >= 0] or [1.0])
    html = []
    for tok, s in items:
        tok = tok.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if s is None:
            html.append(tok)
        elif s < 0:
            html.append(f'<span style="color:#999;text-decoration:line-through" title="cut off at 128 characters">{tok}</span>')
        else:
            a = 0.08 + 0.85 * (s / top)
            html.append(f'<span style="background:rgba({color},{a:.2f});padding:2px 4px;border-radius:4px;margin:0 1px" title="attention {s:.3f}">{tok}</span>')
    return '<div style="font-size:1.1rem;line-height:2.1rem">' + "".join(html) + "</div>"


def diff_html(orig, noisy):
    """Show the noisy post with every changed word highlighted."""
    o, n = orig.split(" "), noisy.split(" ")
    out = []
    for a, b in zip(o, n):
        b_ = b.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if a != b:
            out.append(f'<span style="background:#ffe8c2;border-radius:4px;padding:1px 4px;color:#7a4b00" title="was: {a}">{b_}</span>')
        else:
            out.append(b_)
    return '<div style="font-size:1.05rem;line-height:2rem">' + " ".join(out) + "</div>"

def top_words(text, char_weights, k=3):
    items = [(t, s) for t, s in word_scores(text, char_weights) if s is not None and s >= 0]
    return sorted(items, key=lambda z: -z[1])[:k]