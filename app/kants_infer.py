"""Виведення детектора канцеляризмів (XLM-R, окремий шар BIO для кожного типу A, B, C, E).
Код скопійовано без змін логіки з models/train_bio.py і dataset/scripts/common.py курсового проєкту,
щоб сайт не залежав від коду навчання."""
import re
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

TYPES = ["A", "B", "C", "E"]
LAYER = ["O", "B", "I"]
SCHEME = "per_type_bio_words_v1"

ABBR = {"с", "ст", "рис", "табл", "т", "р", "рр", "ім", "див", "напр", "тис", "млн", "млрд", "грн",
        "проф", "акад", "доц", "канд", "д", "вид", "вип", "кн", "ч", "п", "пп", "гл", "розд", "м",
        "обл", "вул", "к", "наук", "філол", "техн", "екон", "мед", "біол", "хім", "фіз", "мат", "пед",
        "іст", "юрид", "соц", "політ", "держ", "укр", "англ", "лат", "рос", "нім", "франц", "ін", "та",
        "тощо", "зокр", "порівн", "ред", "упор", "уклад", "пер", "тис", "св", "о", "е", "н", "мал"}

_END = re.compile(r"[.!?…]+[»\")\]]*(?=\s+[«\"(\[]?[А-ЯІЇЄҐA-Z0-9])")

def sentences(text, min_words=4):
    """Повертає (зсув, речення) для кожного абзацу тексту."""
    out = []
    for para in re.finditer(r"[^\n]+", text):
        p, base, start = para.group(), para.start(), 0
        for m in _END.finditer(p):
            prev = re.search(r"([\w'-]+)\W*$", p[start:m.start() + 1])
            w = prev.group(1) if prev else ""
            if p[m.start()] == "." and (len(w) == 1 or w.lower() in ABBR):
                continue                          # ініціал або скорочення
            out.append((base + start, p[start:m.end()]))
            start = m.end()
        out.append((base + start, p[start:]))
    res = []
    for off, s in out:
        lead = len(s) - len(s.lstrip())
        s = s.strip()
        if len(s.split()) >= min_words:
            res.append((off + lead, s))
    return res



TOKEN_RE = re.compile(r"\w+(?:['-]\w+)*|[^\w\s]", re.U)

def tokenize(text):
    """[(токен, початок, кінець)] — словесні токени з апострофом і дефісом усередині, решта знаків окремо."""
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def align(tok, texts, max_len=160):
    """Токенізація + для кожного слова індекс його першого підтокена (None, якщо слово обрізано)."""
    enc = tok(texts, truncation=True, max_length=max_len, return_offsets_mapping=True)
    firsts, all_words = [], []
    for i, text in enumerate(texts):
        words = tokenize(text)
        owner = [-1] * (len(text) + 1)            # символ → індекс слова
        for w, (_, a, b) in enumerate(words):
            for k in range(a, b):
                owner[k] = w
        first = [None] * len(words)
        for j, (a, b) in enumerate(enc["offset_mapping"][i]):
            if a == b:
                continue
            for k in range(a, b):                  # слово, якому належить перший непробільний символ токена
                if owner[k] >= 0:
                    if first[owner[k]] is None:
                        first[owner[k]] = j
                    break
        # слово без власного токена (злите з попереднім у один підтокен) бере токен, що покриває його початок
        for w, (_, a, b) in enumerate(words):
            if first[w] is None:
                for j, (x, y) in enumerate(enc["offset_mapping"][i]):
                    if x < y and x <= a < y:
                        first[w] = j
                        break
        firsts.append(first); all_words.append(words)
    return enc, firsts, all_words



def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    f = lambda k, v: torch.tensor([b[k] + [v] * (n - len(b[k])) for b in batch])
    return {"input_ids": f("input_ids", pad_id), "attention_mask": f("attention_mask", 0),
            "labels": f("labels", [-100] * len(TYPES))}



def layer_logits(model, input_ids, attention_mask):
    """Логіти форми (batch, токени, тип, O/B/I)."""
    lg = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return lg.view(lg.shape[0], lg.shape[1], len(TYPES), len(LAYER))



def spans_from_layers(lab, n_words):
    """Шари BIO над словами → множина (перше слово, після останнього, тип). Перекриття різних типів дозволені."""
    out = set()
    for t in TYPES:
        cur = None
        L = lab[t]
        for i in range(n_words + 1):
            x = L[i] if i < n_words else 0
            if cur is not None and x != 2:
                out.add((cur, i, t)); cur = None
            if x in (1, 2) and cur is None:
                cur = i                            # I без B теж починає спан
    return out



def word_preds(prob, first, thr=None):
    """prob: (токени, тип, 3) → шари для слів (слово бере мітку свого першого підтокена) і впевненість.

    thr — пороги {тип: t}: слово в спані, якщо 1 - P(O) >= t (тоді B чи I за більшою ймовірністю).
    Без порогів — argmax.
    """
    lab = {t: [] for t in TYPES}
    conf = []
    for j in first:
        if j is None:
            for t in TYPES:
                lab[t].append(0)
            conf.append(0.0); continue
        p = prob[j]
        for k, t in enumerate(TYPES):
            if thr and t in thr:
                lab[t].append(0 if 1 - p[k, 0] < thr[t] else 1 + int(p[k, 1:].argmax()))
            else:
                lab[t].append(int(p[k].argmax()))
        conf.append(float((1 - p[:, 0]).max()))
    # B одразу після слова того ж типу зливаємо в один спан: модель іноді вагається, де почати
    # («було | здійснено аналіз» → два спани A). У розмітці сусідні спани одного типу майже не трапляються
    # (7 на ~6 тис. у silver і UA-GEC), тож злиття безпечне.
    for t in TYPES:
        L = lab[t]
        for i in range(1, len(L)):
            if L[i] == 1 and L[i - 1]:
                L[i] = 2
    return lab, conf



def load_model(path, device=None):
    """Модель і токенізатор зі збереженої теки. Схему перевіряємо, щоб не сплутати зі старими моделями (одна мітка)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForTokenClassification.from_pretrained(path).to(device).eval()
    if getattr(model.config, "kants_scheme", None) != SCHEME:
        raise ValueError(f"{path}: не модель схеми {SCHEME} (стара модель з однією міткою на токен?)")
    return model, AutoTokenizer.from_pretrained(path)



@torch.no_grad()
def predict(model, tok, texts, bs=32, max_len=160):
    """Речення → список спанів [{start, end, type, text, conf}] для кожного. Межі спанів — цілі слова.
    Якщо в моделі збережено пороги за типами (--tune-thresholds), вони застосовуються."""
    thr = getattr(model.config, "kants_thresholds", None)
    model.eval()
    res = []
    for k in range(0, len(texts), bs):
        part = texts[k:k + bs]
        enc, firsts, words = align(tok, part, max_len)
        b = collate([{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
                      "labels": []} for i in range(len(part))], tok.pad_token_id)
        prob = layer_logits(model, b["input_ids"].to(model.device), b["attention_mask"].to(model.device)).softmax(-1).cpu()
        for i, text in enumerate(part):
            first = firsts[i]
            n = sum(j is not None for j in first)   # обрізані слова лише в кінці
            lab, _ = word_preds(prob[i], first[:n], thr)
            out = []
            for a, e, t in sorted(spans_from_layers(lab, n)):
                q = TYPES.index(t)
                c = max(float(1 - prob[i, first[w], q, 0]) for w in range(a, e))
                s, f = words[i][a][1], words[i][e - 1][2]
                out.append({"start": s, "end": f, "type": t, "text": text[s:f], "conf": round(c, 3)})
            res.append(out)
    return res


