# Клітинка Kaggle: експорт v8_s42 в ONNX для сайту в браузері і завантаження в репозиторій моделі на Hugging Face.
# Потрібні: секрет Kants (токен HF з правом write), Internet. Ваги беруться з /kaggle/working (якщо сесія жива) або з HF.
# Перевірка якості: спани квантованої моделі порівнюються зі спанами повної (fp32) на 600 реченнях silver test, без еталона.
import subprocess, sys, os, glob, json, re
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)
import numpy as np, torch, onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoTokenizer, AutoModelForTokenClassification
from huggingface_hub import HfApi, snapshot_download

DRY = os.environ.get("KANTS_DRY")  # локальна перевірка без завантаження
if DRY:
    M, MODEL_REPO, api = DRY, None, None
else:
    from kaggle_secrets import UserSecretsClient
    api = HfApi(token=UserSecretsClient().get_secret("Kants"))
    MODEL_REPO = api.whoami()["name"] + "/kantseliaryzmy-xlmr"
    loc = glob.glob('/kaggle/**/v8_s42/config.json', recursive=True)
    M = loc[0].rsplit('/', 1)[0] if loc else snapshot_download(MODEL_REPO, token=api.token)
print("модель:", M)
OUT = "/kaggle/working/onnx_export" if not DRY else "/tmp/onnx_export"
os.makedirs(OUT, exist_ok=True)

# --- те саме виведення, що на сайті (kants.js) і в kants_infer.py ---
TYPES = ["A", "B", "C", "E"]
TOKEN_RE = re.compile(r"\w+(?:['-]\w+)*|[^\w\s]", re.U)
def first_tokens(text, offs):
    words = [(m.start(), m.end()) for m in TOKEN_RE.finditer(text)]
    owner = [-1] * (len(text) + 1)
    for w, (a, b) in enumerate(words):
        for k in range(a, b): owner[k] = w
    first = [None] * len(words)
    for j, (a, b) in enumerate(offs):
        if a == b: continue
        for k in range(a, b):
            if owner[k] >= 0:
                if first[owner[k]] is None: first[owner[k]] = j
                break
    for w, (a, b) in enumerate(words):
        if first[w] is None:
            for j, (x, y) in enumerate(offs):
                if x < y and x <= a < y: first[w] = j; break
    return words, first
def spans(prob, words, first, thr):
    n = sum(j is not None for j in first); first = first[:n]
    lab = {t: [] for t in TYPES}
    for j in first:
        p = prob[j]
        for k, t in enumerate(TYPES):
            lab[t].append(0 if 1 - p[k, 0] < thr[t] else 1 + int(p[k, 1:].argmax())) if thr else lab[t].append(int(p[k].argmax()))
    out = set()
    for t in TYPES:
        L = lab[t]
        for i in range(1, len(L)):
            if L[i] == 1 and L[i - 1]: L[i] = 2
        cur = None
        for i in range(n + 1):
            x = L[i] if i < n else 0
            if cur is not None and x != 2: out.add((words[cur][0], words[i - 1][1], t)); cur = None
            if x in (1, 2) and cur is None: cur = i
    return out

tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForTokenClassification.from_pretrained(M).eval()
thr = getattr(model.config, "kants_thresholds", None)
test = sorted(glob.glob('/kaggle/working/kantseliaryzmy/dataset/silver_noD/*_v1.jsonl') + glob.glob('/kaggle/input/**/silver_noD/*_v1.jsonl', recursive=True)
              + (glob.glob('/mnt/project-files/kantseliaryzmy/dataset/silver_noD/*_v1.jsonl') if DRY else []))
texts = []
for f in test[:40]:
    texts += [json.loads(l)["text"] for l in open(f, encoding="utf-8")][:15]
texts = texts[:600] or ["Проведення аналізу здійснюється на даний момент шляхом опитування."]
print("речень для перевірки:", len(texts))

def run(fn):  # fn(ids, mask) -> logits (B, T, 12)
    res = []
    for i in range(0, len(texts), 32):
        part = texts[i:i + 32]
        enc = tok(part, truncation=True, max_length=160, padding=True, return_offsets_mapping=True)
        lg = fn(np.array(enc["input_ids"], dtype=np.int64), np.array(enc["attention_mask"], dtype=np.int64))
        lg = lg.reshape(lg.shape[0], lg.shape[1], 4, 3)
        prob = np.exp(lg - lg.max(-1, keepdims=True)); prob /= prob.sum(-1, keepdims=True)
        for k, t in enumerate(part):
            w, f = first_tokens(t, [tuple(o) for o in enc["offset_mapping"][k]])
            res.append(spans(prob[k], w, f, thr))
    return res

class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, input_ids, attention_mask): return self.m(input_ids=input_ids, attention_mask=attention_mask).logits
with torch.no_grad():
    ref = run(lambda i, m: model(input_ids=torch.tensor(i), attention_mask=torch.tensor(m)).logits.numpy())
ex = tok(["Проведення аналізу здійснюється.", "Коротко."], padding=True, return_tensors="pt")
fp32 = f"{OUT}/model_fp32.onnx"
torch.onnx.export(Wrap(model), (ex["input_ids"], ex["attention_mask"]), fp32, input_names=["input_ids", "attention_mask"],
                  output_names=["logits"], dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}, "logits": {0: "b", 1: "s"}},
                  opset_version=17, dynamo=False)
variants = {"int8": dict(per_channel=False), "int8_per_channel": dict(per_channel=True),
            "int8_embeddings_only": dict(op_types_to_quantize=["Gather"])}  # ≈540 МБ: квантуємо лише таблицю ембедінгів
for name, kw in variants.items():
    quantize_dynamic(fp32, f"{OUT}/model_{name}.onnx", weight_type=QuantType.QInt8, **kw)
scores = {}
for name in ["fp32"] + list(variants):
    p = f"{OUT}/model_{name}.onnx"
    s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    got = run(lambda i, m: s.run(None, {"input_ids": i, "attention_mask": m})[0])
    same = sum(a == b for a, b in zip(got, ref)) / len(ref)
    tp = sum(len(a & b) for a, b in zip(got, ref)); n_ref = sum(map(len, ref)); n_got = sum(map(len, got))
    f1 = 2 * tp / (n_ref + n_got) if n_ref + n_got else 1.0
    scores[name] = (same, f1)
    print(f"{name:18} {os.path.getsize(p) / 2**20:6.0f} МБ  однакові речення {same:.3f}  F1 спанів відносно fp32 {f1:.3f}")
size = lambda n: os.path.getsize(f"{OUT}/model_{n}.onnx")
ok = [n for n in variants if scores[n][1] >= 0.98]
best = min(ok, key=size) if ok else "fp32"   # найменший файл серед тих, що майже не відрізняються від fp32
print("для сайту беру:", best)
if not DRY:
    api.upload_file(path_or_fileobj=f"{OUT}/model_{best}.onnx", path_in_repo="onnx/model_quantized.onnx", repo_id=MODEL_REPO)
    print("Готово:", f"https://huggingface.co/{MODEL_REPO}/tree/main/onnx")
