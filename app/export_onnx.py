"""Експорт моделі детектора (XLM-R, 12 логітів = 4 типи × O/B/I) в ONNX для сайту в браузері.
python3 export_onnx.py <тека моделі> <тека виходу>
Пише model.onnx (fp32) і model_quantized.onnx (int8, динамічне квантування), копіює config.json і файли токенізатора,
перевіряє, що ONNX fp32 збігається з PyTorch."""
import sys, os, shutil, glob
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out + "/onnx", exist_ok=True)
tok = AutoTokenizer.from_pretrained(src)
model = AutoModelForTokenClassification.from_pretrained(src).eval()
enc = tok(["Проведення аналізу здійснюється на даний момент шляхом опитування.", "Коротко.",
           "У зв'язку з тим, що комісією було прийнято рішення, роботу зупинено."], padding=True, return_tensors="pt")
with torch.no_grad():
    ref = model(**enc).logits.numpy()   # до експорту: трасування може змінити стан моделі


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


fp32 = out + "/onnx/model.onnx"
torch.onnx.export(Wrap(model), (enc["input_ids"], enc["attention_mask"]), fp32, input_names=["input_ids", "attention_mask"],
                  output_names=["logits"], dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                                         "logits": {0: "batch", 1: "seq"}}, opset_version=17, dynamo=False)
from onnxruntime.quantization import quantize_dynamic, QuantType
q = out + "/onnx/model_quantized.onnx"
quantize_dynamic(fp32, q, weight_type=QuantType.QInt8)
import onnxruntime as ort
feed = {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()}
for p in (fp32, q):
    o = ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, feed)[0]
    m = enc["attention_mask"].numpy().astype(bool)
    print(os.path.basename(p), f"{os.path.getsize(p) / 2**20:.0f} МБ", "макс. різниця логітів (справжні токени)", float(np.abs(o - ref)[m].max()))
for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model"]:
    if os.path.exists(os.path.join(src, f)): shutil.copy(os.path.join(src, f), out)
print("готово:", sorted(os.listdir(out)), sorted(os.listdir(out + "/onnx")))
