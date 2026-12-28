"""Сайт «Канцеляризми»: пишете текст — модель розбирає його речення за реченням, підсвічує канцеляризми
і показує їхній тип (A, B, C, E). Виправлень не пропонує (рішення Данила, 23.12.2026).

Детектор — наша модель XLM-R з BIO-розміткою (models/train_bio.py, схема per_type_bio_words_v1, пороги з config.json).

    pip install gradio transformers torch sentencepiece
    pip install -r requirements.txt
    python app.py --model шлях/до/v8_s13              # локально: http://127.0.0.1:7860
    KANTS_MODEL=user/kantseliaryzmy-xlmr python app.py # ваги з Hugging Face (так працює Space)
"""
import argparse, os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
import torch

from kants_infer import load_model, predict, sentences

TYPE_NAME = {"A": "A · порожнє дієслово + віддієслівний іменник", "B": "B · громіздкий прийменниковий зворот",
             "C": "C · штамп", "E": "E · пасив, який можна переписати"}
COLORS = {"A": "#f59e0b", "B": "#3b82f6", "C": "#a855f7", "E": "#10b981"}

def analyze(text):
    text = text or ""
    sents = sentences(text, min_words=1)
    if not sents:
        return [], "Напишіть або вставте текст."
    preds = predict(MODEL, TOK, [s for _, s in sents])
    marks, cards = [], []
    for (off, sent), spans in zip(sents, preds):
        for sp in spans:
            marks.append((off + sp["start"], off + sp["end"], sp["type"]))
            cards.append((sent, sp))
    # підсвітка: шматки тексту з міткою типу (перекриття — за першим спаном)
    hl, pos = [], 0
    for a, b, t in sorted(marks):
        if a < pos:
            continue
        if a > pos:
            hl.append((text[pos:a], None))
        hl.append((text[a:b], t)); pos = b
    hl.append((text[pos:], None))
    if not cards:
        return hl, "✅ Канцеляризмів не знайдено."
    md = f"**Знайдено {len(cards)}** у {len({c[0] for c in cards})} реченнях з {len(sents)}.\n\n"
    last = None
    for sent, sp in cards:
        if sent != last:
            md += f"\n---\n> {sent}\n\n"; last = sent
        md += f"- **«{sp['text']}»** — {TYPE_NAME[sp['type']]} (впевненість {sp['conf']:.2f})\n"
    return hl, md


EXAMPLE = ("В даний час проведення аналізу даних здійснюється нами за допомогою нових методів. "
           "З метою підвищення якості освіти було прийнято рішення про впровадження змін. "
           "Метою статті є визначення ролі громадянського суспільства, в тому числі медіа.")


def build():
    with gr.Blocks(title="Канцеляризми") as demo:
        gr.Markdown("# Перевірка канцеляризмів\nПишіть або вставте текст: модель розбере його речення за реченням, "
                    "підсвітить канцеляризми й покаже їхній тип. "
                    "<span style='color:#f59e0b'>■</span> A  <span style='color:#3b82f6'>■</span> B  "
                    "<span style='color:#a855f7'>■</span> C  <span style='color:#10b981'>■</span> E")
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Textbox(label="Текст", lines=12, placeholder="Напишіть текст українською…")
                with gr.Row():
                    btn = gr.Button("Перевірити", variant="primary")
                    gr.Button("Приклад").click(lambda: EXAMPLE, None, inp)
            with gr.Column(scale=1):
                hl = gr.HighlightedText(label="Знайдене", color_map=COLORS, combine_adjacent=False)
                md = gr.Markdown()
        btn.click(analyze, inp, [hl, md])
        inp.submit(analyze, inp, [hl, md])
        gr.Markdown("<small>Детектор: XLM-RoBERTa base, навчена на silver-розмітці (курсова, 2026). "
                    "Модель лише знаходить канцеляризми й визначає тип; виправлення — за автором.</small>")
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("KANTS_MODEL", "./model"),
                    help="тека з вагами або репозиторій Hugging Face, напр. user/kantseliaryzmy-xlmr")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    MODEL, TOK = load_model(args.model)
    print("модель:", args.model, "пороги:", getattr(MODEL.config, "kants_thresholds", None))
    build().launch(share=args.share, server_name="0.0.0.0", server_port=int(os.environ.get("PORT", args.port)))
