// Виведення детектора канцеляризмів у браузері: та сама логіка, що в web/kants_infer.py (models/train_bio.py),
// перенесена на JavaScript. Модель — ONNX (logits: batch × токени × 12 = 4 типи × O/B/I), токенізатор — transformers.js.

export const TYPES = ["A", "B", "C", "E"];
const W = "[\\p{L}\\p{N}_]";                 // \w у Python (re.U)

const ABBR = new Set(["с", "ст", "рис", "табл", "т", "р", "рр", "ім", "див", "напр", "тис", "млн", "млрд", "грн",
  "проф", "акад", "доц", "канд", "д", "вид", "вип", "кн", "ч", "п", "пп", "гл", "розд", "м",
  "обл", "вул", "к", "наук", "філол", "техн", "екон", "мед", "біол", "хім", "фіз", "мат", "пед",
  "іст", "юрид", "соц", "політ", "держ", "укр", "англ", "лат", "рос", "нім", "франц", "ін", "та",
  "тощо", "зокр", "порівн", "ред", "упор", "уклад", "пер", "св", "о", "е", "н", "мал"]);

const END = /[.!?…]+[»")\]]*(?=\s+[«"(\[]?[А-ЯІЇЄҐA-Z0-9])/gu;
const PREV = new RegExp(`((?:${W}|['-])+)(?:(?!${W}).)*$`, "u");

/** Речення тексту: [{start, text}] (як sentences() у Python; речення коротші за minWords слів пропускаємо). */
export function sentences(text, minWords = 4) {
  const out = [];
  for (const para of text.matchAll(/[^\n]+/gu)) {
    const p = para[0], base = para.index;
    let start = 0;
    for (const m of p.matchAll(END)) {
      if (m.index < start) continue;
      const prev = PREV.exec(p.slice(start, m.index + 1));
      const w = prev ? prev[1] : "";
      if (p[m.index] === "." && ([...w].length === 1 || ABBR.has(w.toLowerCase()))) continue;
      out.push([base + start, p.slice(start, m.index + m[0].length)]);
      start = m.index + m[0].length;
    }
    out.push([base + start, p.slice(start)]);
  }
  const res = [];
  for (const [off, s] of out) {
    const lead = s.length - s.trimStart().length, t = s.trim();
    if (t.split(/\s+/u).filter(Boolean).length >= minWords) res.push({ start: off + lead, text: t });
  }
  return res;
}

const TOKEN_RE = new RegExp(`${W}+(?:['-]${W}+)*|(?:(?!${W})\\S)`, "gu");

/** Слова: [[слово, початок, кінець]] — як common.tokenize. */
export function words(text) {
  return [...text.matchAll(TOKEN_RE)].map(m => [m[0], m.index, m.index + m[0].length]);
}

/** Межі підтокенів у тексті. XLM-R ділить текст за пробілами, перед кожним шматком ставить «▁», далі Unigram.
 * transformers.js не дає offset_mapping, тож відновлюємо його: довжину кожного підтокена порівнюємо з
 * символами шматка після NFKC (нормалізатор XLM-R — NFKC-подібний). Повертає {ids, offsets} з <s> і </s>. */
export function encodeWithOffsets(tokenizer, text, maxLen = 160) {
  const ids = [0], offsets = [[0, 0]];
  const unk = tokenizer.unk_token_id ?? 3;
  for (const chunk of text.matchAll(/\S+/gu)) {
    const s = chunk[0], base = chunk.index;
    const pieces = tokenizer.tokenize(s);
    const pids = tokenizer.convert_tokens_to_ids(pieces);
    const chars = [...s];                    // кодові точки
    const cpStart = []; let acc = 0;
    for (const ch of chars) { cpStart.push(acc); acc += ch.length; }
    let ci = 0;                              // поточна кодова точка в шматку
    for (let k = 0; k < pieces.length; k++) {
      let piece = pieces[k];
      if (piece.startsWith("▁")) piece = piece.slice(1);
      const a = ci;
      if (!piece && pids[k] !== unk) {          // окремий «▁»: як у Python, покриває перший символ наступного підтокена
        const sa = a < chars.length ? cpStart[a] : s.length;
        ids.push(pids[k]); offsets.push([base + sa, base + Math.min(s.length, sa + (chars[a] || "").length)]);
        continue;
      }
      if (pids[k] === unk) {
        ci = Math.min(chars.length, ci + 1);
      } else {
        let need = [...piece].length, got = 0;
        while (ci < chars.length && got < need) { got += [...chars[ci].normalize("NFKC")].length; ci++; }
      }
      if (k === pieces.length - 1) ci = chars.length;
      const sa = a < chars.length ? cpStart[a] : s.length, sb = ci < chars.length ? cpStart[ci] : s.length;
      ids.push(pids[k]); offsets.push([base + sa, base + sb]);
    }
  }
  if (ids.length > maxLen - 1) { ids.length = maxLen - 1; offsets.length = maxLen - 1; }
  ids.push(2); offsets.push([0, 0]);
  return { ids, offsets };
}

/** Для кожного слова індекс його першого підтокена (null, якщо слово обрізано) — як align() у Python. */
export function firstTokens(text, wordList, offsets) {
  const owner = new Int32Array(text.length + 1).fill(-1);
  wordList.forEach(([, a, b], w) => { for (let k = a; k < b; k++) owner[k] = w; });
  const first = new Array(wordList.length).fill(null);
  offsets.forEach(([a, b], j) => {
    if (a === b) return;
    for (let k = a; k < b; k++) if (owner[k] >= 0) { if (first[owner[k]] === null) first[owner[k]] = j; break; }
  });
  wordList.forEach(([, a], w) => {
    if (first[w] !== null) return;
    for (let j = 0; j < offsets.length; j++) { const [x, y] = offsets[j]; if (x < y && x <= a && a < y) { first[w] = j; break; } }
  });
  return first;
}

/** Ймовірності O/B/I з логітів одного речення: prob[токен][тип] = [pO, pB, pI]. */
export function softmaxLayers(logits, nTok, offset = 0) {
  const prob = [];
  for (let j = 0; j < nTok; j++) {
    const row = [];
    for (let t = 0; t < TYPES.length; t++) {
      const base = offset + (j * TYPES.length + t) * 3;
      const x = [logits[base], logits[base + 1], logits[base + 2]], m = Math.max(...x);
      const e = x.map(v => Math.exp(v - m)), z = e[0] + e[1] + e[2];
      row.push(e.map(v => v / z));
    }
    prob.push(row);
  }
  return prob;
}

/** Шари для слів (слово бере мітку першого підтокена) з порогами {тип: t} або argmax — як word_preds(). */
export function wordPreds(prob, first, thr) {
  const lab = Object.fromEntries(TYPES.map(t => [t, []]));
  for (const j of first) {
    TYPES.forEach((t, k) => {
      if (j === null) { lab[t].push(0); return; }
      const p = prob[j][k];
      if (thr && t in thr) lab[t].push(1 - p[0] < thr[t] ? 0 : 1 + (p[2] > p[1] ? 1 : 0));
      else lab[t].push(p[1] > p[0] && p[1] >= p[2] ? 1 : p[2] > p[0] && p[2] > p[1] ? 2 : 0);
    });
  }
  for (const t of TYPES) { const L = lab[t]; for (let i = 1; i < L.length; i++) if (L[i] === 1 && L[i - 1]) L[i] = 2; }
  return lab;
}

/** Шари BIO → спани [перше слово, після останнього, тип] — як spans_from_layers(). */
export function spansFromLayers(lab, n) {
  const out = [];
  for (const t of TYPES) {
    let cur = null; const L = lab[t];
    for (let i = 0; i <= n; i++) {
      const x = i < n ? L[i] : 0;
      if (cur !== null && x !== 2) { out.push([cur, i, t]); cur = null; }
      if ((x === 1 || x === 2) && cur === null) cur = i;
    }
  }
  return out.sort((p, q) => p[0] - q[0] || p[1] - q[1] || (p[2] < q[2] ? -1 : 1));
}

/** Речення → спани [{start, end, type, text, conf}]. run(ids, mask, [B, N]) повертає логіти (Float32Array B×N×12):
 * BigInt64Array на вході, будь-який рушій (transformers.js у браузері, onnxruntime-node у тестах).
 * thr — пороги з config.json (kants_thresholds). */
export async function predict(run, tokenizer, texts, thr, maxLen = 160) {
  const encs = texts.map(t => encodeWithOffsets(tokenizer, t, maxLen));
  const n = Math.max(...encs.map(e => e.ids.length));
  const ids = new BigInt64Array(texts.length * n).fill(1n), mask = new BigInt64Array(texts.length * n);
  encs.forEach((e, i) => e.ids.forEach((v, j) => { ids[i * n + j] = BigInt(v); mask[i * n + j] = 1n; }));
  const logits = await run(ids, mask, [texts.length, n]);
  return texts.map((text, i) => {
    const wl = words(text), first = firstTokens(text, wl, encs[i].offsets);
    const nw = first.filter(j => j !== null).length;
    const prob = softmaxLayers(logits, n, i * n * TYPES.length * 3);
    const lab = wordPreds(prob, first.slice(0, nw), thr);
    return spansFromLayers(lab, nw).map(([a, e, t]) => {
      const q = TYPES.indexOf(t);
      let c = 0;
      for (let w = a; w < e; w++) c = Math.max(c, 1 - prob[first[w]][q][0]);
      const s = wl[a][1], f = wl[e - 1][2];
      return { start: s, end: f, type: t, text: text.slice(s, f), conf: Math.round(c * 1000) / 1000 };
    });
  });
}
