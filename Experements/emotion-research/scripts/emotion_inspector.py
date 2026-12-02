#!/usr/bin/env python3
"""Interactive inspector: which functional emotions fire for a prompt?

Give the tool an arbitrary prompt.  It runs Qwen3-32B-FP8 once, captures the
residual stream after every transformer block, and projects every token onto
the (debiased) emotion vectors.  A small web UI shows:

* the token strip coloured by the selected emotion;
* a token × emotion heatmap for the selected layer;
* how each emotion's mean projection evolves across all 64 layers;
* the top emotions at the selected layer, with peak token and value;
* optionally, a generated continuation (analysed together with the prompt).

The model and vectors are loaded once at server start, so repeated prompts are
fast.  The UI is plain HTML/CSS/JS (no external CDN), served by FastAPI.

Usage inside the GPU container::

    cd /work/emotion-research
    python3 scripts/emotion_inspector.py --serve --port 8765

Then open ``http://<container-ip>:8765`` from the host.  On this machine the
container IP is usually ``172.17.0.2``::

    docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' emotion-work

One-shot CLI (no server)::

    python3 scripts/emotion_inspector.py --prompt "Мне страшно и одиноко"

Options: ``--vectors`` (raw or debiased npz), ``--layer`` default layer,
``--top-k``, ``--model-path``, ``--host``/``--port``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pydantic import BaseModel, Field  # noqa: E402

from src.model.loader import load_model  # noqa: E402
from src.utils.common import (load_configs, model_path, resolve_path,  # noqa: E402
                              results_root)


# ---------------------------------------------------------------------------
# resources
# ---------------------------------------------------------------------------
class Inspector:
    """Loaded model + emotion vectors + tiny analysis cache."""

    def __init__(self, args):
        self.args = args
        cfg = load_configs(args.config_dir)
        model_cfg = dict(cfg["model"])
        if args.model_path:
            model_cfg["local_path"] = args.model_path
        print("[inspector] loading model ...", flush=True)
        lm = load_model(model_cfg)
        self.model = lm.model
        self.tokenizer = lm.tokenizer
        self.arch = lm.architecture
        self.n_layers = int(self.arch["num_hidden_layers"])
        self.hidden_size = int(self.arch["hidden_size"])
        self.device = next(self.model.parameters()).device

        vec_path = args.vectors
        if not vec_path:
            res = results_root(cfg)
            for candidate in (os.path.join(res, "03_debias", "vectors_debiased.npz"),
                              os.path.join(res, "02_vectors", "emotion_vectors.npz")):
                if os.path.exists(candidate):
                    vec_path = candidate
                    break
        if not vec_path or not os.path.exists(vec_path):
            raise FileNotFoundError(
                "emotion-vector artefact not found; run debiasing or pass --vectors")
        z = np.load(vec_path, allow_pickle=True)
        vectors = np.asarray(z["vectors"], dtype=np.float32)  # [E, L, D]
        names = [str(x) for x in z["emotion_names"]]
        if vectors.ndim != 3 or vectors.shape[1] != self.n_layers:
            raise ValueError(f"{vec_path}: vectors {vectors.shape}, model has "
                             f"{self.n_layers} layers")
        if len(names) != vectors.shape[0]:
            raise ValueError("emotion_names length mismatch")
        # unit directions per layer, so projections are cosine-like
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        self.vectors = (vectors / np.maximum(norms, 1e-12)).astype(np.float32)
        self.names = names
        self.vec_path = os.path.abspath(vec_path)
        self.cache: OrderedDict[str, dict] = OrderedDict()
        self.cache_max = 6
        self.lock = threading.Lock()
        print(f"[inspector] ready: {len(names)} emotions, {self.n_layers} layers, "
              f"vectors={self.vec_path}", flush=True)

    # ------------------------------------------------------------------ model
    @torch.inference_mode()
    def _forward(self, ids: torch.Tensor):
        """Capture per-layer, per-token projections [T, E] for all layers."""
        layer_vectors = {l: torch.from_numpy(self.vectors[:, l, :]).contiguous()
                         for l in range(self.n_layers)}
        out: dict[int, np.ndarray] = {}
        handles = []

        def make_hook(layer_idx):
            def hook(module, args_, output):
                h = output[0] if isinstance(output, tuple) else output
                hf = h.float()
                hn = hf / hf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                V = layer_vectors[layer_idx].to(h.device)
                proj = torch.einsum("btd,ed->bte", hn, V)
                out[layer_idx] = proj[0].detach().to("cpu", torch.float32).numpy()
                return None
            return hook

        for l in range(self.n_layers):
            handles.append(self.model.model.layers[l].register_forward_hook(make_hook(l)))
        try:
            self.model.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                             use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return out

    def _tokenize(self, prompt: str, use_chat_template: bool):
        if use_chat_template:
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True)
            enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        else:
            text = prompt
            enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=True)
        return text, enc["input_ids"], enc["attention_mask"]

    def _tokens(self, ids: torch.Tensor) -> list[dict]:
        out = []
        for tid in ids[0].tolist():
            raw = self.tokenizer.convert_ids_to_tokens(int(tid))
            try:
                piece = self.tokenizer.decode([int(tid)], skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False)
            except Exception:  # noqa: BLE001
                piece = str(raw)
            out.append({"id": int(tid), "token": str(piece), "raw": str(raw),
                        "text": str(piece)})
        return out

    def _generate(self, ids: torch.Tensor, max_new_tokens: int, temperature: float,
                  top_p: float, seed: int) -> torch.Tensor:
        torch.manual_seed(int(seed))
        attention = torch.ones_like(ids)
        do_sample = temperature is not None and float(temperature) > 0
        out = self.model.generate(
            input_ids=ids,
            attention_mask=attention,
            max_new_tokens=int(max_new_tokens),
            do_sample=do_sample,
            temperature=float(temperature) if do_sample else 1.0,
            top_p=float(top_p),
            top_k=0,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        return out

    # --------------------------------------------------------------- analyze
    def analyze(self, prompt: str, *, generate: bool = False,
                max_new_tokens: int = 80, temperature: float = 0.7,
                top_p: float = 0.95, start_token: int = 0,
                use_chat_template: bool = False, seed: int = 42) -> dict[str, Any]:
        if not prompt or not prompt.strip():
            raise ValueError("prompt is empty")
        with self.lock:
            text, ids, _ = self._tokenize(prompt, use_chat_template)
            ids = ids.to(self.device)
            generated_start = None
            generated_text = None
            if generate:
                full = self._generate(ids, max_new_tokens, temperature, top_p, seed)
                generated_start = int(ids.shape[1])
                generated_text = self.tokenizer.decode(
                    full[0, generated_start:], skip_special_tokens=True)
                ids = full
                if ids.shape[1] > 2048:
                    cut = ids.shape[1] - 2048
                    ids = ids[:, -2048:]
                    generated_start = max(0, generated_start - cut)
            proj = self._forward(ids)
            aid = uuid.uuid4().hex[:12]
            tokens = self._tokens(ids)
            rec = {
                "id": aid,
                "prompt": prompt,
                "text_sent_to_model": text,
                "tokens": tokens,
                "n_tokens": len(tokens),
                "generated_start": generated_start,
                "generated_text": generated_text,
                "start_token": int(start_token),
                "layers": list(range(self.n_layers)),
                "emotion_names": self.names,
                "proj": proj,
                "created_at": time.time(),
            }
            self.cache[aid] = rec
            while len(self.cache) > self.cache_max:
                self.cache.popitem(last=False)
            return self.payload(rec, self._default_layer(), start_token)

    def _default_layer(self) -> int:
        l = int(self.args.layer)
        return max(0, min(self.n_layers - 1, l))

    def _layer_payload(self, rec: dict, layer: int, start: int) -> dict[str, Any]:
        layer = max(0, min(self.n_layers - 1, int(layer)))
        mat = rec["proj"][layer]  # [T, E]
        start = max(0, min(int(start), len(rec["tokens"]) - 1))
        valid = mat[start:] if start < len(mat) else mat
        means = valid.mean(axis=0)
        maxs = valid.max(axis=0)
        order = np.argsort(-means)
        top = []
        for e in order[:max(5, int(self.args.top_k))]:
            e = int(e)
            peak = int(np.argmax(mat[:, e])) + start
            peak = max(0, min(peak, len(rec["tokens"]) - 1))
            top.append({
                "emotion": self.names[e],
                "mean": float(means[e]),
                "max": float(maxs[e]),
                "peak_token": peak,
            })
        return {
            "layer": layer,
            "start_token": start,
            "matrix": np.round(mat, 4).tolist(),
            "means": np.round(means, 5).tolist(),
            "maxs": np.round(maxs, 5).tolist(),
            "top": top,
        }

    def payload(self, rec: dict, layer: int, start: int) -> dict[str, Any]:
        base = {
            "id": rec["id"],
            "prompt": rec["prompt"],
            "tokens": rec["tokens"],
            "n_tokens": rec["n_tokens"],
            "generated_start": rec["generated_start"],
            "generated_text": rec["generated_text"],
            "emotion_names": self.names,
            "layers": rec["layers"],
            "default_layer": layer,
            "default_start": max(0, min(int(start), rec["n_tokens"] - 1)),
        }
        base.update(self._layer_payload(rec, layer, start))
        return base

    def layer(self, aid: str, layer: int, start: int) -> dict[str, Any] | None:
        rec = self.cache.get(aid)
        if rec is None:
            return None
        return self._layer_payload(rec, layer, start)

    def curve(self, aid: str, emotion: str, start: int) -> dict[str, Any] | None:
        rec = self.cache.get(aid)
        if rec is None or emotion not in self.names:
            return None
        e = self.names.index(emotion)
        start = max(0, min(int(start), rec["n_tokens"] - 1))
        means, maxs = [], []
        for l in range(self.n_layers):
            mat = rec["proj"][l]
            valid = mat[start:]
            means.append(float(valid[:, e].mean()))
            maxs.append(float(valid[:, e].max()))
        return {"emotion": emotion, "start_token": start,
                "means": np.round(means, 5).tolist(),
                "maxs": np.round(maxs, 5).tolist()}


# ---------------------------------------------------------------------------
# web app
# ---------------------------------------------------------------------------
HTML = r"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Emotion Inspector — Qwen3-32B</title>
<style>
:root { color-scheme: dark; --bg:#0b1020; --panel:#121a2e; --panel2:#0e1526;
        --text:#e8eefc; --muted:#8fa0c0; --line:#263451; --accent:#6ea8fe;
        --red:#ff6b6b; --blue:#5b8cff; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--text);
       font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; }
header { padding:18px 22px 10px; border-bottom:1px solid var(--line);
         display:flex; justify-content:space-between; align-items:baseline; gap:16px; }
h1 { font-size:19px; margin:0; font-weight:650; letter-spacing:.2px; }
h1 span { color:var(--accent); }
.sub { color:var(--muted); font-size:12px; }
main { max-width:1500px; margin:0 auto; padding:18px 22px 60px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:12px;
        padding:14px; margin-bottom:14px; }
label { color:var(--muted); font-size:12px; display:block; margin-bottom:5px; }
textarea, input, select, button { font:inherit; }
textarea { width:100%; min-height:96px; resize:vertical; background:var(--panel2);
           color:var(--text); border:1px solid var(--line); border-radius:9px; padding:10px; }
input[type=number] { width:92px; background:var(--panel2); color:var(--text);
                     border:1px solid var(--line); border-radius:7px; padding:6px; }
select { background:var(--panel2); color:var(--text); border:1px solid var(--line);
         border-radius:7px; padding:6px; }
button { background:#1d3a6e; color:#dbe8ff; border:1px solid #315a9b;
         border-radius:8px; padding:8px 14px; cursor:pointer; }
button:hover { background:#254984; }
button:disabled { opacity:.5; cursor:wait; }
.row { display:flex; gap:14px; flex-wrap:wrap; align-items:flex-end; }
.row > div { display:flex; flex-direction:column; }
.check { display:flex; gap:7px; align-items:center; color:var(--text); font-size:13px;
         user-select:none; }
.check input { accent-color:var(--accent); }
.status { color:var(--muted); font-size:12px; min-height:18px; }
.error { color:#ffb4b4; }
.grid { display:grid; grid-template-columns: 1.35fr .9fr; gap:14px; }
@media (max-width:1050px) { .grid { grid-template-columns:1fr; } }
.toplist { display:flex; flex-direction:column; gap:6px; }
.toprow { display:grid; grid-template-columns:150px 1fr 64px; gap:8px; align-items:center;
          cursor:pointer; padding:3px 5px; border-radius:6px; }
.toprow:hover, .toprow.active { background:#1a2742; }
.toprow .bar { height:9px; border-radius:5px; background:linear-gradient(90deg,#315a9b,#6ea8fe); }
.toprow .val { color:var(--muted); font-variant-numeric:tabular-nums; text-align:right; font-size:12px; }
#tokenstrip { line-height:2.15; font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
              word-break:break-word; max-height:230px; overflow:auto; padding:6px;
              background:var(--panel2); border-radius:8px; border:1px solid var(--line); }
.tok { padding:2px 3px; border-radius:4px; cursor:pointer; border:1px solid transparent; }
.tok:hover { border-color:#8fa0c0; }
.tok.sel { outline:2px solid #fff; }
.tok.gen { text-decoration:underline; text-decoration-color:#7ee2a8; }
#heatwrap { overflow:auto; max-height:410px; border:1px solid var(--line); border-radius:8px; }
#heat { display:block; cursor:crosshair; }
#curve { width:100%; height:260px; }
.legend { display:flex; gap:12px; flex-wrap:wrap; color:var(--muted); font-size:12px; margin-top:6px; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:5px; }
.detail { color:var(--muted); font-size:12px; white-space:pre-wrap; }
.genbox { white-space:pre-wrap; background:var(--panel2); border:1px solid var(--line);
          border-radius:8px; padding:9px; margin-top:8px; color:#cfe1ff; }
#tooltip { position:fixed; pointer-events:none; background:#0a1222; border:1px solid #3b5180;
           border-radius:7px; padding:6px 8px; font-size:12px; display:none; z-index:99; }
.mono { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
.hint { color:var(--muted); font-size:12px; margin-top:4px; }
</style>
</head>
<body>
<header>
  <div><h1>Emotion <span>Inspector</span> · Qwen3-32B-FP8</h1>
  <div class="sub">residual stream → emotion vectors → per-token projections</div></div>
  <div class="sub" id="meta">server not used yet</div>
</header>
<main>
  <div class="card">
    <label for="prompt">Промпт</label>
    <textarea id="prompt" placeholder="Например: Я стою перед закрытой дверью и не знаю, что за ней...">Я стою перед закрытой дверью и не знаю, что за ней. Внутри тихо, и я не решаюсь постучать.</textarea>
    <div class="row" style="margin-top:10px">
      <div><label for="layer">Слой</label><input id="layer" type="number" min="0" max="63" value="32"></div>
      <div><label for="start">С какого токена усреднять</label><input id="start" type="number" min="0" value="0"></div>
      <div><label class="check"><input id="generate" type="checkbox"> Сгенерировать ответ</label>
           <div style="display:flex; gap:8px; align-items:center; margin-top:4px">
             <input id="maxNew" type="number" min="1" max="512" value="80">
             <span class="hint">токенов</span>
           </div></div>
      <div><label for="temp">temperature</label><input id="temp" type="number" min="0" max="2" step="0.1" value="0.7"></div>
      <div><label class="check"><input id="chat" type="checkbox"> chat template</label></div>
      <button id="run">Анализировать</button>
      <div class="status" id="status"></div>
    </div>
  </div>

  <div id="results" style="display:none">
    <div class="grid">
      <div>
        <div class="card">
          <div class="row" style="justify-content:space-between">
            <div><label>Токены</label><div class="hint" id="tokenHint">цвет — выбранная эмоция на текущем слое; клик — детали</div></div>
            <div><label for="emoSelect">Эмоции на heatmap</label>
                 <select id="emoSelect" multiple size="6" style="min-width:220px"></select></div>
          </div>
          <div id="tokenstrip"></div>
          <div id="genbox" class="genbox" style="display:none"></div>
        </div>
        <div class="card">
          <div class="row" style="justify-content:space-between">
            <div><label>Heatmap: токены × эмоции</label>
                 <div class="hint">красный — положительная проекция, синий — отрицательная; клик по ячейке</div></div>
            <div class="status" id="heatInfo"></div>
          </div>
          <div id="heatwrap"><canvas id="heat"></canvas></div>
          <div class="detail" id="detail" style="margin-top:8px"></div>
        </div>
      </div>
      <div>
        <div class="card">
          <label>Топ эмоций на слое <span id="layerLabel">32</span></label>
          <div class="toplist" id="toplist"></div>
        </div>
        <div class="card">
          <label>Средняя проекция по слоям</label>
          <svg id="curve" viewBox="0 0 900 260" preserveAspectRatio="none"></svg>
          <div class="legend" id="legend"></div>
        </div>
      </div>
    </div>
  </div>
  <div id="tooltip"></div>
</main>

<script>
const $ = (id) => document.getElementById(id);
let S = {id:null, tokens:[], n:0, names:[], matrix:[], means:[], top:[], layer:32,
         start:0, genStart:null, selected:[], active:null, curves:{}, selToken:null};
const COLORS = ["#6ea8fe","#ffb86b","#7ee2a8","#ff8fb1","#c49bff","#6be0e0",
                "#f2e06b","#ff9f6b","#9bd16b","#d38bff","#8bb8ff","#ff7a7a"];
const tooltip = $("tooltip");
function showTip(ev, html) {
  tooltip.innerHTML = html; tooltip.style.display = "block";
  tooltip.style.left = Math.min(innerWidth-260, ev.clientX+14)+"px";
  tooltip.style.top = Math.min(innerHeight-90, ev.clientY+14)+"px";
}
function hideTip(){ tooltip.style.display="none"; }
function esc(s){ return String(s).replace(/[&<>"]/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
function fmt(v){ return (v>=0?"+":"") + Number(v).toFixed(3); }
function emoIndex(e){ return S.names.indexOf(e); }
function matrixAt(e){ const j=emoIndex(e); return S.matrix.map(row=>row[j]); }
function color(v, scale){
  const a = Math.min(1, Math.abs(v)/(scale||1e-9));
  if (v >= 0) return `rgba(255,90,90,${0.12+0.85*a})`;
  return `rgba(80,130,255,${0.12+0.85*a})`;
}
function setStatus(t, err){ $("status").textContent=t; $("status").className="status"+(err?" error":""); }

async function analyze(){
  const prompt = $("prompt").value.trim();
  if(!prompt){ setStatus("промпт пуст", true); return; }
  setStatus("считаю..."); $("run").disabled=true;
  try {
    const res = await fetch("/api/analyze", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({prompt, generate:$("generate").checked,
        max_new_tokens:Number($("maxNew").value)||80,
        temperature:Number($("temp").value),
        start_token:Number($("start").value)||0,
        use_chat_template:$("chat").checked, seed:42})
    });
    const data = await res.json();
    if(!res.ok) throw new Error(data.detail || JSON.stringify(data));
    S = {id:data.id, tokens:data.tokens, n:data.n_tokens, names:data.emotion_names,
         matrix:data.matrix, means:data.means, top:data.top, layer:data.layer,
         start:data.start_token, genStart:data.generated_start,
         selected:[], active:null, curves:{}, selToken:null};
    S.selected = data.top.slice(0,6).map(t=>t.emotion);
    S.active = S.selected[0] || S.names[0];
    $("results").style.display="block";
    $("layer").value = S.layer; $("layer").max = data.layers.length-1;
    $("layerLabel").textContent = S.layer;
    $("meta").textContent = `${S.n} токенов · ${S.names.length} эмоций · ${data.layers.length} слоёв`;
    if(data.generated_text){
      $("genbox").style.display="block";
      $("genbox").textContent = "Сгенерировано: " + data.generated_text;
    } else { $("genbox").style.display="none"; }
    populateSelect();
    renderAll();
    setStatus("готово");
  } catch(e){ setStatus("ошибка: "+e.message, true); console.error(e); }
  finally { $("run").disabled=false; }
}

function populateSelect(){
  const sel = $("emoSelect"); sel.innerHTML="";
  S.names.forEach((name,i)=>{
    const o=document.createElement("option"); o.value=name; o.textContent=name;
    if(S.selected.includes(name)) o.selected=true; sel.appendChild(o);
  });
}

async function fetchLayer(){
  if(!S.id) return;
  setStatus("загружаю слой...");
  const res = await fetch(`/api/layer?id=${encodeURIComponent(S.id)}&layer=${S.layer}&start=${S.start}`);
  const data = await res.json();
  if(!res.ok) { setStatus("ошибка слоя", true); return; }
  S.matrix=data.matrix; S.means=data.means; S.top=data.top; S.layer=data.layer;
  $("layerLabel").textContent=S.layer;
  renderAll(); setStatus("");
}

async function fetchCurves(){
  if(!S.id) return;
  for(const emo of S.selected){
    if(S.curves[emo]) continue;
    const res=await fetch(`/api/curve?id=${encodeURIComponent(S.id)}&emotion=${encodeURIComponent(emo)}&start=${S.start}`);
    if(res.ok){ S.curves[emo]=await res.json(); }
  }
  drawCurve();
}

function renderAll(){ renderTokens(); renderHeat(); renderTop(); drawCurve(); fetchCurves(); }

function renderTokens(){
  const wrap=$("tokenstrip"); wrap.innerHTML="";
  if(!S.active) return;
  const vals=matrixAt(S.active); const m=Math.max(1e-9,...vals.map(Math.abs));
  S.tokens.forEach((t,i)=>{
    const sp=document.createElement("span");
    sp.className="tok"+(i===S.selToken?" sel":"")+(S.genStart!==null && i>=S.genStart?" gen":"");
    sp.textContent=t.text || t.token || " ";
    sp.style.background=color(vals[i]||0,m);
    sp.title=`${i}: ${t.token}\n${S.active}: ${fmt(vals[i]||0)}`;
    sp.onclick=()=>{ S.selToken=i; renderTokens(); renderDetail(); };
    wrap.appendChild(sp);
  });
}

function selectedEmotions(){
  const opts=[...$("emoSelect").selectedOptions].map(o=>o.value);
  return opts.length?opts:S.selected;
}

function renderHeat(){
  const emos=selectedEmotions(); if(!emos.length) return;
  const tokens=S.tokens; const nT=tokens.length;
  const cell=Math.max(7, Math.min(26, Math.floor(1050/Math.max(1,nT))));
  const left=170, top=24, rowH=22, w=left+nT*cell+12, h=top+emos.length*rowH+8;
  const cv=$("heat"); cv.width=w; cv.height=h;
  cv.style.width=w+"px"; cv.style.height=h+"px";
  const ctx=cv.getContext("2d"); ctx.clearRect(0,0,w,h);
  ctx.fillStyle="#0e1526"; ctx.fillRect(0,0,w,h);
  ctx.font="12px ui-monospace, monospace"; ctx.textBaseline="middle";
  emos.forEach((emo,ri)=>{
    const vals=matrixAt(emo); const scale=Math.max(1e-9,...vals.map(Math.abs));
    ctx.fillStyle="#cfe1ff"; ctx.textAlign="right";
    ctx.fillText(emo.length>22?emo.slice(0,21)+"…":emo, left-8, top+ri*rowH+rowH/2);
    vals.forEach((v,ci)=>{
      ctx.fillStyle=color(v,scale);
      ctx.fillRect(left+ci*cell, top+ri*rowH, Math.max(1,cell-1), rowH-2);
    });
  });
  // token tick labels every k
  ctx.fillStyle="#8fa0c0"; ctx.textAlign="center"; ctx.font="10px ui-monospace, monospace";
  const every=Math.max(1, Math.ceil(nT/28));
  for(let i=0;i<nT;i+=every){ ctx.fillText(String(i), left+i*cell+cell/2, 12); }
  cv.onmousemove=(ev)=>{
    const r=cv.getBoundingClientRect(); const x=ev.clientX-r.left, y=ev.clientY-r.top;
    const ci=Math.floor((x-left)/cell), ri=Math.floor((y-top)/rowH);
    if(ci>=0&&ci<nT&&ri>=0&&ri<emos.length){
      const v=matrixAt(emos[ri])[ci];
      showTip(ev, `<b>${esc(tokens[ci].token)}</b> · токен ${ci}<br>${esc(emos[ri])}: ${fmt(v)} · слой ${S.layer}`);
    } else hideTip();
  };
  cv.onmouseleave=hideTip;
  cv.onclick=(ev)=>{ const r=cv.getBoundingClientRect(); const x=ev.clientX-r.left, y=ev.clientY-r.top;
    const ci=Math.floor((x-left)/cell); if(ci>=0&&ci<nT){ S.selToken=ci; renderTokens(); renderDetail(); } };
  $("heatInfo").textContent=`${emos.length} эмоций × ${nT} токенов`;
}

function renderTop(){
  const box=$("toplist"); box.innerHTML="";
  const max=Math.max(1e-9,...S.top.map(t=>t.mean));
  S.top.forEach(t=>{
    const row=document.createElement("div"); row.className="toprow"+(t.emotion===S.active?" active":"");
    row.innerHTML=`<div>${esc(t.emotion)}</div><div class="bar" style="width:${Math.max(2,100*t.mean/max)}%"></div><div class="val">${fmt(t.mean)}</div>`;
    row.onclick=()=>{ S.active=t.emotion; if(!S.selected.includes(t.emotion)) S.selected.push(t.emotion); populateSelect(); renderAll(); };
    box.appendChild(row);
  });
}

function renderDetail(){
  if(S.selToken===null){ $("detail").textContent=""; return; }
  const i=S.selToken; const row=S.matrix[i];
  const ranked=row.map((v,j)=>({e:S.names[j],v})).sort((a,b)=>b.v-a.v).slice(0,8);
  $("detail").innerHTML=`<b>Токен ${i}:</b> ${esc(S.tokens[i].token)} ` +
    `<span class="mono">(${esc(S.tokens[i].text)})</span>\n` +
    ranked.map(r=>`${esc(r.e)} ${fmt(r.v)}`).join(" · ");
}

function drawCurve(){
  const svg=$("curve"); svg.innerHTML="";
  const emos=selectedEmotions(); if(!emos.length || !S.names.length) return;
  const W=900,H=260,L=48,R=12,T=16,B=28;
  let lo=1,hi=-1;
  const series=[];
  emos.forEach((e,i)=>{ const c=S.curves[e]; if(!c) return;
    const ys=c.means; lo=Math.min(lo,...ys); hi=Math.max(hi,...ys); series.push({e,ys,c}); });
  if(!series.length) return;
  const span=Math.max(1e-9,hi-lo); const n=series[0].ys.length;
  const x=i=>L+(W-L-R)*i/Math.max(1,n-1);
  const y=v=>T+(H-T-B)*(1-(v-lo)/span);
  const ns="http://www.w3.org/2000/svg";
  function el(tag,attrs){ const e=document.createElementNS(ns,tag); for(const k in attrs)e.setAttribute(k,attrs[k]); return e; }
  svg.appendChild(el("line",{x1:L,y1:T,x2:L,y2:H-B,stroke:"#2b3b5c"}));
  svg.appendChild(el("line",{x1:L,y1:H-B,x2:W-R,y2:H-B,stroke:"#2b3b5c"}));
  for(let k=0;k<=4;k++){ const v=lo+span*k/4; const yy=y(v);
    svg.appendChild(el("line",{x1:L,y1:yy,x2:W-R,y2:yy,stroke:"#1d2941","stroke-dasharray":"3 4"}));
    const tx=el("text",{x:L-6,y:yy+4,fill:"#8fa0c0","font-size":"10","text-anchor":"end"}); tx.textContent=v.toFixed(2); svg.appendChild(tx);
  }
  for(let k=0;k<=4;k++){ const li=Math.round((n-1)*k/4); const xx=x(li);
    const tx=el("text",{x:xx,y:H-8,fill:"#8fa0c0","font-size":"10","text-anchor":"middle"}); tx.textContent=li; svg.appendChild(tx);
  }
  series.forEach((s,si)=>{
    const d=s.ys.map((v,i)=>`${i?"L":"M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    svg.appendChild(el("path",{d,fill:"none",stroke:COLORS[si%COLORS.length],"stroke-width":"2"}));
  });
  $("legend").innerHTML=series.map((s,si)=>`<span><i style="background:${COLORS[si%COLORS.length]}"></i>${esc(s.e)}</span>`).join("");
}

$("run").onclick=analyze;
$("layer").onchange=()=>{ S.layer=Number($("layer").value); fetchLayer(); };
$("start").onchange=()=>{ S.start=Number($("start").value); S.curves={}; fetchLayer(); };
$("emoSelect").onchange=()=>{ S.selected=selectedEmotions(); S.curves={}; if(!S.selected.includes(S.active)) S.active=S.selected[0]; renderAll(); };
document.addEventListener("keydown",e=>{ if((e.ctrlKey||e.metaKey)&&e.key==="Enter") analyze(); });
</script>
</body>
</html>
"""


class AnalyzeBody(BaseModel):
    prompt: str
    generate: bool = False
    max_new_tokens: int = Field(80, ge=1, le=512)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.95, gt=0.0, le=1.0)
    start_token: int = Field(0, ge=0)
    use_chat_template: bool = False
    seed: int = 42


def create_app(inspector: Inspector):
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.responses import HTMLResponse, JSONResponse

    app = FastAPI(title="Emotion Inspector")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTML

    @app.get("/health")
    def health():
        return {"ok": True, "emotions": len(inspector.names),
                "layers": inspector.n_layers, "vectors": inspector.vec_path}

    @app.post("/api/analyze")
    def analyze(body: AnalyzeBody):
        try:
            return JSONResponse(inspector.analyze(
                body.prompt, generate=body.generate,
                max_new_tokens=body.max_new_tokens,
                temperature=body.temperature, top_p=body.top_p,
                start_token=body.start_token,
                use_chat_template=body.use_chat_template, seed=body.seed))
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")

    @app.get("/api/layer")
    def layer(id: str = Query(...), layer: int = Query(...), start: int = Query(0)):
        data = inspector.layer(id, layer, start)
        if data is None:
            raise HTTPException(status_code=404, detail="analysis expired; rerun it")
        return JSONResponse(data)

    @app.get("/api/curve")
    def curve(id: str = Query(...), emotion: str = Query(...), start: int = Query(0)):
        data = inspector.curve(id, emotion, start)
        if data is None:
            raise HTTPException(status_code=404, detail="analysis expired or unknown emotion")
        return JSONResponse(data)

    return app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serve", action="store_true", help="start the web UI")
    ap.add_argument("--prompt", default=None, help="one-shot prompt (prints top emotions)")
    ap.add_argument("--vectors", default=None)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--layer", type=int, default=32)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--start-token", type=int, default=0)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    inspector = Inspector(args)
    if args.prompt:
        data = inspector.analyze(args.prompt, start_token=args.start_token)
        print(json.dumps({"n_tokens": data["n_tokens"], "top": data["top"],
                          "tokens": [t["token"] for t in data["tokens"]]},
                         ensure_ascii=False, indent=1))
        return 0
    if not args.serve:
        print("use --serve for the web UI or --prompt for a one-shot analysis",
              file=sys.stderr)
        return 2
    import uvicorn
    app = create_app(inspector)
    print(f"[inspector] web UI on http://{args.host}:{args.port}  "
          f"(from host use the container IP)", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
