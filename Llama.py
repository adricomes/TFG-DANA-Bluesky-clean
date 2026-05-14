#!/usr/bin/env python
# coding: utf-8

# In[ ]:


RUTA_EXCEL = "bluesky_total_clasificado.xlsx"
RUTA_SALIDA = "bluesky_total_clasificado_narrativas_llama.xlsx"


# In[ ]:


from huggingface_hub import login

HF_TOKEN = "TU_TOKEN_HUGGINGFACE"
login(HF_TOKEN)


# In[ ]:


import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
import ast
import math
import re
from types import SimpleNamespace

# ====================================================
# CONFIG BÁSICA
# ====================================================

COLUMNA_TEXTO = "respuestas"   # columna con comentarios: lista/str de (texto, likes, citas)
COLUMNA_DANA  = "DANA"         # indicador DANA (0/1)

# Deben estar definidas antes:
# HF_TOKEN    = "tu_token_de_hf"
# RUTA_EXCEL  = "bluesky_total_clasificado.xlsx"
# RUTA_SALIDA = "bluesky_total_clasificado_narrativas_llama.xlsx"

INICIO = 0
FIN    = 1000

MODEL_LLAMA = "meta-llama/Meta-Llama-3.1-8B-Instruct"

# Generación
MAX_NEW_TOKENS_GRUPO = 192
MAX_NEW_TOKENS_FINAL = 320

# Presupuestos de prompt (tokens)
MAX_PROMPT_TOKENS = 1024
RESERVA_TOKENS_SISTEMA = 280  # margen para instrucciones + overhead chat template

# Límite de comentarios por publicación
MAX_TOTAL_COMENTARIOS_POR_PUBLICACION = 500


# ====================================================
# PARSEO DE COMENTARIOS (formato: (texto, likes, citas))
# ====================================================

def parsear_lista_comentarios(valor):
    """
    Devuelve una lista de (texto, likes, citas) desde:
    - una lista/tupla ya limpia
    - o un string con representación tipo Python, aunque esté truncado.
    """
    if isinstance(valor, (list, tuple)):
        return list(valor)

    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return []

    if isinstance(valor, str):
        s = valor.strip()
        if s == "" or s == "[]":
            return []

        # Intento 1: literal_eval
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return list(parsed)
        except Exception:
            pass

        # Intento 2: regex de rescate
        patron = re.compile(
            r"\('(?P<texto>.*?)',\s*(?P<likes>-?\d+),\s*(?P<citas>-?\d+)\)",
            re.DOTALL
        )

        resultados = []
        for m in patron.finditer(s):
            texto = m.group("texto")
            likes = int(m.group("likes"))
            citas = int(m.group("citas"))
            resultados.append((texto, likes, citas))
        return resultados

    return [(str(valor), 0, 0)]


# ====================================================
# ORDENAR COMENTARIOS POR SCORE = likes + citas
# ====================================================

def ordenar_comentarios_por_score(lista_comentarios, max_total=MAX_TOTAL_COMENTARIOS_POR_PUBLICACION):
    lista_comentarios = parsear_lista_comentarios(lista_comentarios)
    if not lista_comentarios:
        return []

    procesados = []
    for item in lista_comentarios:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue

        texto, likes, citas = item[0], item[1], item[2]

        try:
            likes = int(likes) if likes is not None else 0
        except Exception:
            likes = 0

        try:
            citas = int(citas) if citas is not None else 0
        except Exception:
            citas = 0

        score = likes + citas
        texto_limpio = " ".join(str(texto).split())

        if texto_limpio.strip() == "":
            continue

        procesados.append({"texto": texto_limpio, "score": score})

    procesados.sort(key=lambda x: x["score"], reverse=True)
    return procesados[:max_total]


# ====================================================
# UTILIDADES TOKENS + AGRUPACIÓN “TANTOS COMO QUEPAN”
# ====================================================

def contar_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))

def agrupar_comentarios_por_tokens(
    comentarios_ordenados,
    tokenizer,
    max_prompt_tokens=MAX_PROMPT_TOKENS,
    reserva_tokens=RESERVA_TOKENS_SISTEMA
):
    """
    Devuelve lista de grupos (strings). Cada grupo es varias líneas:
      score comentario
    Metiendo tantos comentarios como quepan según presupuesto de tokens.
    """
    if not comentarios_ordenados:
        return []

    presupuesto = max(64, max_prompt_tokens - reserva_tokens)

    grupos = []
    grupo_lineas = []
    tokens_grupo = 0

    for c in comentarios_ordenados:
        linea = f"{c['score']} {c['texto']}\n"
        t = contar_tokens(tokenizer, linea)

        # Si una sola línea excede el presupuesto, recortamos tokens
        if t > presupuesto:
            ids = tokenizer.encode(linea, add_special_tokens=False)[:presupuesto]
            linea = tokenizer.decode(ids, skip_special_tokens=True).rstrip() + "\n"
            t = contar_tokens(tokenizer, linea)

        if tokens_grupo + t > presupuesto and grupo_lineas:
            grupos.append("".join(grupo_lineas).strip())
            grupo_lineas = [linea]
            tokens_grupo = t
        else:
            grupo_lineas.append(linea)
            tokens_grupo += t

    if grupo_lineas:
        grupos.append("".join(grupo_lineas).strip())

    return grupos

def recortar_resumenes_por_tokens(
    resumenes,
    tokenizer,
    max_prompt_tokens=MAX_PROMPT_TOKENS,
    reserva_tokens=RESERVA_TOKENS_SISTEMA
):
    """
    Para el prompt final: mete tantos resúmenes como quepan.
    """
    presupuesto = max(64, max_prompt_tokens - reserva_tokens)
    out = []
    tokens_acum = 0
    for r in resumenes:
        if not isinstance(r, str) or not r.strip():
            continue
        t = contar_tokens(tokenizer, r + "\n\n")
        if tokens_acum + t > presupuesto and out:
            break
        out.append(r.strip())
        tokens_acum += t
    return out


# ====================================================
# PROMPTS (usuario) — sin “hilos”, solo grupos
# ====================================================

def construir_prompt_resumen_grupo(grupo_texto: str) -> str:
    return (
        "Te doy comentarios de una publicación en Bluesky. NO son hilos ni respuestas encadenadas: "
        "son comentarios independientes ordenados por relevancia.\n"
        "Formato: cada línea es `score comentario`, donde score = likes + citas.\n\n"
        f"{grupo_texto}\n\n"
        "Tarea:\n"
        "- Escribe un resumen de 2–3 frases en español del tema principal y el tono emocional.\n"
        "- No repitas frases ni reformules lo mismo varias veces.\n"
        "- No uses listas, viñetas ni títulos.\n"
        "- Devuelve un único párrafo."
    )

def construir_prompt_resumen_final(resumenes_grupo: list) -> str:
    texto = "\n\n".join([r for r in resumenes_grupo if isinstance(r, str) and r.strip()])
    return (
        "A continuación tienes resúmenes parciales de grupos de comentarios (comentarios independientes) "
        "de la MISMA publicación.\n\n"
        f"{texto}\n\n"
        "Tarea:\n"
        "- Escribe UNA narrativa global de 3–5 frases en español que unifique el tema principal, "
        "el tono emocional y el contexto.\n"
        "- No menciones que estás usando resúmenes previos.\n"
        "- No uses listas, viñetas ni títulos.\n"
        "- Evita repeticiones o redundancias.\n"
        "- Devuelve un único párrafo."
    )


# ====================================================
# CHAT TEMPLATE (modo asistente) + GENERACIÓN
# ====================================================

def _build_chat_prompt(tokenizer, user_prompt: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "Eres un analista de narrativa. Responde SOLO con el texto pedido, en español. "
                "No incluyas instrucciones, meta-comentarios, ni listas."
            )
        },
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def _generar_texto(llama, prompt_usuario: str, max_new_tokens: int, max_prompt_tokens: int = MAX_PROMPT_TOKENS) -> str:
    if llama is None:
        return ""

    tokenizer = llama.tokenizer
    model = llama.model
    device = llama.device

    prompt_chat = _build_chat_prompt(tokenizer, prompt_usuario)

    inputs = tokenizer(
        prompt_chat,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_tokens
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.0,
                repetition_penalty=1.08,
                no_repeat_ngram_size=4,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
    except torch.cuda.OutOfMemoryError:
        print("[OOM] Sin memoria en GPU. Vaciando caché y devolviendo vacío.")
        torch.cuda.empty_cache()
        return ""

    input_len = inputs["input_ids"].shape[1]
    gen_ids = outputs[0][input_len:]
    texto = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return texto


# ====================================================
# LIMPIEZA + DEDUP + RECORTE EXACTO DE FRASES
# ====================================================

def _limpiar_salida(texto: str) -> str:
    if not isinstance(texto, str):
        return ""
    t = texto.strip()

    # Quita líneas tipo “Tarea: / Instrucciones: / - ...” si se cuelan
    t = re.sub(r"(?im)^\s*(tarea|instrucciones)\s*:\s*.*$", "", t).strip()
    t = re.sub(r"(?im)^\s*-\s*.*$", "", t).strip()

    # Quita coletillas típicas de cierre si se cuelan
    t = re.sub(r"(?i)\b(gracias por tu tiempo|hasta luego|saludos|buen día)\b.*$", "", t).strip()

    # Quita comillas sobrantes
    t = t.strip("“”\"' \n\t")
    return t

def deduplicar_frases(texto: str) -> str:
    t = _limpiar_salida(texto)
    if not t:
        return ""

    partes = re.split(r'(?<=[\.\!\?])\s+', t.strip())
    seen = set()
    out = []
    for p in partes:
        p2 = p.strip()
        if not p2:
            continue
        key = re.sub(r"\s+", " ", p2.lower())
        if key not in seen:
            seen.add(key)
            out.append(p2)
    return " ".join(out).strip()

def recortar_a_frases(texto: str, min_frases: int, max_frases: int) -> str:
    t = deduplicar_frases(texto)
    if not t:
        return ""

    frases = re.split(r'(?<=[\.\!\?])\s+', t)
    frases = [f.strip() for f in frases if f.strip()]
    if not frases:
        return ""

    # máximo estricto
    frases = frases[:max_frases]

    # Si sale con 0/1 frases y pedías más, NO inventamos; devolvemos lo que haya.
    # (normalmente con instruct + recorte ya saldrá bien)
    return " ".join(frases).strip()


# ====================================================
# CARGA MODELO
# ====================================================

def crear_llama(model_name: str):
    print(f"\nCargando modelo Llama en GPU en FP16 (sin cuantizar): {model_name}")
    if not torch.cuda.is_available():
        raise RuntimeError("No hay GPU disponible para cargar el modelo en FP16.")

    device = torch.device("cuda:0")
    torch.cuda.empty_cache()

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=HF_TOKEN,
        torch_dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    print("Modelo Llama cargado correctamente.")
    return SimpleNamespace(tokenizer=tokenizer, model=model, device=device)

llama = crear_llama(MODEL_LLAMA)


# ====================================================
# CARGA EXCEL Y FILTRADO
# ====================================================

print(f"Cargando Excel desde: {RUTA_EXCEL}")
df = pd.read_excel(RUTA_EXCEL)

for col in (COLUMNA_TEXTO, COLUMNA_DANA):
    if col not in df.columns:
        raise ValueError(f"Falta columna '{col}'. Disponibles: {df.columns.tolist()}")

# Crear columnas salida si no existen
for col in ("narrativa_llama", "grupos_comentarios_llama", "resumenes_grupos_llama"):
    if col not in df.columns:
        df[col] = ""

df[COLUMNA_DANA] = pd.to_numeric(df[COLUMNA_DANA], errors="coerce")

def tiene_comentarios_no_vacios(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return False
    if isinstance(v, (list, tuple)):
        return len(v) > 0
    if isinstance(v, str):
        s = v.strip()
        return s != "" and s != "[]"
    return True

df_dana = df[df[COLUMNA_DANA] == 1].copy()
mask_comentarios = df_dana[COLUMNA_TEXTO].apply(tiene_comentarios_no_vacios)
df_objetivo = df_dana[mask_comentarios].iloc[INICIO:FIN].copy()

print(f"Publicaciones DANA=1 con comentarios: {len(df_dana[mask_comentarios])}")
print(f"Procesando rango filtrado [{INICIO}:{FIN}] -> {len(df_objetivo)} publicaciones")


# ====================================================
# PIPELINE POR PUBLICACIÓN
# ====================================================

procesadas = 0

for idx, fila in df_objetivo.iterrows():
    lista_comentarios = fila[COLUMNA_TEXTO]

    # 1) Ordenar por score
    comentarios_ordenados = ordenar_comentarios_por_score(lista_comentarios)

    if not comentarios_ordenados:
        df.at[idx, "grupos_comentarios_llama"] = "[]"
        df.at[idx, "resumenes_grupos_llama"] = "[]"
        df.at[idx, "narrativa_llama"] = ""
        continue

    # 2) Agrupar comentarios “tantos como quepan” por tokens
    grupos = agrupar_comentarios_por_tokens(comentarios_ordenados, llama.tokenizer)

    # Guardar grupos (auditoría)
    df.at[idx, "grupos_comentarios_llama"] = "\n\n=== GRUPO ===\n\n".join(grupos) if grupos else "[]"

    # 3) Resumen por grupo (2–3 frases)
    resumenes = []
    for g in grupos:
        prompt_g = construir_prompt_resumen_grupo(g)
        r = _generar_texto(llama, prompt_g, max_new_tokens=MAX_NEW_TOKENS_GRUPO, max_prompt_tokens=MAX_PROMPT_TOKENS)
        r = recortar_a_frases(r, min_frases=2, max_frases=3)
        resumenes.append(r)

    df.at[idx, "resumenes_grupos_llama"] = str(resumenes)

    # 4) Prompt final: mete tantos resúmenes como quepan
    resumenes_ok = recortar_resumenes_por_tokens(resumenes, llama.tokenizer)

    prompt_final = construir_prompt_resumen_final(resumenes_ok)
    narrativa = _generar_texto(llama, prompt_final, max_new_tokens=MAX_NEW_TOKENS_FINAL, max_prompt_tokens=MAX_PROMPT_TOKENS)
    narrativa = recortar_a_frases(narrativa, min_frases=3, max_frases=5)

    # Fallback (si viene vacío): une resúmenes (también recortado a 3–5 frases)
    if not narrativa.strip():
        narrativa = recortar_a_frases(" ".join([r for r in resumenes_ok if r.strip()]), min_frases=3, max_frases=5)

    df.at[idx, "narrativa_llama"] = narrativa.strip()

    procesadas += 1
    if procesadas % 3 == 0:
        print(f"Procesadas: {procesadas}")

print(f"Completado. Narrativas generadas: {procesadas}/{len(df_objetivo)}")

df.to_excel(RUTA_SALIDA, index=False)
print(f"Guardado en: {RUTA_SALIDA}")

