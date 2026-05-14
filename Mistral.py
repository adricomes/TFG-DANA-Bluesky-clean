#!/usr/bin/env python
# coding: utf-8

# In[ ]:


get_ipython().system('pip install -q "transformers>=4.40.0" accelerate sentencepiece huggingface_hub openpyxl')


# In[ ]:


get_ipython().system('pip install -q "transformers>=4.40.0" accelerate bitsandbytes sentencepiece huggingface_hub')


# In[ ]:


RUTA_EXCEL = "bluesky_total_clasificado.xlsx"
RUTA_SALIDA = "bluesky_total_clasificado_narrativas.xlsx"


# In[ ]:


from huggingface_hub import login

HF_TOKEN = 'TU_TOKEN_HUGGINGFACE'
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

COLUMNA_TEXTO = "respuestas"   # columna con los comentarios
COLUMNA_DANA  = "DANA"         # indicador DANA (0/1)

# Deben estar definidas en celdas anteriores, por ejemplo:
# HF_TOKEN    = "tu_token_de_hf"
# RUTA_EXCEL  = "bluesky_total_clasificado.xlsx"
# RUTA_SALIDA = "bluesky_total_clasificado_narrativas_mistral.xlsx"

INICIO      = 0
FIN         = 5

# Modelo Mistral (tamaño similar a Gemma 9B / Llama 8B)
MODEL_MISTRAL = "mistralai/Mistral-7B-Instruct-v0.3"

MAX_NEW_TOKENS_HILO    = 192
MAX_NEW_TOKENS_VIDEO   = 512
MAX_PROMPT_TOKENS      = 1024

# Para agrupar comentarios en bloques
MAX_TOTAL_COMENTARIOS_POR_PUBLICACION = 500
MAX_CHARS_POR_BLOQUE = 3000

# ====================================================
# PARSEO DE COMENTARIOS (formato: (texto, likes, citas))
# ====================================================

def parsear_lista_comentarios(valor):
    """
    Devuelve una lista de (texto, likes, citas) desde:
    - una lista/tupla ya limpia
    - o un string con representación tipo Python, aunque esté truncado.
    """

    # 1) Ya es lista/tupla -> usamos directamente
    if isinstance(valor, (list, tuple)):
        return list(valor)

    # 2) NaN / None -> lista vacía
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return []

    # 3) String
    if isinstance(valor, str):
        s = valor.strip()
        if s == "" or s == "[]":
            return []

        # 3a) Primer intento: literal_eval
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return list(parsed)
        except Exception:
            pass  # seguimos con regex de rescate

        # 3b) Regex para extraer tuplas del tipo: ('texto', likes, citas)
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

    # 4) Otros tipos raros -> un comentario neutro
    return [[str(valor), 0, 0]]

# ====================================================
# CONSTRUCCIÓN DE BLOQUES score comentario ORDENADOS
# ====================================================

def construir_bloques_score_comentarios(
    lista_comentarios,
    max_total_comentarios=MAX_TOTAL_COMENTARIOS_POR_PUBLICACION,
    max_chars_por_bloque=MAX_CHARS_POR_BLOQUE,
):
    """
    Para cada publicación:
    - Toma la lista de (texto, likes, citas).
    - Calcula score = likes + citas para cada comentario.
    - Ordena los comentarios por score descendente.
    - Se queda con los top N (max_total_comentarios).
    - Devuelve una lista de bloques (strings), cada bloque con formato:

        score_1 comentario_1
        score_2 comentario_2
        ...

      agrupando varias líneas por bloque, sin pasar de max_chars_por_bloque.
    """

    lista_comentarios = parsear_lista_comentarios(lista_comentarios)
    if not lista_comentarios:
        return []

    comentarios_procesados = []
    for item in lista_comentarios:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue

        comentario_texto, likes, citas = item[0], item[1], item[2]

        try:
            likes = int(likes) if likes is not None else 0
        except Exception:
            likes = 0

        try:
            citas = int(citas) if citas es not None else 0
        except Exception:
            citas = 0

        score = likes + citas

        # Limpiamos saltos de línea para mantener "una línea = un comentario"
        texto_limpio = " ".join(str(comentario_texto).split())

        comentarios_procesados.append({
            "texto": texto_limpio,
            "likes": likes,
            "citas": citas,
            "score": score,
        })

    if not comentarios_procesados:
        return []

    # Ordenar por score descendente
    comentarios_ordenados = sorted(
        comentarios_procesados,
        key=lambda c: c["score"],
        reverse=True
    )[:max_total_comentarios]

    # Construimos líneas "score comentario"
    lineas = [f"{c['score']} {c['texto']}" for c in comentarios_ordenados]

    # Agrupamos en bloques respetando max_chars_por_bloque
    bloques = []
    bloque_actual = ""

    for linea in lineas:
        linea_con_salto = linea + "\n"
        if len(bloque_actual) + len(linea_con_salto) > max_chars_por_bloque:
            if bloque_actual.strip():
                bloques.append(bloque_actual.strip())
            bloque_actual = linea_con_salto
        else:
            bloque_actual += linea_con_salto

    if bloque_actual.strip():
        bloques.append(bloque_actual.strip())

    return bloques

# ====================================================
# PROMPTS Y GENERACIÓN CON MISTRAL
# ====================================================

def construir_prompt_narrativa_hilo(bloque_hilo: str) -> str:
    """
    Prompt para generar narrativa de UN bloque de comentarios
    de una publicación en Bluesky.
    """
    return (
        "Eres un analista de narrativa.\n\n"
        "Te doy un conjunto de comentarios de una publicación en la red social Bluesky, "
        "ya condensados.\n"
        "El formato es una lista línea a línea:\n\n"
        "score_1 comentario_1\n"
        "score_2 comentario_2\n"
        "...\n\n"
        "donde score_i es la suma de (likes + citas) del comentario_i, y las "
        "líneas están ordenadas de mayor a menor score (de más relevante a menos).\n\n"
        f"{bloque_hilo}\n\n"
        "Genera una breve narrativa (2–3 frases) que resuma el tema principal, "
        "el tono emocional y las ideas centrales de este conjunto de comentarios. "
        "La respuesta debe ser un único párrafo en español, sin viñetas."
    )

def construir_prompt_narrativa_publicacion(narrativas_hilos) -> str:
    """
    Genera una narrativa general de la publicación a partir de varias narrativas
    parciales, devolviendo SOLO un párrafo compacto.
    """
    narrativas = [n for n in narrativas_hilos if isinstance(n, str) and n.strip() != ""]
    texto_hilos = "\n\n".join(narrativas)

    return (
        "Eres un analista de narrativa.\n\n"
        "A continuación tienes varias descripciones escritas por otros analistas. "
        "Cada una refleja una parte diferente de los comentarios de la MISMA "
        "publicación en la red social Bluesky. No necesitas distinguirlas ni "
        "nombrarlas, solo tomarlas como material de base:\n\n"
        f"{texto_hilos}\n\n"
        "Tu tarea es escribir UNA ÚNICA narrativa global de 3–5 frases que resuma "
        "el tema principal, el tono emocional y el contexto general de los "
        "comentarios de esa publicación.\n\n"
        "Instrucciones importantes para la respuesta:\n"
        "- No menciones que estás resumiendo otras narrativas.\n"
        "- No uses expresiones como 'bloque', 'hilo', 'resumen parcial', "
        "'primer resumen', etc.\n"
        "- No enumeres nada ni hagas listas.\n"
        "- Escribe únicamente un párrafo cohesionado en español, "
        "sin títulos ni viñetas."
    )

def _generar_texto(modelo, prompt: str, max_new_tokens: int, max_prompt_tokens: int = MAX_PROMPT_TOKENS) -> str:
    """
    Función interna genérica de generación.
    Recorta el prompt a max_prompt_tokens y devuelve solo la parte generada.
    Maneja OOM vaciando la caché.
    """
    if modelo is None:
        return ""

    tokenizer = modelo.tokenizer
    model = modelo.model

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_prompt_tokens
    )

    device = modelo.device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.eos_token_id
            )
    except torch.cuda.OutOfMemoryError:
        print("[OOM] Sin memoria en GPU durante la generación. "
              "Vaciando caché y saltando esta generación.")
        torch.cuda.empty_cache()
        return ""

    input_len = inputs["input_ids"].shape[1]
    generated_ids = outputs[0][input_len:]

    texto_generado = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return texto_generado.strip()

def generar_narrativa_hilo_mistral(mistral, bloque_hilo: str) -> str:
    if not isinstance(bloque_hilo, str) or bloque_hilo.strip() == "":
        return ""
    prompt = construir_prompt_narrativa_hilo(bloque_hilo)
    texto = _generar_texto(mistral, prompt, max_new_tokens=MAX_NEW_TOKENS_HILO)
    return texto

def generar_narrativa_publicacion_mistral(mistral, narrativas_hilos) -> str:
    """
    Genera la narrativa global a partir de narrativas de hilos.
    Si la generación devuelve vacío por cualquier motivo, hace un fallback:
    usa la concatenación de las narrativas de hilos para no dejar la celda vacía.
    """
    narrativas_hilos = [n for n in narrativas_hilos if isinstance(n, str) and n.strip() != ""]
    if not narrativas_hilos:
        return ""
    prompt = construir_prompt_narrativa_publicacion(narrativas_hilos)
    texto = _generar_texto(mistral, prompt, max_new_tokens=MAX_NEW_TOKENS_VIDEO)

    # Fallback: si por lo que sea la generación viene vacía, devolvemos algo
    if not isinstance(texto, str) or texto.strip() == "":
        texto = " ".join(narrativas_hilos)
    return texto.strip()

# ====================================================
# CARGA DE EXCEL Y PREPARACIÓN DEL DATAFRAME
# ====================================================

print(f"Cargando Excel desde: {RUTA_EXCEL}")
df = pd.read_excel(RUTA_EXCEL)

if COLUMNA_TEXTO not in df.columns:
    raise ValueError(
        f"La columna '{COLUMNA_TEXTO}' no existe en el DataFrame.\n"
        f"Columnas disponibles: {df.columns.tolist()}"
    )

if COLUMNA_DANA not in df.columns:
    raise ValueError(
        f"La columna '{COLUMNA_DANA}' (indicador DANA) no existe en el DataFrame.\n"
        f"Columnas disponibles: {df.columns.tolist()}"
    )

# Crear columnas si no existen
if "narrativa_mistral" not in df.columns:
    df["narrativa_mistral"] = ""
if "hilos_mistral" not in df.columns:
    df["hilos_mistral"] = ""
if "hilos_narrativa_mistral" not in df.columns:
    # guardaremos una lista de narrativas de bloques como string (list literal)
    df["hilos_narrativa_mistral"] = ""

print(f"DataFrame cargado con {len(df)} registros.")
print(f"Usando la columna de texto: {COLUMNA_TEXTO}")
print(f"Usando la columna DANA: {COLUMNA_DANA}")

# Aseguramos que DANA es numérico
df[COLUMNA_DANA] = pd.to_numeric(df[COLUMNA_DANA], errors="coerce")

# ====================================================
# FILTROS: 1) DANA = 1  2) comentarios != []
# ====================================================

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
total_dana = len(df_dana)
print(f"\nTotal publicaciones con DANA=1: {total_dana}")

mask_comentarios = df_dana[COLUMNA_TEXTO].apply(tiene_comentarios_no_vacios)
df_dana_comentarios = df_dana[mask_comentarios].copy()
total_dana_con_comentarios = len(df_dana_comentarios)

print(f"Total publicaciones con DANA=1 y comentarios != []: {total_dana_con_comentarios}")

# Aplicamos el rango [INICIO:FIN] sobre el subconjunto filtrado
df_objetivo = df_dana_comentarios.iloc[INICIO:FIN]
print(
    f"Procesaremos el rango filtrado posiciones [{INICIO}:{FIN}] -> "
    f"{len(df_objetivo)} publicaciones\n"
)

# ====================================================
# CARGA DEL MODELO MISTRAL EN GPU (FP16)
# ====================================================

def crear_mistral(model_name: str):
    print(f"\nCargando modelo Mistral en GPU en FP16 (sin cuantizar): {model_name}")

    if not torch.cuda.is_available():
        raise RuntimeError("No hay GPU disponible para cargar el modelo en FP16.")

    device = torch.device("cuda:0")

    # Limpiar un poco la caché antes por si acaso
    torch.cuda.empty_cache()

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN)

    # Modelo en FP16, sin cuantización
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=HF_TOKEN,
        torch_dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )

    model.config.use_cache = False

    print("Modelo Mistral cargado correctamente en GPU en FP16.")
    return SimpleNamespace(tokenizer=tokenizer, model=model, device=device)

mistral = crear_mistral(MODEL_MISTRAL)

# ====================================================
# GENERACIÓN DE NARRATIVAS
# ====================================================

print("\nGenerando narrativas por bloques y narrativa general de la publicación con Mistral...\n")

procesadas = 0

for idx, fila in df_objetivo.iterrows():
    lista_comentarios = fila[COLUMNA_TEXTO]

    # Bloques de texto (cada bloque: varias líneas "score comentario", ordenado por score)
    bloques_hilos = construir_bloques_score_comentarios(lista_comentarios)

    # Guardamos siempre hilos_mistral (aunque esté vacío).
    # Los unimos con un separador visible, para inspección posterior.
    if bloques_hilos:
        df.at[idx, "hilos_mistral"] = "\n\n=== BLOQUE ===\n\n".join(bloques_hilos)
    else:
        df.at[idx, "hilos_mistral"] = ""

    if not bloques_hilos:
        df.at[idx, "hilos_narrativa_mistral"] = "[]"
        df.at[idx, "narrativa_mistral"] = ""
        continue

    # 1) Narrativas por bloque de comentarios
    narrativas_hilos = []

    for bloque in bloques_hilos:
        narrativa_h = generar_narrativa_hilo_mistral(mistral, bloque)
        narrativas_hilos.append(narrativa_h)

    # Guardamos lista de narrativas de bloques como string (list literal)
    df.at[idx, "hilos_narrativa_mistral"] = str(narrativas_hilos)

    # 2) Narrativa general de la publicación a partir de las narrativas de bloques
    narrativa_pub = generar_narrativa_publicacion_mistral(mistral, narrativas_hilos)

    # SOLO guardamos la narrativa general unificada en narrativa_mistral
    df.at[idx, "narrativa_mistral"] = narrativa_pub

    procesadas += 1
    if procesadas % 3 == 0:
        print(f"Publicaciones procesadas en este rango: {procesadas}")

print(
    f"\nProceso completado para este rango.\n"
    f"Total publicaciones en el rango filtrado: {len(df_objetivo)}, "
    f"total con narrativa general generada: {procesadas}"
)

df.to_excel(RUTA_SALIDA, index=False)
print(f"Archivo guardado en: {RUTA_SALIDA}")

