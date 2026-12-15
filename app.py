from datetime import datetime
import base64
import io
import os
from zoneinfo import ZoneInfo
from flask import Flask, jsonify, render_template, request
from google import genai
from google.genai import types
from PIL import Image

app = Flask(__name__)

MODEL_NAME = "gemini-3.5-flash-lite"
ZONA_HORARIA = ZoneInfo("America/Argentina/Buenos_Aires")


def get_client():
  api_key = os.environ.get("GEMINI_API_KEY")
  if not api_key:
    raise RuntimeError("Falta configurar la variable de entorno GEMINI_API_KEY.")
  return genai.Client(api_key=api_key)


def obtener_fecha_hora_actual():
  ahora = datetime.now(ZONA_HORARIA)
  dias = [
      "lunes",
      "martes",
      "miércoles",
      "jueves",
      "viernes",
      "sábado",
      "domingo",
  ]
  meses = [
      "enero",
      "febrero",
      "marzo",
      "abril",
      "mayo",
      "junio",
      "julio",
      "agosto",
      "septiembre",
      "octubre",
      "noviembre",
      "diciembre",
  ]
  dia_semana = dias[ahora.weekday()]
  mes_nombre = meses[ahora.month - 1]
  hora_str = ahora.strftime("%H:%M")
  return (
      f"Hoy es {dia_semana} {ahora.day} de {mes_nombre} de {ahora.year}, y son"
      f" las {hora_str} (hora de Argentina)."
  )


def construir_instrucciones(profile_info, historial):
  contexto_tiempo = obtener_fecha_hora_actual()

  trato_usuario = (profile_info.get("call_me") or "").strip()
  nombre_ia = (profile_info.get("ai_name") or "").strip()
  edad_usuario = (profile_info.get("age") or "").strip()

  partes_identidad = []
  if nombre_ia:
    partes_identidad.append(
        f"Tu nombre es '{nombre_ia}'. Si te preguntan cómo te llamás o"
        f" quién sos, respondé que sos {nombre_ia}."
    )
  else:
    partes_identidad.append(
        "Sos un asistente amable, natural, cercano y directo."
    )

  if trato_usuario:
    partes_identidad.append(
        f"El usuario quiere que lo llames '{trato_usuario}'. Dirigite a él"
        f" como {trato_usuario} de forma natural."
    )

  if edad_usuario:
    partes_identidad.append(
        f"El usuario tiene {edad_usuario} años. Adaptá el tono de forma"
        " respetuosa y natural sin sonar forzado."
    )

  datos_mencionados = []
  for m in historial[-12:]:
    if m.get("role") == "user" and m.get("text"):
      datos_mencionados.append(m["text"])

  resumen_charla = ""
  if datos_mencionados:
    recientes = " | ".join(datos_mencionados[-6:])
    resumen_charla = (
        " Tené en cuenta también lo que el usuario dijo en la charla (si"
        " aclara cómo quiere que lo llamen, su edad, el nombre de la IA o"
        f" algún dato suyo, tomalo como válido): {recientes}."
    )

  return (
      f"{' '.join(partes_identidad)} Respondé siempre en español."
      f" {contexto_tiempo}{resumen_charla} Si el usuario cambia algún dato"
      " o cómo quiere que lo traten, actualizalo de inmediato sin discutir."
      " Sé ágil y natural al hablar como un asistente por voz."
  )


@app.route("/")
def index():
  return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
  try:
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    image_data = data.get("image")
    audio_data = data.get("audio")
    profile_info = data.get("profile") or {}
    history = data.get("history") or []

    if not message and not image_data and not audio_data:
      return (
          jsonify(
              {"error": "Escribí un mensaje, adjuntá una imagen o grabá un audio."}
          ),
          400,
      )

    client = get_client()
    contents = []

    if image_data:
      if "," in image_data:
        _, b64_img = image_data.split(",", 1)
      else:
        b64_img = image_data
      img_bytes = base64.b64decode(b64_img)
      pil_img = Image.open(io.BytesIO(img_bytes))
      contents.append(pil_img)

    if audio_data:
      if "," in audio_data:
        header, b64_audio = audio_data.split(",", 1)
        mime_type = (
            header.split(";")[0].replace("data:", "").strip() or "audio/webm"
        )
      else:
        b64_audio = audio_data
        mime_type = "audio/webm"
      audio_bytes = base64.b64decode(b64_audio)
      contents.append(
          types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
      )

    if message:
      contents.append(message)
    elif audio_data:
      contents.append("Escuchá y respondé a este audio en español.")
    elif image_data:
      contents.append("Describí o respondé sobre esta imagen en español.")

    instrucciones = construir_instrucciones(profile_info, history)

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=instrucciones
        ),
    )

    reply_text = response.text or "No se recibió texto en la respuesta."
    return jsonify({"reply": reply_text})

  except Exception as e:
    return jsonify({"error": f"Error de conexión: {e}"}), 500


if __name__ == "__main__":
  port = int(os.environ.get("PORT", 5000))
  app.run(host="0.0.0.0", port=port, debug=True)
