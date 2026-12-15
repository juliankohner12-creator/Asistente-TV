import base64
import io
import os
from flask import Flask, jsonify, render_template, request
from google import genai
from google.genai import types
from PIL import Image

app = Flask(__name__)

MODEL_NAME = "gemini-3.5-flash-lite"


def get_client():
  api_key = os.environ.get("GEMINI_API_KEY")
  if not api_key:
    raise RuntimeError("Falta configurar la variable de entorno GEMINI_API_KEY.")
  return genai.Client(api_key=api_key)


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

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=(
                "Sos un asistente amable, claro y directo que responde en"
                " español."
            )
        ),
    )

    reply_text = response.text or "No se recibió texto en la respuesta."
    return jsonify({"reply": reply_text})

  except Exception as e:
    return jsonify({"error": f"Error de conexión: {e}"}), 500


if __name__ == "__main__":
  port = int(os.environ.get("PORT", 5000))
  app.run(host="0.0.0.0", port=port, debug=True)
