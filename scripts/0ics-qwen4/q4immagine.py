"""Does the model see images? A synthetic picture (made here: a red circle, a blue square, the number 4096) sent as
base64. Run with a Python that has Pillow. Arguments: url, model."""
import base64
import io
import json
import sys
import urllib.request

from PIL import Image, ImageDraw, ImageFont

url, modello = sys.argv[1], sys.argv[2]
img = Image.new("RGB", (640, 400), "white")
d = ImageDraw.Draw(img)
d.ellipse((40, 60, 240, 260), fill="red")
d.rectangle((360, 80, 560, 280), fill="blue")
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 64)
except OSError:
    font = ImageFont.load_default()
d.text((230, 300), "4096", fill="black", font=font)
buf = io.BytesIO()
img.save(buf, format="PNG")
b64 = base64.b64encode(buf.getvalue()).decode()
body = {"model": modello, "max_tokens": 200, "temperature": 0.0, "chat_template_kwargs": {"reasoning_effort": "off"},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Descrivi in italiano, in due frasi, le forme, i colori e il numero che vedi."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}]}
req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + open(__import__("os").path.expanduser("~/.prove/omlx-qwen4/chiave")).read().strip()})
r = json.load(urllib.request.urlopen(req, timeout=600))
print(r["choices"][0]["message"]["content"])
print(r.get("usage"))
