import asyncio
import io
import os
import edge_tts
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from google import genai
from google.genai import types
from PIL import Image

app = FastAPI(title="Blind Assist Free Cloud")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

PROMPTS = {
    "describe": (
        "أنت مساعد ذكي لشخص كفيف. اوصفله اللي قدامه في الصورة بالعامية المصرية "
        "في جملة أو جملتين قصيرين جدًا وواضحين، وابدأ بأقرب حاجة ليه أو أي عائق قدامه."
    ),
    "ocr": (
        "اقرأ كل النص الواضح في الصورة زي ما هو بدون شرح زيادة. "
        "لو مفيش نص واضح قول: مفيش نص واضح في الصورة."
    ),
    "obstacles": (
        "أنت مساعد لشخص كفيف بيمشي. بص للصورة وقوله بسرعة في جملة قصيرة جدًا "
        "بالعامية المصرية إيه العوائق اللي قدامه واتجاهها (يمين، شمال، قدامك مباشرة). "
        "لو الطريق فاضي قول: الطريق قدامك فاضي."
    ),
}


def shrink_image(raw: bytes) -> bytes:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.thumbnail((640, 640))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def ask_gemini(img_bytes: bytes, mode: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY مش متضاف في Environment Variables")

    client = genai.Client(api_key=api_key)
    prompt = PROMPTS.get(mode, PROMPTS["describe"])
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            prompt,
            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
        ],
    )
    text = (response.text or "").strip()
    return text if text else "الصورة مش واضحة، جرّب تصوّر تاني"


async def make_egyptian_audio(text: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice="ar-EG-SalmaNeural")
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    return bytes(audio)


@app.get("/")
def home():
    return {"status": "running", "message": "Blind Assist Cloud is ready"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze_json(file: UploadFile = File(...), mode: str = "describe"):
    raw = await file.read()
    try:
        img_bytes = shrink_image(raw)
    except Exception:
        raise HTTPException(status_code=400, detail="الملف لازم يكون صورة سليمة")

    try:
        text = await asyncio.to_thread(ask_gemini, img_bytes, mode)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"mode": mode, "text": text}


@app.post("/analyze-audio")
async def analyze_audio(file: UploadFile = File(...), mode: str = "describe"):
    raw = await file.read()
    try:
        img_bytes = shrink_image(raw)
    except Exception:
        raise HTTPException(status_code=400, detail="الملف لازم يكون صورة سليمة")

    try:
        text = await asyncio.to_thread(ask_gemini, img_bytes, mode)
        mp3_bytes = await make_egyptian_audio(text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return Response(content=mp3_bytes, media_type="audio/mpeg")
