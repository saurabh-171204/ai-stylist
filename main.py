import colorsys
import io
import json
import os
import re
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import date
from pathlib import Path
from typing import List, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from gradio_client import Client as GradioClient, handle_file
from PIL import Image, ImageOps
from pydantic import BaseModel
from supabase import Client, create_client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
LATITUDE = float(os.getenv("LATITUDE", "18.5590"))
LONGITUDE = float(os.getenv("LONGITUDE", "73.7600"))

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
ai_client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(timeout=15000),
)

UPLOAD_MODELS = ["gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-3.8-flash"]

OCCASION_RULES = {
    "formal": {
        "min_formality": 7,
        "max_formality": 10,
        "banned_words": [
            "t-shirt", "tee", "graphic", "hoodie", "sweatshirt", "jogger", "sweatpant",
            "shorts", "cargo", "acid wash", "ripped", "distressed", "jeans", "denim",
            "faux leather", "biker", "bomber", "oversized", "sneaker", "flip flop", "slide", "gym", "track",
        ],
    },
    "office": {
        "min_formality": 7,
        "max_formality": 10,
        "banned_words": [
            "t-shirt", "tee", "graphic", "hoodie", "sweatshirt", "jogger", "sweatpant",
            "shorts", "cargo", "acid wash", "ripped", "distressed", "jeans", "denim",
            "faux leather", "biker", "bomber", "oversized", "sneaker", "flip flop", "slide", "gym", "track",
        ],
    },
    "party": {
        "min_formality": 4,
        "max_formality": 9,
        "banned_words": ["gym", "jogger", "sweatpant", "shorts", "track", "flip flop", "slide", "lounge"],
    },
    "casual": {
        "min_formality": 3,
        "max_formality": 8,
        "banned_words": ["suit", "tuxedo", "gym", "track", "sweatpant", "flip flop", "slide"],
    },
    "smart casual": {
        "min_formality": 3,
        "max_formality": 8,
        "banned_words": ["suit", "tuxedo", "gym", "jogger", "sweatpant", "shorts", "track", "flip flop", "slide"],
    },
    "everyday": {
        "min_formality": 2,
        "max_formality": 6,
        "banned_words": ["suit", "blazer", "tuxedo"],
    },
    "daily": {
        "min_formality": 2,
        "max_formality": 6,
        "banned_words": ["suit", "blazer", "tuxedo"],
    },
    "college": {
        "min_formality": 2,
        "max_formality": 6,
        "banned_words": ["suit", "blazer", "tuxedo"],
    },
    "gym": {
        "min_formality": 1,
        "max_formality": 3,
        "banned_words": ["shirt", "blazer", "suit", "trouser", "chino", "jean", "denim", "loafer", "leather", "oxford"],
    },
}

CLASSIC_COLOR_COMBOS = {
    ("navy", "white"), ("navy", "beige"), ("navy", "grey"), ("navy", "light blue"), ("navy", "brown"), ("navy", "cream"),
    ("black", "white"), ("black", "grey"), ("black", "beige"), ("black", "olive"), ("black", "charcoal"), ("black", "black"),
    ("white", "grey"), ("white", "charcoal"), ("white", "olive"), ("white", "brown"), ("white", "beige"), ("white", "black"),
    ("charcoal", "light blue"), ("charcoal", "burgundy"), ("charcoal", "pink"), ("charcoal", "white"),
    ("olive", "beige"), ("olive", "cream"), ("olive", "brown"), ("olive", "white"), ("olive", "black"),
    ("beige", "brown"), ("beige", "light blue"), ("beige", "maroon"), ("beige", "burgundy"), ("beige", "navy"), ("beige", "grey"),
    ("brown", "cream"), ("brown", "light blue"), ("brown", "white"),
}

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Personal AI Stylist")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ClothingMetadata(BaseModel):
    name: str
    category: str
    sub_category: str
    primary_color: str
    color_hex: str
    fabric: str
    formality: int
    season: List[str]
    max_wears_before_wash: int


class OutfitPick(BaseModel):
    outfit_name: str
    item_ids: List[str]
    reasoning: str


class DailyOutfitResponse(BaseModel):
    weather_summary: str
    outfits: List[OutfitPick]


class WearRequest(BaseModel):
    item_ids: List[str]
    occasion: Optional[str] = "everyday"
    weather_summary: Optional[str] = ""


def fix_orientation(img_bytes: bytes, rotate_deg: int = 0) -> bytes:
    img = Image.open(io.BytesIO(img_bytes))
    img = ImageOps.exif_transpose(img)
    if rotate_deg in (90, 180, 270):
        img = img.rotate(-rotate_deg, expand=True)
    buf = io.BytesIO()
    img.convert("RGBA").save(buf, format="PNG")
    return buf.getvalue()


def flatten_to_white_rgb(img_bytes: bytes) -> bytes:
    img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
    white_bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    merged = Image.alpha_composite(white_bg, img).convert("RGB")
    buf = io.BytesIO()
    merged.save(buf, format="PNG")
    return buf.getvalue()


def generate_json_with_fallback(contents, schema, models):
    last_err = None
    for model_id in models:
        try:
            print(f"Calling {model_id}...")
            response = ai_client.models.generate_content(
                model=model_id,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            return json.loads(response.text)
        except Exception as e:
            print(f"Model {model_id} busy/failed ({e}), trying next...")
            last_err = e
    raise HTTPException(status_code=503, detail=f"All Gemini models busy: {last_err}")


def extract_file_path(res):
    if isinstance(res, str):
        return res
    if isinstance(res, dict) and "path" in res:
        return res["path"]
    if isinstance(res, (list, tuple)) and len(res) > 0:
        return extract_file_path(res[0])
    return None


def _call_hf_space(space_id: str, api_name: str, in_path: str):
    bg_client = GradioClient(space_id, token=HF_TOKEN) if HF_TOKEN else GradioClient(space_id)
    result = bg_client.predict(
        image=handle_file(in_path),
        api_name=api_name,
    )
    return extract_file_path(result)


def remove_bg_cloud(raw_bytes: bytes) -> bytes:
    poof_key = os.getenv("REMOVE_BG_API_KEY")
    if poof_key:
        try:
            print("Trying BG removal via Poof API...")
            resp = httpx.post(
                "https://api.poof.bg/v1.0/removebg",
                files={"image_file": ("item.png", raw_bytes, "image/png")},
                data={"size": "auto"},
                headers={"X-Api-Key": poof_key},
                timeout=20,
            )
            if resp.status_code == 200:
                print("BG removed successfully via Poof!")
                return resp.content
            print(f"Poof returned {resp.status_code}: {resp.text}")
        except Exception as e:
            print(f"Poof failed ({e}), falling back to Hugging Face...")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_in:
        tmp_in.write(raw_bytes)
        in_path = tmp_in.name

    spaces = [
        ("briaai/BRIA-RMBG-2.0", "/image", 45),
        ("not-lain/background-removal", "/image", 35),
    ]

    try:
        for space_id, api_name, timeout_sec in spaces:
            try:
                print(f"Trying BG removal via {space_id} (max {timeout_sec}s)...")
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(_call_hf_space, space_id, api_name, in_path)
                    out_path = future.result(timeout=timeout_sec)

                if out_path and os.path.exists(out_path):
                    print(f"BG removed successfully via {space_id}!")
                    with open(out_path, "rb") as f:
                        return f.read()
            except (FuturesTimeoutError, Exception) as e:
                print(f"{space_id} failed/timed out ({e}), trying next...")

        print("All BG removers busy; saving original PNG.")
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        if os.path.exists(in_path):
            os.remove(in_path)


def _call_tryon_space(person_path: str, garment_path: str, garment_desc: str):
    vton_client = GradioClient("yisol/IDM-VTON", token=HF_TOKEN) if HF_TOKEN else GradioClient("yisol/IDM-VTON")
    result = vton_client.predict(
        dict={"background": handle_file(person_path), "layers": [], "composite": None},
        garm_img=handle_file(garment_path),
        garment_des=garment_desc,
        is_checked=True,
        is_checked_crop=False,
        denoise_steps=35,
        seed=42,
        api_name="/tryon",
    )
    return extract_file_path(result)


def _parse_temp(weather: str) -> float:
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*°C", weather or "")
    return float(m.group(1)) if m else 26.0


def _item_text(item: dict) -> str:
    return f"{item.get('name', '')} {item.get('sub_category', '')} {item.get('fabric', '')}".lower()


def _is_allowed_for_occasion(item: dict, rule: dict) -> bool:
    formality = item.get("formality") or 5
    if formality < rule["min_formality"] or formality > rule["max_formality"]:
        return False
    text = _item_text(item)
    return not any(bad in text for bad in rule["banned_words"])


def _normalize_color(name: str) -> str:
    c = (name or "").strip().lower()
    if "navy" in c:
        return "navy"
    if "charcoal" in c:
        return "charcoal"
    if "light blue" in c or "sky" in c:
        return "light blue"
    if "olive" in c or "khaki" in c:
        return "olive"
    if "beige" in c or "sand" in c or "tan" in c or "camel" in c:
        return "beige"
    if "cream" in c or "off-white" in c or "ivory" in c:
        return "cream"
    if "burgundy" in c or "wine" in c or "maroon" in c:
        return "burgundy"
    if "gray" in c or "grey" in c or "silver" in c:
        return "grey"
    if "black" in c:
        return "black"
    if "white" in c:
        return "white"
    if "brown" in c or "chocolate" in c:
        return "brown"
    return c


def _hex_to_hsl(hex_color: str):
    hex_color = (hex_color or "#808080").lstrip("#")
    if len(hex_color) != 6:
        return (0.0, 0.0, 0.5)
    r, g, b = (int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return (h * 360, s, l)


def _is_neutral(hex_color: str) -> bool:
    _, s, l = _hex_to_hsl(hex_color)
    return s < 0.22 or l < 0.18 or l > 0.85


def _color_harmony_score(top: dict, bot: dict):
    c1 = _normalize_color(top.get("primary_color", ""))
    c2 = _normalize_color(bot.get("primary_color", ""))
    h1, _, l1 = _hex_to_hsl(top.get("color_hex"))
    h2, _, l2 = _hex_to_hsl(bot.get("color_hex"))

    if (c1, c2) in CLASSIC_COLOR_COMBOS or (c2, c1) in CLASSIC_COLOR_COMBOS:
        return 35, f"classic {c1} + {c2} pairing"

    if c1 != c2 and l1 < 0.30 and l2 < 0.30 and abs(l1 - l2) < 0.12:
        return -15, "low-contrast dark pairing"

    if _is_neutral(top.get("color_hex")) or _is_neutral(bot.get("color_hex")):
        return 25, "neutral-anchored contrast"

    diff = abs(h1 - h2)
    diff = min(diff, 360 - diff)
    if 150 <= diff <= 210:
        return 28, "complementary color contrast"
    if 110 <= diff <= 140:
        return 22, "triadic balance"
    if diff <= 35:
        return 18, "tonal monochrome look"
    return 5, "bold experimental pairing"


def score_outfits_python(items: list, occasion: str, weather: str):
    key = occasion.lower()
    rule = OCCASION_RULES.get(key, OCCASION_RULES["everyday"])
    target_mid = (rule["min_formality"] + rule["max_formality"]) / 2
    temp_c = _parse_temp(weather)
    is_warm = temp_c >= 24.0
    is_rainy = "rain" in weather and "0mm rain" not in weather and "0.0mm rain" not in weather

    tops = [i for i in items if i["category"] == "top" and _is_allowed_for_occasion(i, rule)]
    bottoms = [i for i in items if i["category"] == "bottom" and _is_allowed_for_occasion(i, rule)]
    footwear = [i for i in items if i["category"] == "footwear" and _is_allowed_for_occasion(i, rule)]
    outerwear = [i for i in items if i["category"] == "outerwear" and _is_allowed_for_occasion(i, rule)]

    if not tops or not bottoms:
        missing = []
        if not tops:
            missing.append(f"a {occasion}-appropriate top (formality {rule['min_formality']}–{rule['max_formality']}/10)")
        if not bottoms:
            missing.append(f"a {occasion}-appropriate bottom (formality {rule['min_formality']}–{rule['max_formality']}/10)")
        return {
            "weather_summary": weather,
            "outfits": [{
                "outfit_name": f"No Strict {occasion.title()} Match Yet",
                "item_ids": [],
                "reasoning": (
                    f"Your current clean wardrobe has nothing suitable for {occasion}. "
                    f"Missing: {' and '.join(missing)}."
                ),
            }],
        }

    candidates = []
    for top in tops:
        for bot in bottoms:
            score = 50
            avg_formality = ((top.get("formality") or 5) + (bot.get("formality") or 5)) / 2
            score -= int(abs(avg_formality - target_mid) * 8)

            color_pts, color_note = _color_harmony_score(top, bot)
            score += color_pts

            top_fab = (top.get("fabric") or "").lower()
            bot_fab = (bot.get("fabric") or "").lower()
            if is_warm and any(f in top_fab for f in ("cotton", "linen", "poplin")):
                score += 10
            if is_rainy and any(f in (top_fab + bot_fab) for f in ("suede", "silk", "velvet")):
                score -= 15

            if not top.get("last_worn"):
                score += 5
            if not bot.get("last_worn"):
                score += 5

            picked_ids = [top["id"], bot["id"]]
            reason_parts = [f"{top.get('name')} + {bot.get('name')} ({color_note})"]

            if footwear:
                best_fw = min(footwear, key=lambda f: abs((f.get("formality") or 5) - avg_formality))
                picked_ids.append(best_fw["id"])
                reason_parts.append(f"with {best_fw.get('name')}")

            if outerwear:
                valid_ow = [
                    o for o in outerwear
                    if (not is_warm) or (key in ("office", "formal") and "blazer" in _item_text(o)) or key == "party"
                ]
                if valid_ow:
                    best_ow = valid_ow[0]
                    picked_ids.append(best_ow["id"])
                    reason_parts.append(f"layered with {best_ow.get('name')}")

            candidates.append({
                "score": score,
                "outfit_name": f"{top.get('primary_color', '')} & {bot.get('primary_color', '')} {occasion.title()} Look".strip(),
                "item_ids": picked_ids,
                "reasoning": ", ".join(reason_parts) + f". Weather: {weather}.",
            })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    top_picks = candidates[:3]
    for p in top_picks:
        p.pop("score", None)

    return {"weather_summary": weather, "outfits": top_picks}


@app.get("/")
def health_check():
    return {"status": "online", "message": "AI Stylist Backend is running"}


@app.get("/app")
def serve_app():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/manifest.json")
def serve_manifest():
    return FileResponse(BASE_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/sw.js")
def serve_sw():
    return FileResponse(BASE_DIR / "sw.js", media_type="application/javascript")


@app.get("/wardrobe")
def get_wardrobe(status: Optional[str] = None):
    query = supabase.table("wardrobe_items").select("*").order("created_at", desc=True)
    if status:
        query = query.eq("status", status)
    res = query.execute()
    return {"items": res.data}


@app.delete("/wardrobe/{item_id}")
def delete_wardrobe_item(item_id: str):
    res = supabase.table("wardrobe_items").select("id, image_url").eq("id", item_id).execute()
    if not res.data:
        raise HTTPException(status_code=404, detail="Item not found")

    image_url = res.data[0].get("image_url") or ""
    marker = "/object/public/wardrobe/"
    if marker in image_url:
        storage_path = image_url.split(marker, 1)[1].split("?", 1)[0]
        try:
            supabase.storage.from_("wardrobe").remove([storage_path])
        except Exception as e:
            print(f"Warning: could not remove storage file {storage_path}: {e}")

    supabase.table("wardrobe_items").delete().eq("id", item_id).execute()
    return {"deleted": item_id}


@app.post("/upload-item")
async def upload_item(
    file: UploadFile = File(...),
    price: Optional[float] = None,
    rotate: int = 0,
):
    raw_bytes = await file.read()
    oriented_bytes = fix_orientation(raw_bytes, rotate_deg=rotate)
    png_bytes = remove_bg_cloud(oriented_bytes)

    print("Uploading image to Supabase Storage...")
    filename = f"{uuid.uuid4()}.png"
    supabase.storage.from_("wardrobe").upload(
        path=filename,
        file=png_bytes,
        file_options={"content-type": "image/png"},
    )
    image_url = supabase.storage.from_("wardrobe").get_public_url(filename)

    prompt = (
        "Analyze this clothing item image. Return exact attributes: "
        "category must be one of ['top', 'bottom', 'footwear', 'outerwear', 'accessory']. "
        "formality is an integer from 1 (gym/lounge) to 10 (black tie). "
        "season is a list from ['summer', 'monsoon', 'winter', 'all-season']. "
        "max_wears_before_wash: 1 for shirts/tees, 4 for jeans/trousers, 6 for jackets/outerwear, 99 for footwear/accessories."
    )
    meta = generate_json_with_fallback(
        [
            prompt,
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
        ],
        ClothingMetadata,
        UPLOAD_MODELS,
    )

    print("Saving item record to Supabase Postgres...")
    record = {
        "name": meta["name"],
        "category": meta["category"],
        "sub_category": meta["sub_category"],
        "primary_color": meta["primary_color"],
        "color_hex": meta["color_hex"],
        "fabric": meta["fabric"],
        "formality": meta["formality"],
        "season": meta["season"],
        "max_wears_before_wash": meta["max_wears_before_wash"],
        "image_url": image_url,
        "status": "clean",
        "wear_count": 0,
        "price": price,
    }
    inserted = supabase.table("wardrobe_items").insert(record).execute()
    print("Upload complete!")
    return {"item": inserted.data[0]}


async def fetch_weather() -> str:
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={LATITUDE}&longitude={LONGITUDE}"
        f"&current=temperature_2m,relative_humidity_2m,precipitation"
    )
    try:
        async with httpx.AsyncClient() as client:
            r = await client.get(url, timeout=2.0)
            data = r.json().get("current", {})
        temp = data.get("temperature_2m", "?")
        hum = data.get("relative_humidity_2m", "?")
        rain = data.get("precipitation", 0)
        return f"{temp}°C, {hum}% humidity, {rain}mm rain"
    except Exception:
        return "26°C, moderate humidity, 0mm rain"


@app.get("/daily-outfit")
async def get_daily_outfit(occasion: str = "casual"):
    weather = await fetch_weather()
    res = supabase.table("wardrobe_items").select("*").eq("status", "clean").execute()
    items = res.data

    if not items:
        raise HTTPException(status_code=400, detail="No clean items found in wardrobe. Upload some clothes first!")

    rule = OCCASION_RULES.get(occasion.lower(), OCCASION_RULES["everyday"])
    strict_items = [i for i in items if _is_allowed_for_occasion(i, rule)]

    if not strict_items:
        return score_outfits_python(items, occasion, weather)

    wardrobe_summary = [
        {
            "id": i["id"],
            "name": i["name"],
            "category": i["category"],
            "color": i["primary_color"],
            "hex": i["color_hex"],
            "fabric": i["fabric"],
            "formality": i["formality"],
            "last_worn": i["last_worn"],
        }
        for i in strict_items
    ]

    prompt = (
        f"You are an expert personal fashion stylist. "
        f"Today's weather: {weather}. Occasion: {occasion}. "
        f"Using ONLY the item IDs from this pre-filtered clean wardrobe list, suggest up to 3 cohesive outfits "
        f"combining the best color harmony, fabrics suitable for the weather, and balanced silhouettes. "
        f"Do NOT suggest heavy jackets above 24°C unless it is a party/evening look or an office blazer. Explain briefly why each works.\n\nWardrobe:\n{json.dumps(wardrobe_summary)}"
    )

    try:
        print("Calling gemini-helium with strict 4s cap...")
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                generate_json_with_fallback,
                prompt,
                DailyOutfitResponse,
                ["gemini-helium"],
            )
            result = future.result(timeout=4.0)
    except (FuturesTimeoutError, Exception) as e:
        print(f"Gemini skipped/timed out ({e}); returning instant Python match.")
        result = score_outfits_python(items, occasion, weather)

    result["weather_summary"] = weather
    return result


@app.post("/try-on")
async def virtual_try_on(
    person_image: UploadFile = File(...),
    garment_url: str = Form(...),
    garment_description: str = Form("clothing item"),
    garment_rotate: int = Form(0),
):
    person_bytes = fix_orientation(await person_image.read(), rotate_deg=0)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_person:
        tmp_person.write(person_bytes)
        person_path = tmp_person.name

    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(garment_url, timeout=15.0)
            resp.raise_for_status()
            oriented = fix_orientation(resp.content, rotate_deg=garment_rotate)
            garment_bytes = flatten_to_white_rgb(oriented)
    except Exception as e:
        if os.path.exists(person_path):
            os.remove(person_path)
        raise HTTPException(status_code=400, detail=f"Could not download garment image: {e}")

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_garment:
        tmp_garment.write(garment_bytes)
        garment_path = tmp_garment.name

    try:
        print("Calling yisol/IDM-VTON for virtual try-on (max 90s)...")
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                _call_tryon_space,
                person_path,
                garment_path,
                garment_description,
            )
            out_path = future.result(timeout=90)

        if not out_path or not os.path.exists(out_path):
            raise HTTPException(status_code=502, detail="Try-on space returned no image.")

        with open(out_path, "rb") as f:
            result_bytes = f.read()

        filename = f"tryon_{uuid.uuid4()}.png"
        supabase.storage.from_("wardrobe").upload(
            path=filename,
            file=result_bytes,
            file_options={"content-type": "image/png"},
        )
        tryon_url = supabase.storage.from_("wardrobe").get_public_url(filename)
        return {"tryon_url": tryon_url}
    except FuturesTimeoutError:
        raise HTTPException(status_code=504, detail="Virtual try-on timed out (90s). Hugging Face queue may be busy.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Virtual try-on failed: {e}")
    finally:
        if os.path.exists(person_path):
            os.remove(person_path)
        if os.path.exists(garment_path):
            os.remove(garment_path)


@app.post("/wear")
def mark_outfit_worn(req: WearRequest):
    today_str = date.today().isoformat()
    supabase.table("outfit_logs").insert({
        "item_ids": req.item_ids,
        "occasion": req.occasion,
        "weather_summary": req.weather_summary,
        "accepted": True,
    }).execute()

    updated_items = []
    for item_id in req.item_ids:
        row = supabase.table("wardrobe_items").select("wear_count, max_wears_before_wash").eq("id", item_id).single().execute().data
        new_count = (row["wear_count"] or 0) + 1
        new_status = "dirty" if new_count >= (row["max_wears_before_wash"] or 1) else "clean"
        upd = supabase.table("wardrobe_items").update({
            "wear_count": new_count,
            "last_worn": today_str,
            "status": new_status,
        }).eq("id", item_id).execute()
        updated_items.append(upd.data[0])

    return {"updated": updated_items}


@app.post("/laundry/reset")
def reset_laundry():
    res = supabase.table("wardrobe_items").update({"status": "clean", "wear_count": 0}).eq("status", "dirty").execute()
    return {"reset_count": len(res.data)}
```[cite: 2]

Save `main.py` (`Ctrl + S`), then check `[http://127.0.0.1:8000/app](http://127.0.0.1:8000/app)` in Chrome. Ready for **Step 3: Dynamic `API_BASE` and service worker registration in `index.html`**?