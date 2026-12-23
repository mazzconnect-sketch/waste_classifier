import asyncio
import os
import edge_tts

os.makedirs("static/audio", exist_ok=True)

EN_VOICE = "en-US-GuyNeural"      # Clear natural male English voice
UR_VOICE = "ur-PK-AsadNeural"     # Clear natural Pakistani male Urdu voice

ENGLISH_CLIPS = {
    "plastic": "Plastic. Empty any leftover liquid, flatten the plastic item, and place it in the Blue Plastic Bin.",
    "paper": "Paper. Keep paper and cardboard dry and clean, flatten boxes, and place in the Green Paper Bin.",
    "glass": "Glass. Rinse the glass bottle or jar, remove metal lids, and place carefully in the Yellow Glass Bin.",
    "metal": "Metal. Empty and rinse cans or tins, crush if safe, and place in the Grey Metal Bin.",
    "organic": "Organic. Separate from plastic bags and place food scraps, peels, or leaves in the Brown Compost Bin.",
    "unknown": "Unknown. Not sure. Item does not belong to the five waste categories, or needs a clearer angle in good lighting.",
    "standby": "Upload an image or scan a waste item to see disposal steps.",
}

URDU_CLIPS = {
    "plastic": "پلاسٹک۔ پلاسٹک کی بوتل یا پیکٹ خالی کر کے دبائیں اور نیلے ری سائیکلنگ ڈبے میں ڈالیں۔",
    "paper": "کاغذ۔ کاغذ اور گتے کو خشک اور صاف رکھیں، ڈبوں کو تہہ کریں اور سبز ڈبے میں ڈالیں۔",
    "glass": "شیشہ۔ شیشے کی بوتل یا جار کو دھو لیں، ڈھکن اتاریں اور احتیاط سے پیلے ڈبے میں ڈالیں۔",
    "metal": "دھات۔ دھاتی ڈبے یا کین خالی کر کے دھو لیں اور سرمئی ڈبے میں ڈالیں۔",
    "organic": "نامیاتی کچرا۔ پلاسٹک تھیلی سے الگ کر کے پھلوں کے چھلکے اور بچا ہوا کھانا بھورے کمپوسٹ ڈبے میں ڈالیں۔",
    "unknown": "یقین نہیں ہے۔ یہ چیز ان پانچ کچرے کی اقسام میں شامل نہیں یا بہتر روشنی میں واضح زاویے سے دکھائیں۔",
    "standby": "کوڑے کی قسم جاننے کے لیے تصویر اپ لوڈ کریں یا کیمرہ استعمال کریں۔",
}

async def main():
    for key, text in ENGLISH_CLIPS.items():
        path = f"static/audio/en_{key}.mp3"
        await edge_tts.Communicate(text, EN_VOICE).save(path)
        print("Saved:", path)
    for key, text in URDU_CLIPS.items():
        path = f"static/audio/ur_{key}.mp3"
        await edge_tts.Communicate(text, UR_VOICE).save(path)
        print("Saved:", path)

asyncio.run(main())