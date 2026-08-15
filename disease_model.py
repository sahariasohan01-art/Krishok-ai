import io
import os
import random

import torch
from PIL import Image
from torchvision import transforms, models

from app.config import settings

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Keep this list in sync with the labels used in ml/train.py
CLASS_NAMES = [
    "rice_blast", "rice_brown_spot", "rice_healthy",
    "potato_early_blight", "potato_late_blight", "potato_healthy",
    "tomato_leaf_curl", "tomato_healthy",
    "jute_stem_rot", "jute_healthy",
]

# Treatment advice — move to DB once you have an admin panel for agronomists to edit
TREATMENTS = {
    "rice_blast": {
        "bn_name": "ধানের ব্লাস্ট রোগ",
        "advice_bn": "আক্রান্ত অংশ কেটে ফেলুন এবং ট্রাইসাইক্লাজল জাতীয় ছত্রাকনাশক প্রয়োগ করুন। কৃষি সম্প্রসারণ অধিদপ্তরের সাথে যোগাযোগ করুন।",
        "advice_en": "Remove infected parts; apply a tricyclazole-based fungicide. Consult your local DAE office before purchase.",
    },
    "rice_brown_spot": {
        "bn_name": "ধানের বাদামি দাগ রোগ",
        "advice_bn": "সুষম সার প্রয়োগ করুন এবং প্রয়োজনে ম্যানকোজেব জাতীয় ছত্রাকনাশক ব্যবহার করুন।",
        "advice_en": "Apply balanced fertilizer; use a mancozeb-based fungicide if needed.",
    },
    "rice_healthy": {
        "bn_name": "সুস্থ ধান গাছ",
        "advice_bn": "গাছটি সুস্থ আছে। নিয়মিত পর্যবেক্ষণ চালিয়ে যান।",
        "advice_en": "Plant appears healthy. Continue regular monitoring.",
    },
    "potato_early_blight": {
        "bn_name": "আলুর আগাম ধ্বসা রোগ",
        "advice_bn": "আক্রান্ত পাতা অপসারণ করুন এবং ক্লোরোথ্যালোনিল জাতীয় ছত্রাকনাশক স্প্রে করুন।",
        "advice_en": "Remove affected leaves; spray a chlorothalonil-based fungicide.",
    },
    "potato_late_blight": {
        "bn_name": "আলুর নাবি ধ্বসা রোগ",
        "advice_bn": "দ্রুত আক্রান্ত গাছ ধ্বংস করুন এবং কৃষি অফিসারের পরামর্শ নিন — এটি দ্রুত ছড়ায়।",
        "advice_en": "Destroy infected plants quickly and consult an agriculture officer — this spreads fast.",
    },
    "potato_healthy": {
        "bn_name": "সুস্থ আলু গাছ",
        "advice_bn": "গাছটি সুস্থ আছে।",
        "advice_en": "Plant appears healthy.",
    },
    "tomato_leaf_curl": {
        "bn_name": "টমেটোর পাতা কোঁকড়ানো রোগ",
        "advice_bn": "সাদা মাছি দমন করুন এবং আক্রান্ত গাছ সরিয়ে ফেলুন।",
        "advice_en": "Control whiteflies and remove infected plants; this is virus-transmitted.",
    },
    "tomato_healthy": {
        "bn_name": "সুস্থ টমেটো গাছ",
        "advice_bn": "গাছটি সুস্থ আছে।",
        "advice_en": "Plant appears healthy.",
    },
    "jute_stem_rot": {
        "bn_name": "পাটের কান্ড পচা রোগ",
        "advice_bn": "জলাবদ্ধতা এড়িয়ে চলুন এবং কার্বেন্ডাজিম জাতীয় ছত্রাকনাশক প্রয়োগ করুন।",
        "advice_en": "Avoid waterlogging; apply a carbendazim-based fungicide.",
    },
    "jute_healthy": {
        "bn_name": "সুস্থ পাট গাছ",
        "advice_bn": "গাছটি সুস্থ আছে।",
        "advice_en": "Plant appears healthy.",
    },
}


class DiseaseClassifier:
    """Real CNN-backed classifier. Loads a fine-tuned ResNet50 checkpoint."""

    def __init__(self, weights_path: str, num_classes: int):
        self.model = models.resnet50(weights=None)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, num_classes)
        self.model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        self.model.to(DEVICE).eval()

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def predict(self, image_bytes: bytes, top_k: int = 3):
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(DEVICE)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        top_probs, top_idx = torch.topk(probs, min(top_k, len(CLASS_NAMES)))

        results = []
        for prob, idx in zip(top_probs.tolist(), top_idx.tolist()):
            label = CLASS_NAMES[idx]
            results.append({
                "label": label,
                "confidence": round(prob, 4),
                "treatment": TREATMENTS.get(label),
            })
        return results


class StubClassifier:
    """Fallback used when no trained weights exist yet, so the API and
    frontend can be built and tested end-to-end before training finishes.
    Set USE_STUB_MODEL=False in .env once you have a real checkpoint."""

    def predict(self, image_bytes: bytes, top_k: int = 3):
        # Validate it's actually a readable image, same as the real path would
        Image.open(io.BytesIO(image_bytes)).convert("RGB")

        sample_labels = random.sample(CLASS_NAMES, k=min(top_k, len(CLASS_NAMES)))
        results = []
        remaining = 1.0
        for i, label in enumerate(sample_labels):
            conf = round(remaining * random.uniform(0.4, 0.9), 4) if i < len(sample_labels) - 1 else round(remaining, 4)
            remaining -= conf
            results.append({
                "label": label,
                "confidence": max(conf, 0.01),
                "treatment": TREATMENTS.get(label),
            })
        results.sort(key=lambda r: r["confidence"], reverse=True)
        return results


def load_classifier():
    if settings.use_stub_model or not os.path.exists(settings.disease_model_path):
        return StubClassifier()
    return DiseaseClassifier(settings.disease_model_path, settings.num_classes)


classifier = load_classifier()
