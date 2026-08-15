# KrishokBondhu AI — Technical Plan

An AI-powered Agri-Tech assistant for Bangladeshi farmers: crop disease detection, Bangla voice interface, and market price prediction.

---

## 1. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        MOBILE APP (Flutter)                       │
│  ┌───────────┐  ┌───────────────┐  ┌─────────────────────────┐  │
│  │  Camera /  │  │  Bangla Voice │  │  Market Price Dashboard  │  │
│  │  Gallery   │  │  Recorder     │  │  (charts, sell/wait tip) │  │
│  └─────┬──────┘  └──────┬────────┘  └────────────┬─────────────┘ │
└────────┼─────────────────┼─────────────────────────┼──────────────┘
         │ image (multipart)│ audio (multipart)       │ REST/GraphQL
         ▼                  ▼                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    BACKEND API (FastAPI)                          │
│  /predict-disease   /voice-query   /market-price   /auth  /crops  │
│  - Request validation, auth (JWT), rate limiting                  │
│  - Orchestrates calls to AI Pipeline services                     │
│  - Writes results to DB, returns JSON (+ Bangla TTS audio URL)    │
└───────┬───────────────┬───────────────────┬───────────────┬──────┘
        │                │                   │               │
        ▼                ▼                   ▼               ▼
┌───────────────┐ ┌──────────────┐  ┌────────────────┐ ┌───────────┐
│  AI PIPELINE    │ │  AI PIPELINE │  │  AI PIPELINE    │ │  Storage  │
│  Disease CNN    │ │  Bangla ASR  │  │  Price Forecast │ │  (S3/     │
│  (ResNet/EffNet)│ │  (Whisper/   │  │  (LSTM/Prophet/ │ │  Firebase │
│  served via     │ │  wav2vec2-bn)│  │  XGBoost)       │ │  Storage) │
│  TorchServe /   │ │  + Bangla TTS│  │                 │ │  images,  │
│  ONNX Runtime   │ │  (Coqui/     │  │                 │ │  audio    │
│                 │ │  gTTS-bn)    │  │                 │ │  clips    │
└───────┬─────────┘ └──────┬───────┘  └────────┬────────┘ └───────────┘
        │                  │                    │
        └──────────────────┴────────────────────┘
                            ▼
              ┌─────────────────────────────┐
              │   DATABASE (PostgreSQL)      │
              │  users, predictions, crops,  │
              │  market_prices, treatments   │
              │  + Redis (cache/session)     │
              └─────────────────────────────┘
```

**Layer responsibilities**

| Layer | Tech | Responsibility |
|---|---|---|
| Frontend | Flutter (or React Native) | Camera capture, voice recording/playback, offline-first caching, Bangla UI |
| Backend API | FastAPI + Uvicorn/Gunicorn | Auth, validation, routing to AI services, DB writes |
| CV Pipeline | PyTorch (ResNet50/EfficientNet), served via TorchServe or ONNX Runtime | Leaf disease classification |
| Voice Pipeline | Whisper (fine-tuned) or wav2vec2-bn for ASR; Coqui TTS / gTTS-bn for TTS | Bangla speech in/out |
| Price Pipeline | Prophet / LSTM / XGBoost | Time-series price forecasting per crop/district |
| Database | PostgreSQL (structured) + Redis (cache) | Persistence, session, rate limiting |
| Object Storage | Firebase Storage / AWS S3 | User-uploaded images and voice clips |
| Infra | Docker + Docker Compose → later Kubernetes/Cloud Run | Containerized deployment |

For a solo dev, start everything in **one Docker Compose stack** (FastAPI + Postgres + Redis), with model inference running in-process initially — split into microservices only once you have real load.

---

## 2. Dataset & Training Plan

### 2.1 Datasets for Crop Disease Detection

| Dataset | Notes |
|---|---|
| **PlantVillage** | ~54,000 labeled leaf images, 38 classes, 14 crop species. Good pretraining base but mostly lab-condition (clean background) images — won't generalize well to real field photos alone. |
| **PlantDoc** | ~2,600 field images (real backgrounds), 13 species, 27 classes. Much closer to real farmer photos — use for fine-tuning/domain adaptation. |
| **Rice Leaf Disease datasets (Kaggle)** | Several Bangladesh-relevant rice datasets (Rice Leaf Diseases, BRLD) covering blast, brown spot, bacterial blight — highly relevant since rice dominates BD agriculture. |
| **Mendeley/BARI-linked datasets** | Search Mendeley Data for "Bangladesh crop disease" — occasional datasets from local agricultural universities (BAU, BSMRAU) for jute, potato, brinjal, tomato diseases. |
| **Your own field data** | Long-term, the highest-value dataset is one you collect yourself: partner with local farmers/agri extension officers, photograph real diseased leaves under BD field conditions, and label with help of an agronomist or BARI (Bangladesh Agricultural Research Institute) expert. |

**Practical plan:** Pretrain/validate architecture on PlantVillage → fine-tune on PlantDoc + BD-specific rice/jute/potato datasets → continuously expand with real user-submitted images (with consent) once the app is live, creating a feedback loop.

### 2.2 Model Training (PyTorch)

Use transfer learning — don't train from scratch. EfficientNet-B0 or ResNet50 pretrained on ImageNet is a strong starting point and is small enough to eventually convert to mobile-friendly formats (TFLite/ONNX) for on-device fallback.

```python
# train.py — fine-tune ResNet50 for leaf disease classification
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 20          # set to your merged label count
DATA_DIR = "data/leaf_dataset"  # ImageFolder structure: train/<class>/*.jpg, val/<class>/*.jpg
BATCH_SIZE = 32
EPOCHS = 15
LR = 3e-4

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(f"{DATA_DIR}/train", transform=train_tf)
val_ds = datasets.ImageFolder(f"{DATA_DIR}/val", transform=val_tf)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
for param in model.parameters():
    param.requires_grad = False           # freeze backbone first
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.fc.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

def run_epoch(loader, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total

best_acc = 0
for epoch in range(EPOCHS):
    # unfreeze last two blocks after warmup for fine-tuning
    if epoch == 5:
        for name, param in model.named_parameters():
            if "layer4" in name or "layer3" in name:
                param.requires_grad = True
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), lr=LR / 10
        )

    train_loss, train_acc = run_epoch(train_loader, train=True)
    val_loss, val_acc = run_epoch(val_loader, train=False)
    scheduler.step()
    print(f"Epoch {epoch+1}/{EPOCHS} | train_loss={train_loss:.4f} acc={train_acc:.3f} "
          f"| val_loss={val_loss:.4f} acc={val_acc:.3f}")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "best_disease_model.pt")

print(f"Best val accuracy: {best_acc:.3f}")
```

**Tips specific to this project:**
- Merge overlapping classes across datasets carefully (e.g., "rice_blast" from two sources must map to one label).
- Log a confusion matrix — in agriculture, confusing "healthy" with "early-stage disease" is the costliest error type; weight your loss or oversample early-stage examples.
- Export to **ONNX** or **TFLite** after training for fast, cheap server inference and eventual on-device (offline) use for low-connectivity rural areas.
- Track experiments with Weights & Biases or plain CSV logs — you'll iterate on datasets a lot.

### 2.3 Bangla Voice Models

- **ASR (speech→text):** Fine-tune OpenAI Whisper (small/base) on Bangla, or use `bengali-ai/wav2vec2-large-xlsr-bengali` from Hugging Face as a starting checkpoint. Bangla-specific datasets: **Mozilla Common Voice (Bengali)**, **OpenSLR Bengali ASR corpus**, **Google Bengali speech corpus**.
- **TTS (text→speech):** Coqui TTS has Bangla community models; Google Cloud TTS and gTTS also support Bengali (`bn`) if you're OK with a cloud dependency for MVP speed. For farmer-facing UX, a cloud STT/TTS API (Google Cloud Speech-to-Text/Text-to-Speech, both support Bangla) is the fastest path to a working MVP — swap for self-hosted models later once usage scale justifies the engineering cost.

### 2.4 Market Price Prediction

- Data sources: **DAM (Department of Agricultural Marketing) Bangladesh** publishes daily wholesale/retail price data; also check **bdstat.gov.bd** and district-level bazar data if available via scraping (respect terms of service) or manual entry initially.
- Start simple: a **Prophet** or **SARIMA** model per crop is enough for an MVP trend/seasonality forecast; move to **LSTM** or **XGBoost with lag features** once you have more historical data and want to factor in weather/festival demand spikes.

---

## 3. Backend API (FastAPI)

### 3.1 Project structure

```
krishokbondhu-backend/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── models/
│   │   ├── disease_model.py      # loads CNN, runs inference
│   │   ├── voice_pipeline.py     # STT/TTS wrappers
│   │   └── price_model.py        # forecasting
│   ├── routers/
│   │   ├── disease.py
│   │   ├── voice.py
│   │   └── market.py
│   ├── schemas.py                # Pydantic request/response models
│   └── db.py
├── weights/best_disease_model.pt
├── requirements.txt
└── Dockerfile
```

### 3.2 `/predict-disease` endpoint

```python
# app/models/disease_model.py
import torch
from torchvision import transforms, models
from PIL import Image
import io

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "rice_blast", "rice_brown_spot", "rice_healthy",
    "potato_early_blight", "potato_late_blight", "potato_healthy",
    # ... full label list, keep in sync with training
]

# Treatment info sourced from BARI/DAE recommendations — keep in a config/DB, not hardcoded long-term
TREATMENTS = {
    "rice_blast": {
        "bn_name": "ধানের ব্লাস্ট রোগ",
        "advice_bn": "আক্রান্ত অংশ কেটে ফেলুন এবং ট্রাইসাইক্লাজল জাতীয় ছত্রাকনাশক প্রয়োগ করুন। কৃষি সম্প্রসারণ অধিদপ্তরের সাথে যোগাযোগ করুন।",
        "advice_en": "Remove infected parts; apply a tricyclazole-based fungicide. Consult your local DAE office before purchase.",
    },
    # ... rest of the class -> treatment map
}

class DiseaseClassifier:
    def __init__(self, weights_path: str):
        self.model = models.resnet50(weights=None)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, len(CLASS_NAMES))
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
        top_probs, top_idx = torch.topk(probs, top_k)

        results = []
        for prob, idx in zip(top_probs.tolist(), top_idx.tolist()):
            label = CLASS_NAMES[idx]
            results.append({
                "label": label,
                "confidence": round(prob, 4),
                "treatment": TREATMENTS.get(label),
            })
        return results

# instantiate once at startup, not per request
classifier = DiseaseClassifier("weights/best_disease_model.pt")
```

```python
# app/routers/disease.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.models.disease_model import classifier

router = APIRouter(prefix="/predict-disease", tags=["disease"])

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_SIZE_MB = 8

@router.post("")
async def predict_disease(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(400, "Unsupported file type. Upload JPEG/PNG/WEBP.")

    image_bytes = await file.read()
    if len(image_bytes) > MAX_SIZE_MB * 1024 * 1024:
        raise HTTPException(400, f"File too large. Max {MAX_SIZE_MB}MB.")

    try:
        results = classifier.predict(image_bytes, top_k=3)
    except Exception as e:
        raise HTTPException(500, f"Inference failed: {e}")

    return {
        "predictions": results,
        "top_prediction": results[0],
    }
```

```python
# app/main.py
from fastapi import FastAPI
from app.routers import disease, voice, market

app = FastAPI(title="KrishokBondhu AI API", version="0.1.0")

app.include_router(disease.router)
app.include_router(voice.router)
app.include_router(market.router)

@app.get("/health")
def health():
    return {"status": "ok"}
```

### 3.3 Bangla voice pipeline (concept + code skeleton)

Flow: farmer records a voice query → app uploads audio → backend runs **ASR (Bangla speech→text)** → text is matched to an intent (e.g., "disease help", "price check") or passed to a small NLU/LLM layer → backend responds with text → **TTS (text→Bangla speech)** → audio URL returned to app for playback.

```python
# app/models/voice_pipeline.py
from google.cloud import speech, texttospeech
import io

class BanglaVoicePipeline:
    """MVP version using Google Cloud Speech APIs (fast to ship).
    Swap internals for self-hosted Whisper-bn / Coqui TTS later without
    changing the router interface."""

    def __init__(self):
        self.stt_client = speech.SpeechClient()
        self.tts_client = texttospeech.TextToSpeechClient()

    def speech_to_text(self, audio_bytes: bytes) -> str:
        audio = speech.RecognitionAudio(content=audio_bytes)
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code="bn-BD",
        )
        response = self.stt_client.recognize(config=config, audio=audio)
        if not response.results:
            return ""
        return response.results[0].alternatives[0].transcript

    def text_to_speech(self, text_bn: str) -> bytes:
        synthesis_input = texttospeech.SynthesisInput(text=text_bn)
        voice = texttospeech.VoiceSelectionParams(
            language_code="bn-IN", ssml_gender=texttospeech.SsmlVoiceGender.FEMALE
        )
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3
        )
        response = self.tts_client.synthesize_speech(
            input=synthesis_input, voice=voice, audio_config=audio_config
        )
        return response.audio_content

voice_pipeline = BanglaVoicePipeline()
```

```python
# app/routers/voice.py
from fastapi import APIRouter, UploadFile, File
from fastapi.responses import StreamingResponse
from app.models.voice_pipeline import voice_pipeline
import io

router = APIRouter(prefix="/voice-query", tags=["voice"])

def route_intent(text_bn: str) -> str:
    """Very simple keyword-based intent router for MVP.
    Replace with a proper NLU classifier or LLM prompt once you have
    real usage data."""
    if "দাম" in text_bn or "বাজার" in text_bn:      # "price" / "market"
        return "এই মুহূর্তে ধানের বাজার দর প্রতি মণ ১২০০ টাকা।"  # example — pull from DB in prod
    if "রোগ" in text_bn or "পাতা" in text_bn:         # "disease" / "leaf"
        return "ফসলের ছবি তুলে আপলোড করুন, আমি রোগ শনাক্ত করে দিচ্ছি।"
    return "দুঃখিত, আমি বুঝতে পারিনি। আবার বলুন।"

@router.post("")
async def voice_query(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    transcript = voice_pipeline.speech_to_text(audio_bytes)
    reply_text = route_intent(transcript)
    reply_audio = voice_pipeline.text_to_speech(reply_text)

    return StreamingResponse(
        io.BytesIO(reply_audio),
        media_type="audio/mpeg",
        headers={
            "X-Transcript": transcript,
            "X-Reply-Text": reply_text,
        },
    )
```

`requirements.txt` essentials: `fastapi`, `uvicorn[standard]`, `python-multipart`, `torch`, `torchvision`, `pillow`, `google-cloud-speech`, `google-cloud-texttospeech`, `sqlalchemy`, `psycopg2-binary`, `redis`.

---

## 4. Frontend Integration (Flutter)

```dart
// disease_scan_screen.dart
import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:http/http.dart' as http;
import 'dart:convert';

class DiseaseScanScreen extends StatefulWidget {
  const DiseaseScanScreen({super.key});
  @override
  State<DiseaseScanScreen> createState() => _DiseaseScanScreenState();
}

class _DiseaseScanScreenState extends State<DiseaseScanScreen> {
  File? _image;
  bool _loading = false;
  Map<String, dynamic>? _result;

  final ImagePicker _picker = ImagePicker();
  static const String apiBaseUrl = "https://api.krishokbondhu.ai"; // your backend

  Future<void> _pickImage(ImageSource source) async {
    final picked = await _picker.pickImage(
      source: source,
      maxWidth: 1024,
      imageQuality: 85,
    );
    if (picked == null) return;
    setState(() => _image = File(picked.path));
    await _uploadImage(_image!);
  }

  Future<void> _uploadImage(File image) async {
    setState(() { _loading = true; _result = null; });
    try {
      final uri = Uri.parse("$apiBaseUrl/predict-disease");
      final request = http.MultipartRequest("POST", uri)
        ..files.add(await http.MultipartFile.fromPath("file", image.path));

      final streamedResponse = await request.send();
      final response = await http.Response.fromStream(streamedResponse);

      if (response.statusCode == 200) {
        setState(() => _result = jsonDecode(response.body));
      } else {
        _showError("সার্ভার এরর: ${response.statusCode}");
      }
    } catch (e) {
      _showError("নেটওয়ার্ক সমস্যা। আবার চেষ্টা করুন।");
    } finally {
      setState(() => _loading = false);
    }
  }

  void _showError(String msg) {
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(msg)));
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("ফসলের রোগ শনাক্তকরণ")),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          children: [
            if (_image != null)
              ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: Image.file(_image!, height: 220, fit: BoxFit.cover),
              ),
            const SizedBox(height: 16),
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceEvenly,
              children: [
                ElevatedButton.icon(
                  onPressed: () => _pickImage(ImageSource.camera),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text("ছবি তুলুন"),
                ),
                ElevatedButton.icon(
                  onPressed: () => _pickImage(ImageSource.gallery),
                  icon: const Icon(Icons.photo_library),
                  label: const Text("গ্যালারি থেকে"),
                ),
              ],
            ),
            const SizedBox(height: 24),
            if (_loading) const CircularProgressIndicator(),
            if (_result != null) _buildResultCard(_result!),
          ],
        ),
      ),
    );
  }

  Widget _buildResultCard(Map<String, dynamic> result) {
    final top = result["top_prediction"];
    final treatment = top["treatment"];
    return Card(
      elevation: 3,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              treatment?["bn_name"] ?? top["label"],
              style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
            ),
            Text("নির্ভুলতা: ${(top["confidence"] * 100).toStringAsFixed(1)}%"),
            const SizedBox(height: 8),
            if (treatment != null) Text(treatment["advice_bn"]),
          ],
        ),
      ),
    );
  }
}
```

Add to `pubspec.yaml`: `image_picker`, `http`.

For **voice**, use the `record` package to capture a WAV/AAC clip, POST it as multipart to `/voice-query`, and play the returned MP3 stream with `just_audio` or `audioplayers` — same multipart-upload pattern as above, just swapping the endpoint and picker for a recorder.

---

## 5. Step-by-Step MVP Roadmap (Solo Developer)

Assumes part-time work alongside studies — adjust pace to your schedule.

| Phase | Duration | Deliverable |
|---|---|---|
| **1. Setup & data collection** | Week 1–2 | Dev environment, GitHub repo, download PlantVillage + PlantDoc + BD rice dataset, clean/merge labels |
| **2. Disease model v1** | Week 3–4 | Fine-tuned ResNet50/EfficientNet, >80% val accuracy on held-out set, exported `.pt` + ONNX |
| **3. Backend core** | Week 5–6 | FastAPI skeleton, `/predict-disease` working end-to-end, Postgres schema for users/predictions, Dockerized |
| **4. Flutter MVP UI** | Week 7–8 | Camera capture screen, calls real API, displays disease + Bangla treatment advice, basic auth (email/OTP) |
| **5. Voice interface v1** | Week 9–10 | Integrate Google Cloud STT/TTS for `bn-BD`, simple keyword-based intent router, voice screen in app |
| **6. Market price v1** | Week 11–12 | Scrape/manually seed DAM price data, train Prophet model per major crop, `/market-price` endpoint + simple chart in app |
| **7. Closed beta** | Week 13–14 | Test with 10–20 real farmers/agri students, collect real field photos (with consent) to expand dataset, fix top bugs |
| **8. Polish & launch prep** | Week 15–16 | Error handling, offline caching for poor connectivity, app store listing, treatment-content review with an agronomist |

**Total: ~4 months to a usable closed-beta MVP.** After that: expand crop coverage, replace cloud STT/TTS with self-hosted Bangla models to cut costs, and build the feedback loop where user-submitted images continuously improve the disease model.

**Immediate next steps I'd suggest:**
1. Lock down your class list (which crops/diseases v1 will cover) — this drives everything else.
2. Get the PlantVillage + PlantDoc download and folder structure working today so training can start this week.
3. Stand up the FastAPI skeleton with the `/health` and `/predict-disease` routes even before the model is fully trained (use a stub that returns dummy predictions) so frontend work can start in parallel.
