
---

# 🧠 AGENT ARCHITECTURE

![Image](https://www.researchgate.net/publication/316818527/figure/fig1/AS%3A551276161519616%401508445887645/Online-machine-learning-versus-batch-learning-a-Batch-machine-learning-workflow-b.png)

![Image](https://s3.stackabuse.com/media/articles/how-to-use-the-gpu-with-pytorch-1.png)

![Image](https://learnopencv.com/wp-content/uploads/2024/12/feature-image-image-captioning.gif)

![Image](https://media.springernature.com/m685/springer-static/image/art%3A10.1038%2Fs41598-024-69664-1/MediaObjects/41598_2024_69664_Fig1_HTML.png)

```
images/
   ├── img1.jpg
   ├── img2.jpg
   └── ...

↓ batch (8–16)
BLIP Image Captioning
↓
Disaster Classifier
↓
Hashtag Generator
↓
Checkpoint (.csv)
↓
Final Excel (.xlsx)
```

---

# 🧱 PROJECT STRUCTURE

```
disaster_agent/
│
├── images/                 ← your 65,000 images
├── checkpoints/
│   └── progress.csv        ← auto-saved
├── output/
│   └── disaster_data.xlsx
├── agent.py                ← MAIN SCRIPT
└── requirements.txt
```

---

# 1️⃣ `requirements.txt`

```txt
torch
transformers
pillow
pandas
tqdm
openpyxl
```

Install:

```bash
pip install -r requirements.txt
```

---

# 2️⃣ `agent.py` (FULL CODE)

```python
import os
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import BlipProcessor, BlipForConditionalGeneration

# ================= CONFIG =================
IMAGE_DIR = "images"
CHECKPOINT_DIR = "checkpoints"
OUTPUT_DIR = "output"

CHECKPOINT_FILE = f"{CHECKPOINT_DIR}/progress.csv"
FINAL_EXCEL = f"{OUTPUT_DIR}/disaster_data.xlsx"

BATCH_SIZE = 8              # change to 16 if GPU strong
CHECKPOINT_EVERY = 1000     # save every N images

# =========================================

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============ GPU AUTO DETECTION ==========
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Running on: {DEVICE.upper()}")

# ============ LOAD MODEL ==================
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(DEVICE)
model.eval()

# ============ LOAD CHECKPOINT =============
if os.path.exists(CHECKPOINT_FILE):
    df_checkpoint = pd.read_csv(CHECKPOINT_FILE)
    processed_images = set(df_checkpoint["image_name"].tolist())
    results = df_checkpoint.to_dict("records")
    print(f"🔁 Resuming from checkpoint: {len(processed_images)} images done")
else:
    processed_images = set()
    results = []
    print("🆕 Starting fresh run")

# ============ DISASTER CLASSIFIER ==========
def classify_disaster(text):
    text = text.lower()
    if any(k in text for k in ["flood", "water", "submerged"]):
        return "Flood"
    elif any(k in text for k in ["fire", "smoke", "burning"]):
        return "Fire"
    elif any(k in text for k in ["earthquake", "collapsed", "rubble"]):
        return "Earthquake"
    elif any(k in text for k in ["cyclone", "storm", "hurricane"]):
        return "Cyclone"
    elif any(k in text for k in ["landslide", "mud", "debris"]):
        return "Landslide"
    else:
        return "Other"

# ============ HASHTAG GENERATOR ============
def generate_tags(disaster):
    base = "#disaster #emergency #climatechange"
    return f"#{disaster.lower()} {base}"

# ============ BATCH GENERATOR ==============
def batcher(lst, batch_size):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]

# ============ MAIN LOOP ====================
all_images = [
    img for img in os.listdir(IMAGE_DIR)
    if img.lower().endswith((".png", ".jpg", ".jpeg"))
    and img not in processed_images
]

counter = len(results)

for batch in tqdm(batcher(all_images, BATCH_SIZE),
                  total=len(all_images)//BATCH_SIZE + 1):

    images = []
    names = []

    for img_name in batch:
        try:
            img = Image.open(os.path.join(IMAGE_DIR, img_name)).convert("RGB")
            images.append(img)
            names.append(img_name)
        except:
            continue

    if not images:
        continue

    inputs = processor(images, return_tensors="pt", padding=True).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=40)

    captions = processor.batch_decode(outputs, skip_special_tokens=True)

    for img_name, caption in zip(names, captions):
        disaster = classify_disaster(caption)
        tags = generate_tags(disaster)

        results.append({
            "image_name": img_name,
            "text_with_tags": f"{caption}. {tags}",
            "disaster_type": disaster
        })

        counter += 1

        # ============ CHECKPOINT SAVE ============
        if counter % CHECKPOINT_EVERY == 0:
            pd.DataFrame(results).to_csv(CHECKPOINT_FILE, index=False)
            print(f"💾 Checkpoint saved at {counter} images")

# ============ FINAL SAVE ===================
df = pd.DataFrame(results)
df.to_excel(FINAL_EXCEL, index=False)

# Save final checkpoint
df.to_csv(CHECKPOINT_FILE, index=False)

print("✅ Processing complete")
print(f"📊 Output saved to: {FINAL_EXCEL}")
```

---

# 3️⃣ HOW TO RUN (STEP-BY-STEP)

### 📁 Step 1: Put Images

```
disaster_agent/images/
   ├── img001.jpg
   ├── img002.jpg
```

---

### 🖥️ Step 2: Run Script

```bash
python agent.py
```

---

### 🔄 Resume After Crash?

Just run again:

```bash
python agent.py
```

✔ Automatically continues from last saved image.

---

# ⚡ PERFORMANCE GUIDE

| Hardware | Batch Size | Speed  |
| -------- | ---------- | ------ |
| CPU only | 4–8        | Slow   |
| GTX 1650 | 8          | Medium |
| RTX 3060 | 16         | Fast   |
| Colab T4 | 16         | Fast   |


