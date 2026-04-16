import os
from icrawler.builtin import BingImageCrawler, GoogleImageCrawler
from mtcnn.mtcnn import MTCNN
from PIL import Image
import numpy as np

# Create folders
os.makedirs("dataset", exist_ok=True)

detector = MTCNN()

celebrities = {
    "shahrukh_khan": "Shah Rukh Khan face portrait",
    "deepika_padukone": "Deepika Padukone face close up",
    "ranveer_singh": "Ranveer Singh face portrait",
    "alia_bhatt": "Alia Bhatt face close up",
    "salman_khan": "Salman Khan face portrait",
    "priyanka_chopra": "Priyanka Chopra face close up",
    "hrithik_roshan": "Hrithik Roshan face portrait",
    "katrina_kaif": "Katrina Kaif face close up",
    "ranbir_kapoor": "Ranbir Kapoor face portrait",
    "kareena_kapoor": "Kareena Kapoor face close up"
}

def clean_and_save_faces(image_path, save_path):
    try:
        img = Image.open(image_path).convert("RGB")
        pixels = np.asarray(img)

        results = detector.detect_faces(pixels)

        if len(results) == 0:
            return False

        x1, y1, width, height = results[0]["box"]
        x1, y1 = abs(x1), abs(y1)

        face = pixels[y1 : y1 + height, x1 : x1 + width]
        face = Image.fromarray(face).resize((160, 160))

        face.save(save_path)
        return True

    except Exception:
        return False


for name, query in celebrities.items():
    print(f"\nDownloading: {name}")

    raw_dir = f"temp/{name}"
    final_dir = f"dataset/{name}"

    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(final_dir, exist_ok=True)

    # Google crawler can break due to frequent markup/anti-bot changes.
    # Try Google first, then fallback to Bing.
    crawlers = [
        ("Google", GoogleImageCrawler(storage={"root_dir": raw_dir})),
        ("Bing", BingImageCrawler(storage={"root_dir": raw_dir})),
    ]
    for source_name, crawler in crawlers:
        try:
            crawler.crawl(keyword=query, max_num=15)
        except Exception as exc:
            print(f"{source_name} crawl failed for {name}: {exc}")

        if os.listdir(raw_dir):
            print(f"Downloaded raw images using {source_name} for {name}")
            break

    count = 0
    for file in os.listdir(raw_dir):
        if count >= 5:
            break

        raw_path = os.path.join(raw_dir, file)
        save_path = os.path.join(final_dir, f"{name}_{count}.jpg")

        if clean_and_save_faces(raw_path, save_path):
            count += 1

    print(f"Saved {count} clean images for {name}")

print("\n✅ Dataset ready in /dataset folder!")