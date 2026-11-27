"""Real web page test: Bandsintown event page screenshot. Counts how many of the expected phrases are read."""
import re
from PIL import Image
import page_ocr
EXPECT = ["Concert", "Save Your Last", "Breath", "With Expellow, Malewicz and more", "Heartline Festival", "Dynamo",
          "Sat, Nov 28, 2026", "Zurich, Switzerland", "3:30 PM", "View all concerts by artist"]
im = Image.open("../data/real/bandsintown/page.jpg").convert("L").crop((0, 100, 480, 530))
im = im.resize((im.width * 3, im.height * 3), Image.LANCZOS)
out = page_ocr.text(page_ocr.run(im))
flat = re.sub(r"[\s,]+", "", out).lower()
hit = [e for e in EXPECT if re.sub(r"[\s,]+", "", e).lower() in flat]
print(f"web page: {len(hit)}/{len(EXPECT)} phrases read exactly")
if __name__ == "__main__":
    print(out)
