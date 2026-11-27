"""Held-out check: new text, rendered in fonts at 300 DPI size, never looked at while adjusting the drawings."""
import re, textwrap
from PIL import Image, ImageDraw, ImageFont
import ocr
from eval_pages import lev
S = "/System/Library/Fonts/Supplemental/"
TEXT = ("The museum opened its new east wing on 14 March after 26 months of building work. Visitor numbers "
        "rose to 3,480 per day, well above the 2,950 expected. Tickets cost 12.50 for adults; children under "
        "7 enter free. Jazz evenings run every Friday from 6 to 9 pm (booking advised). Zoe Quinn, the "
        "director, said: 'We are thrilled - the response has exceeded every forecast!' Is a second "
        "extension likely? Perhaps by 2031, if funding of roughly 85% is secured.")
import sys
FRESH = [("Palatino", "/System/Library/Fonts/Palatino.ttc"), ("Baskerville", S + "Baskerville.ttc"),
         ("Charter", S + "Charter.ttc"), ("American Typewriter", S + "AmericanTypewriter.ttc"),
         ("Avenir", "/System/Library/Fonts/Avenir.ttc"), ("Geneva", "/System/Library/Fonts/Geneva.ttf"),
         ("Gill Sans", S + "GillSans.ttc")]
F = "/System/Library/Fonts/"
HAND = [("Chalkboard", S + "Chalkboard.ttc"), ("Comic Sans MS", S + "Comic Sans MS.ttf"), ("Noteworthy", F + "Noteworthy.ttc")]
HAND_FRESH = [("Bradley Hand", S + "Bradley Hand Bold.ttf"), ("Marker Felt", F + "MarkerFelt.ttc"),
              ("Chalkduster", S + "Chalkduster.ttf"), ("Snell Roundhand (cursive)", S + "SnellRoundhand.ttc"),
              ("Apple Chancery (semi-cursive)", S + "Apple Chancery.ttf")]
FIRST = [("Arial", S + "Arial.ttf"), ("Verdana", S + "Verdana.ttf"), ("Tahoma", S + "Tahoma.ttf"),
                   ("Times New Roman", S + "Times New Roman.ttf"), ("Georgia", S + "Georgia.ttf"),
                   ("Courier New", S + "Courier New.ttf")]
ITALIC = [("Arial Italic", S + "Arial Italic.ttf"), ("Georgia Italic", S + "Georgia Italic.ttf")]
SETS = {"--italic": ITALIC, "--fresh": FRESH, "--hand": HAND, "--hand-fresh": HAND_FRESH}
for name, path in next((v for k, v in SETS.items() if k in sys.argv), FIRST):
    font = ImageFont.truetype(path, 46)
    lines = textwrap.wrap(TEXT, 70)
    im = Image.new("L", (2400, 80 + 70 * len(lines)), 255); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines): d.text((60, 40 + 70 * i), l, font=font, fill=0)
    out = re.sub(r"\s+", " ", " ".join(ocr.read_page(im)))
    e = lev(TEXT, out)
    print(f"{name:30s} CER {100 * e / len(TEXT):5.1f}%   {out[:95]}")
