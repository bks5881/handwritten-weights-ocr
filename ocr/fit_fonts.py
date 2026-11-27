"""Which fonts are used to compute the weights. Every font used in any test is excluded."""
import glob, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEST_FONTS = ["arial", "verdana", "tahoma", "geneva", "avenir", "georgia", "times new roman", "courier", "chalkboard",
              "helvetica", "palatino", "baskerville", "charter", "americantypewriter", "gillsans", "gill sans",
              "bradley", "markerfelt", "chalkduster", "snell", "apple chancery", "comic sans", "noteworthy", "trebuchet"]
SKIP = ["savoye", "brush script", "herculanum", "luminari", "academy engraved", "aqua kana", "symbol", "dingbat", "wingding", "webding", "braille", "lastresort", "emoji", "keyboard", "ornament",
        "bodoni ornaments", "stix", "math", "notosans", "noto sans", "notoserif", "apple color", "hiragino", "pingfang",
        "songti", "heiti", "kohinoor", "sukhumvit", "thonburi", "geeza", "arabic", "hebrew", "devanagari", "bangla",
        "tamil", "telugu", "gujarati", "gurmukhi", "kannada", "malayalam", "oriya", "sinhala", "myanmar", "khmer", "lao",
        "mishafi", "nadeem", "farah", "baghdad", "kufi", "diwan", "sana", "waseem", "raanana", "corsiva hebrew",
        "apple sd", "applemyungjo", "applegothic", "gothic", "mincho", "kai", "yuanti", "lantinghei", "libian", "weibei",
        "xingkai", "baoli", "hannotate", "hanzipen", "wawati", "yuppy", "zapfino", "party", "trattatello", "papyrus",
        "bodoni 72 smallcaps", "copperplate", "phosphate", "silom", "krungthep", "ayuthaya", "sathu", "plantagenet",
        "euphemia", "galvji", "mshtakan", "kefa", "inaimathi", "itf", "shree", "kokonor", "nanum", "tsukushi", "osaka",
        "toppan", "klee", "beirut", "damascus", "al ", "albayan", "altarikh", "muna", "newpeninim", "arial hebrew"]


def font_faces():
    files = sorted(set(glob.glob("/System/Library/Fonts/*.tt[fc]") + glob.glob("/System/Library/Fonts/*.otf")
                       + glob.glob("/System/Library/Fonts/Supplemental/*.tt[fc]") + glob.glob("/System/Library/Fonts/Supplemental/*.otf")
                       + glob.glob("/Library/Fonts/*.tt[fc]") + glob.glob("/Library/Fonts/*.otf")))
    out = []
    for f in files:
        name = os.path.basename(f).lower()
        if any(t in name for t in TEST_FONTS) or any(t in name for t in SKIP): continue
        for idx in range(8):
            try: font = ImageFont.truetype(f, 40, index=idx)
            except Exception: break
            fam = " ".join(font.getname()).lower()
            if any(t in fam for t in TEST_FONTS) or any(t in fam for t in SKIP): continue
            masks = []
            for ch in "ABagb18":                       # must have real, distinct Latin glyphs
                im = Image.new("L", (80, 80), 0); ImageDraw.Draw(im).text((20, 60), ch, font=font, fill=255, anchor="ls")
                masks.append(np.asarray(im) > 128)
            if min(m.sum() for m in masks) < 30 or (masks[0] == masks[1]).all() or (masks[2] == masks[3]).all(): continue
            out.append((f, idx, " ".join(font.getname())))
            if not f.endswith("c"): break
    return out


if __name__ == "__main__":
    faces = font_faces()
    fams = sorted({n.rsplit(" ", 1)[0] for _, _, n in faces})
    print(len(faces), "faces from", len({f for f, _, _ in faces}), "files")
    print(", ".join(sorted({n for _, _, n in faces}))[:1800])
