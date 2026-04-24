from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
PREVIEW_DIR = ROOT / "presentation" / "preview"
OUT = ROOT / "presentation" / "contact_sheet.png"


def main():
    paths = sorted(PREVIEW_DIR.glob("slide-*.png"))
    thumbs = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        image.thumbnail((360, 205))
        thumbs.append((path, image.copy()))

    cols = 3
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 390, rows * 250), "#0F172A")
    draw = ImageDraw.Draw(sheet)
    for idx, (path, image) in enumerate(thumbs):
        col = idx % cols
        row = idx // cols
        x = col * 390 + 15
        y = row * 250 + 28
        sheet.paste(image, (x, y))
        draw.text((x, y - 20), path.stem.replace("-", " ").upper(), fill="#CBD5E1")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
