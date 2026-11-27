import argparse
import base64
from html.parser import HTMLParser
from pathlib import Path


class ImageExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "img":
            return
        attr_map = dict(attrs)
        src = attr_map.get("src", "")
        alt = attr_map.get("alt", "")
        if src.startswith("data:image/") and ";base64," in src:
            header, payload = src.split(";base64,", 1)
            ext = header.split("/", 1)[1].split("+", 1)[0].lower()
            if ext == "jpeg":
                ext = "jpg"
            self.images.append((ext, alt, payload))


def main():
    parser = argparse.ArgumentParser(description="Extract embedded base64 images from an HTML notebook.")
    parser.add_argument("html_file", type=Path, help="Path to teammate HTML file")
    parser.add_argument("--out", type=Path, default=Path("reddit_plots"))
    args = parser.parse_args()

    parser_obj = ImageExtractor()
    parser_obj.feed(args.html_file.read_text(encoding="utf-8"))

    args.out.mkdir(parents=True, exist_ok=True)
    for idx, (ext, alt, payload) in enumerate(parser_obj.images, start=1):
        out_path = args.out / f"reddit_img_{idx:02d}.{ext}"
        out_path.write_bytes(base64.b64decode(payload))
        print(f"[{idx:02d}] saved -> {out_path} | alt={alt!r}")


if __name__ == "__main__":
    main()