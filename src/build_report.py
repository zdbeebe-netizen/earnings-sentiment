"""Step 4: build the self-contained results page (report/index.html) from results.json.

The narrative text lives in report/note.json so it can be edited without touching code.
"""
import json

from config import DATA, LLM_MODEL, ROOT


def main():
    results = json.loads((DATA / "results.json").read_text())
    note = json.loads((ROOT / "report" / "note.json").read_text())
    note.setdefault("model", LLM_MODEL)
    html = (ROOT / "report" / "template.html").read_text()
    html = html.replace("/*DATA*/null/*END*/", json.dumps(results, default=float))
    html = html.replace("/*NOTE*/null/*END*/", json.dumps(note))
    # Content-only version (for hosts that add their own page skeleton).
    (ROOT / "report" / "body.html").write_text(html, encoding="utf-8")
    # Standalone page: open locally or host on GitHub Pages.
    full = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            '</head>\n<body>\n' + html + '\n</body>\n</html>\n')
    out = ROOT / "report" / "index.html"
    out.write_text(full, encoding="utf-8")
    print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
