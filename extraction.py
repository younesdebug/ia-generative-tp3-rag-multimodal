"""Découpage du texte et extraction des images à partir du PDF fourni."""
import hashlib
import re
from pathlib import Path

import pymupdf


def extract(pdf: Path, destination: Path):
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    with pymupdf.open(pdf) as doc:
        for page_number, page in enumerate(doc, 1):
            words = re.findall(r'\S+', page.get_text(sort=True))
            for start in range(0, len(words), 28):
                text = ' '.join(words[start:start + 36])
                records.append(dict(kind='text', page=page_number, content=text))
                if start + 36 >= len(words):
                    break
            for i, info in enumerate(page.get_images(full=True), 1):
                xref = info[0]
                image = doc.extract_image(xref)
                name = f'page-{page_number:02}-figure-{i}.{image["ext"]}'
                (destination / name).write_bytes(image['image'])
                records.append(dict(kind='image', page=page_number, content=name))
    for i, rec in enumerate(records):
        rec.update(id=f'{digest[:12]}-{i:04}', document=digest)
    return records
