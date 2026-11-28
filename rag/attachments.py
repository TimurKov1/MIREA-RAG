import csv
import json
import logging
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "data"
MANIFEST = ROOT / "index" / "attachments.json"
DISPLAY_TITLES = {
    "docs-2021-official-554_20210127-pdf__0295a36c.md": "Порядок взыскания штрафа по договору о целевом обучении — 2021",
    "docs-2024-keynotes-sber-pdf__efd545cf.md": "Образовательный кредит Сбера — презентация",
    "docs-2024-official-programs-prog_motiv_pish-pdf__2da21fce.md": "Программа мотивационного вступительного испытания в ПИШ",
    "docs-2024-priem-proktor_instructions-pdf__51234a6e.md": "Инструкция по прохождению дистанционных вступительных испытаний",
    "images-official-BRW4023439BF58F_0000003214-pdf__eb1edeff.md": "Демоверсия вступительного испытания по аналитической химии — 2024",
    "images-official-BRW4023439BF58F_0000003269-pdf__cc938c1a.md": "Демоверсия вступительного испытания по общей и неорганической химии — 2024",
    "images-official-Obrazets_soglasheniya_2024_-pdf__9653b545.md": "Образец согласия на заселение несовершеннолетнего в общежитие — 2024",
    "images-zayavleniye-Zayavleniye_abituriyenta_aspirantura-2024-pdf__4b7a9545.md": "Заявление о приёме в аспирантуру — 2024",
    "images-zayavleniye-Zayavleniye_abituriyenta_baki-2024-pdf__3a804f3a.md": "Заявление о приёме на первый курс — 2024",
    "images-zayavleniye-Zayavleniye_abituriyenta_magistratura-2024-pdf__9f9efb34.md": "Заявление о приёме в магистратуру — 2024",
    "lk-docs-01K33J0EC52Y93AQVPBWF76YGW__fb6dbe8a.md": "Правила восстановления в университете",
    "lk-docs-01KFFYZ8DRS6VYFNCM1JF5BPDJ__06e38db2.md": "Порядок взыскания штрафа по договору о целевом обучении — 2025",
    "lk-docs-med_doc_priem_new__0e72ad39.md": "Обязательные медосмотры и требования к справкам при поступлении — 2026",
    "lk-docs-partners_orgs__aecc1d84.md": "Организации-партнёры для скидки на обучение в 2026–2027 учебном году",
    "lk-docs-presentation_foreign__527d30d1.md": "Подача заявления через сервис «Поступление в вуз онлайн» для иностранных граждан",
}


def attachment_filename(title, path):
    suffix = path.suffix
    if suffix and title.lower().endswith(suffix.lower()):
        title = title[:-len(suffix)]
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', " ", title)
    stem = " ".join(stem.split()).strip(" .")
    budget = 240 - len(suffix.encode("utf-8"))
    encoded = stem.encode("utf-8")
    if len(encoded) > budget:
        shortened = encoded[:budget].decode("utf-8", errors="ignore")
        if not shortened.endswith(" ") and stem[len(shortened)] != " ":
            shortened = shortened.rpartition(" ")[0] or shortened
        stem = shortened.rstrip(" .")
    return (stem or "Документ") + suffix


def load_attachments():
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logging.warning("Не удалось загрузить каталог вложений", exc_info=True)
        return {}


def source_attachments(sources, attachments, data_root=DATA_ROOT):
    root = data_root.resolve()
    sent = set()
    for number, source in enumerate(sources, 1):
        for chunk_id in source.get("chunk_ids", ()):
            entry = attachments.get(chunk_id.rpartition("#")[0])
            if entry is None or entry["url"] != source["place"]:
                continue
            try:
                path = (root / entry["path"]).resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if path.is_relative_to(root) and path.is_file() and path not in sent:
                sent.add(path)
                filename = entry.get("filename") or attachment_filename(source.get("title", ""), path)
                yield number, path, filename


def document_originals(folder):
    catalog = folder / "attachments.csv"
    if catalog.is_file():
        with catalog.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["status"] == "saved":
                    yield row["document_path"], row["url"], row["original_path"]
        return

    for page in (folder / "pages").rglob("*.md"):
        header = page.read_text(encoding="utf-8").removeprefix("---\n").partition("\n---\n")[0]
        fields = dict(line.split(": ", 1) for line in header.splitlines() if ": " in line)
        if "local_file" in fields:
            yield page.relative_to(folder).as_posix(), json.loads(fields["url"]), json.loads(fields["local_file"])


def build_manifest():
    chunks = json.loads((ROOT / "index" / "api" / "chunks.json").read_text(encoding="utf-8"))
    indexed = {chunk["id"].rpartition("#")[0]: chunk for chunk in chunks}
    attachments = {}
    for section in ("priem", "institutes", "campus"):
        folder = DATA_ROOT / section
        prefix = "" if section == "priem" else f"{section}/"
        for document, url, original in document_originals(folder):
            document_id = f"{prefix}{document}"
            chunk = indexed.get(document_id)
            if not url or chunk is None or chunk["url"] != url:
                continue
            path = (folder / original).resolve()
            if path.is_relative_to(folder / "files") and path.is_file():
                page = Path(document).name
                title = DISPLAY_TITLES.get(page, chunk["title"])
                title = title.replace("Типовая форма договора об оказании платных образовательных услуг", "Типовой договор на платное обучение", 1)
                if page.startswith("lk-docs-bach_sample_2026_"):
                    title = f"Пример вступительного задания {title}"
                    if not title.endswith("2026"):
                        title += " — 2026"
                attachments[document_id] = {
                    "url": url,
                    "path": path.relative_to(DATA_ROOT).as_posix(),
                    "filename": attachment_filename(title, path),
                }
    MANIFEST.write_text(json.dumps(attachments, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"В каталоге оригиналов {len(attachments)} документов")


if __name__ == "__main__":
    build_manifest()
