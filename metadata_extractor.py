import json
import importlib
import os
import sys
import re
from collections import Counter
from datetime import date
from html import unescape
from html.parser import HTMLParser
from io import StringIO
import argparse
import csv
import sqlite3
from pathlib import Path

try:
    importlib.import_module("dotenv").load_dotenv()
except ModuleNotFoundError:
    pass

try:
    from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
except ModuleNotFoundError as error:
    raise RuntimeError("pydantic is required to validate extracted metadata") from error

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


class HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        cleaned_data = data.strip()
        if cleaned_data:
            self.parts.append(cleaned_data)

    def get_text(self) -> str:
        return unescape(" ".join(self.parts))


class ExtractedMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    author: str | None = Field(default=None, max_length=200)
    publication_date: date | None = None
    keywords: list[str] = Field(min_length=1, max_length=7)
    document_type: str = Field(min_length=1, max_length=100)

    @field_validator("title", "document_type")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        cleaned_value = value.strip()
        if not cleaned_value:
            raise ValueError("must not be empty")
        return cleaned_value

    @field_validator("author")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned_value = value.strip()
        return cleaned_value or None

    @field_validator("keywords")
    @classmethod
    def normalize_keywords(cls, value: list[str]) -> list[str]:
        cleaned_keywords: list[str] = []
        for keyword in value:
            if not isinstance(keyword, str):
                raise TypeError("keywords must be strings")
            cleaned_keyword = keyword.strip()
            if not cleaned_keyword:
                continue
            if len(cleaned_keyword) > 60:
                raise ValueError("each keyword must be 60 characters or fewer")
            if cleaned_keyword not in cleaned_keywords:
                cleaned_keywords.append(cleaned_keyword)

        if not cleaned_keywords:
            raise ValueError("keywords must contain at least one non-empty item")
        return cleaned_keywords


def extract_text_from_pdf(pdf_path: str) -> str:
    fitz = importlib.import_module("fitz")
    doc = fitz.open(pdf_path)
    text = "\n".join(page.get_text() for page in doc).strip()
    if text:
        return text
    return extract_text_from_scanned_pdf(pdf_path)


def extract_text_from_scanned_pdf(pdf_path: str) -> str:
    try:
        pytesseract = importlib.import_module("pytesseract")
        image_module = importlib.import_module("PIL.Image")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "This PDF looks scanned or image-based. Install pytesseract and Pillow to enable OCR."
        ) from error

    fitz = importlib.import_module("fitz")
    doc = fitz.open(pdf_path)
    page_texts: list[str] = []

    for page in doc:
        pixmap = page.get_pixmap(dpi=220)
        image = image_module.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
        extracted_text = pytesseract.image_to_string(image)
        if extracted_text.strip():
            page_texts.append(extracted_text.strip())

    return "\n".join(page_texts).strip()


def extract_text_from_text_file(text_path: str) -> str:
    return Path(text_path).read_text(encoding="utf-8", errors="ignore").strip()


def extract_text_from_html_file(html_path: str) -> str:
    html_content = Path(html_path).read_text(encoding="utf-8", errors="ignore")
    extractor = HTMLTextExtractor()
    extractor.feed(html_content)
    extractor.close()
    return extractor.get_text().strip()


def get_page_count(source_path: str) -> int:
    source_file = Path(source_path)
    if source_file.suffix.lower() == ".pdf":
        fitz = importlib.import_module("fitz")
        doc = fitz.open(source_path)
        return doc.page_count
    return 1


def resolve_input_path(input_path: str) -> str:
    requested_path = Path(input_path)
    if requested_path.is_file():
        return str(requested_path)

    script_dir = Path(__file__).resolve().parent
    script_relative_path = script_dir / input_path
    if script_relative_path.is_file():
        return str(script_relative_path)

    available_files = sorted(
        path.name
        for path in script_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".html", ".htm"}
    )
    available_list = ", ".join(available_files) or "none"
    raise FileNotFoundError(
        f"Could not find input file '{input_path}'. Available supported files in {script_dir}: {available_list}"
    )


def build_extraction_chain():
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    Groq = importlib.import_module("groq").Groq
    return Groq(api_key=GROQ_API_KEY)


def extract_keywords_locally(text: str, limit: int = 5) -> list[str]:
    stop_words = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "about", "into", "over",
        "under", "after", "before", "between", "during", "within", "without", "there",
        "their", "them", "they", "his", "her", "its", "our", "ours", "who", "what",
        "when", "where", "which", "will", "would", "could", "should", "shall", "can",
        "may", "might", "been", "being", "then", "than", "also", "such", "more",
        "most", "some", "many", "much", "each", "every", "all", "any", "one", "two",
        "three", "first", "second", "third", "book", "chapter", "pages", "page",
    }
    words = re.findall(r"[A-Za-z][A-Za-z\-']+", text.lower())
    filtered_words = [word for word in words if len(word) > 3 and word not in stop_words]
    frequent_words = [word for word, _ in Counter(filtered_words).most_common(limit * 3)]

    keywords: list[str] = []
    for word in frequent_words:
        normalized_word = word.replace("-", " ")
        if normalized_word not in keywords:
            keywords.append(normalized_word)
        if len(keywords) >= limit:
            break
    return keywords


def infer_document_type(source_path: str, text: str) -> str:
    filename = Path(source_path).name.lower()
    lowered_text = text.lower()

    if any(word in filename for word in ("article", "essay", "editorial")):
        return "Article"
    if "report" in filename or "report" in lowered_text:
        return "Report"
    if "budget" in filename or "budget" in lowered_text:
        return "Budget Report"
    if "novel" in filename or "novel" in lowered_text:
        return "Novel"
    if "chapter" in lowered_text or "book" in lowered_text:
        return "Book"
    suffix = Path(source_path).suffix.lower()
    if suffix in {".html", ".htm"}:
        return "Article"
    if suffix == ".txt":
        return "Note"
    return "Article"


def validate_metadata(raw_metadata: dict, text: str, source_path: str) -> ExtractedMetadata:
    normalized_metadata = dict(raw_metadata)
    document_type = normalized_metadata.get("document_type")
    if not isinstance(document_type, str) or not document_type.strip():
        normalized_metadata["document_type"] = infer_document_type(source_path, text)

    try:
        return ExtractedMetadata.model_validate(normalized_metadata)
    except ValidationError as error:
        if normalized_metadata.get("keywords"):
            raise ValueError(f"Metadata validation failed: {error}") from error

        fallback_metadata = dict(normalized_metadata)
        fallback_metadata["keywords"] = extract_keywords_locally(text)
        try:
            return ExtractedMetadata.model_validate(fallback_metadata)
        except ValidationError as fallback_error:
            raise ValueError(f"Metadata validation failed: {fallback_error}") from fallback_error


def extract_document_text(source_path: str) -> str:
    suffix = Path(source_path).suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(source_path)
    if suffix == ".txt":
        return extract_text_from_text_file(source_path)
    if suffix in {".html", ".htm"}:
        return extract_text_from_html_file(source_path)
    raise ValueError(f"Unsupported file type '{suffix}'. Supported types are PDF, TXT, HTML, and HTM.")


def extract_metadata(input_path: str) -> dict:
    source_path = resolve_input_path(input_path)
    text = extract_document_text(source_path)
    client = build_extraction_chain()

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a metadata extraction assistant. Extract structured metadata "
                    "from the document text and return only valid JSON with the keys: "
                    "title, author, keywords, and document_type. "
                    "Return 3 to 7 keywords that describe the main topics, themes, or subject areas "
                    "of the document. Do not return an empty keywords list unless the document has no "
                    "discernible topics. Use null for unknown string fields and an empty list for unknown keywords."
                ),
            },
            {"role": "user", "content": text[:12000]},
        ],
    )

    content = response.choices[0].message.content or "{}"
    metadata = validate_metadata(json.loads(content), text, source_path)
    return {
        "title": metadata.title,
        "author": metadata.author,
        "keywords": metadata.keywords,
        "document_type": metadata.document_type,
        "number_of_pages": get_page_count(source_path),
    }


def extract_metadata_dataset(pdf_paths: list[str]) -> list[dict]:
    return [extract_metadata(pdf_path) for pdf_path in pdf_paths]


def metadata_to_json(metadata: dict) -> str:
    return json.dumps(metadata, ensure_ascii=False, indent=2)


def metadata_dataset_to_json(metadata_records: list[dict]) -> str:
    return json.dumps(metadata_records, ensure_ascii=False, indent=2)


def metadata_to_csv(metadata: dict) -> str:
    output = StringIO()
    fieldnames = ["title", "author", "keywords", "document_type", "number_of_pages"]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    csv_row = dict(metadata)
    csv_row["keywords"] = "; ".join(metadata.get("keywords", []))
    writer.writerow(csv_row)
    return output.getvalue()


def metadata_dataset_to_csv(metadata_records: list[dict]) -> str:
    output = StringIO()
    fieldnames = ["title", "author", "keywords", "document_type", "number_of_pages"]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for metadata in metadata_records:
        csv_row = dict(metadata)
        csv_row["keywords"] = "; ".join(metadata.get("keywords", []))
        writer.writerow(csv_row)
    return output.getvalue()


def export_metadata_to_sqlite(metadata: dict, database_path: str, table_name: str = "document_metadata") -> None:
    connection = sqlite3.connect(database_path)
    try:
        connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {table_name} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                author TEXT,
                keywords TEXT NOT NULL,
                document_type TEXT NOT NULL,
                number_of_pages INTEGER NOT NULL
            )
            """
        )
        connection.execute(
            f"""
            INSERT INTO {table_name} (title, author, keywords, document_type, number_of_pages)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                metadata["title"],
                metadata.get("author"),
                json.dumps(metadata.get("keywords", []), ensure_ascii=False),
                metadata["document_type"],
                metadata["number_of_pages"],
            ),
        )
        connection.commit()
    finally:
        connection.close()


def export_metadata_dataset_to_sqlite(metadata_records: list[dict], database_path: str, table_name: str = "document_metadata") -> None:
    connection = sqlite3.connect(database_path)
    try:
        connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {table_name} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                author TEXT,
                keywords TEXT NOT NULL,
                document_type TEXT NOT NULL,
                number_of_pages INTEGER NOT NULL
            )
            """
        )
        connection.executemany(
            f"""
            INSERT INTO {table_name} (title, author, keywords, document_type, number_of_pages)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    metadata["title"],
                    metadata.get("author"),
                    json.dumps(metadata.get("keywords", []), ensure_ascii=False),
                    metadata["document_type"],
                    metadata["number_of_pages"],
                )
                for metadata in metadata_records
            ],
        )
        connection.commit()
    finally:
        connection.close()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract structured metadata from PDF, text, and HTML files.")
    parser.add_argument(
        "pdf_paths",
        nargs="*",
        default=["Pride and Prejudice.pdf"],
        help="One or more PDF, text, HTML, or HTM file paths to process into a structured dataset.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "csv", "sqlite"),
        default="json",
        help="Output format for the structured dataset.",
    )
    parser.add_argument(
        "--output",
        help="Output file path for JSON or CSV exports. If omitted, output is printed to stdout.",
    )
    parser.add_argument(
        "--database",
        help="SQLite database path for direct inserts when --format sqlite is selected.",
    )
    return parser


if __name__ == "__main__":
    arguments = build_argument_parser().parse_args()
    records = extract_metadata_dataset(arguments.pdf_paths)
    is_single_record = len(records) == 1

    if arguments.format == "json":
        serialized_output = metadata_to_json(records[0]) if is_single_record else metadata_dataset_to_json(records)
        if arguments.output:
            with open(arguments.output, "w", encoding="utf-8") as output_file:
                output_file.write(serialized_output)
        else:
            print(serialized_output)
    elif arguments.format == "csv":
        serialized_output = metadata_to_csv(records[0]) if is_single_record else metadata_dataset_to_csv(records)
        if arguments.output:
            with open(arguments.output, "w", encoding="utf-8", newline="") as output_file:
                output_file.write(serialized_output)
        else:
            print(serialized_output, end="")
    else:
        if not arguments.database:
            raise SystemExit("--database is required when --format sqlite is selected")
        if is_single_record:
            export_metadata_to_sqlite(records[0], arguments.database)
        else:
            export_metadata_dataset_to_sqlite(records, arguments.database)
        print(f"Inserted {len(records)} metadata record(s) into {arguments.database}")