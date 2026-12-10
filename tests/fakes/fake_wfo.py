"""A tiny World Flora Online database with the real schema (VoucherVisionGO's
WFO_uber/build_wfo_db.py), and the xz-packed bytes a fake server can hand out."""

from __future__ import annotations

import json
import lzma
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE taxa (
    taxon_id TEXT PRIMARY KEY, scientific_name TEXT NOT NULL, scientific_name_authorship TEXT,
    full_name_plain TEXT NOT NULL, taxon_rank TEXT, family TEXT, genus TEXT, specific_epithet TEXT,
    taxonomic_status TEXT, accepted_name_usage_id TEXT, parent_name_usage_id TEXT, deprecated TEXT
);
CREATE TABLE hierarchy (
    taxon_id TEXT PRIMARY KEY, scientific_name TEXT NOT NULL, taxon_rank TEXT NOT NULL, parent_name_usage_id TEXT
);
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX idx_full_name ON taxa(full_name_plain COLLATE NOCASE);
CREATE INDEX idx_scientific_name ON taxa(scientific_name COLLATE NOCASE);
CREATE INDEX idx_genus_epithet ON taxa(genus COLLATE NOCASE, specific_epithet COLLATE NOCASE);
CREATE VIRTUAL TABLE taxa_fts USING fts5(
    full_name_plain, content='taxa', content_rowid='rowid', tokenize='trigram');
"""

# (taxon_id, scientific_name, authorship, rank, family, genus, epithet, status)
TAXA = [
    ("wfo-1", "Galax aphylla", "L.", "species", "Diapensiaceae", "Galax", "aphylla", "Synonym"),
    ("wfo-2", "Galax urceolata", "(Poir.) Brummitt", "species", "Diapensiaceae", "Galax", "urceolata", "Accepted"),
    ("wfo-3", "Quercus alba", "L.", "species", "Fagaceae", "Quercus", "alba", "Accepted"),
    ("wfo-4", "Quercus rubra", "L.", "species", "Fagaceae", "Quercus", "rubra", "Accepted"),
    ("wfo-5", "Quercus", "L.", "genus", "Fagaceae", "Quercus", "", "Accepted"),
]
HIERARCHY_CACHE = {
    "Diapensiaceae": "Plantae|Angiosperms||Ericales|Diapensiaceae",
    "Fagaceae": "Plantae|Angiosperms||Fagales|Fagaceae",
}


def build(path: Path) -> Path:
    path = Path(path)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executemany(
        "INSERT INTO taxa VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        [(tid, name, auth, f"{name} {auth}".strip(), rank, family, genus, epithet, status, "", "", "")
         for tid, name, auth, rank, family, genus, epithet, status in TAXA])
    conn.execute("INSERT INTO taxa_fts(taxa_fts) VALUES('rebuild')")
    conn.execute("INSERT INTO metadata VALUES ('hierarchy_cache', ?)", (json.dumps(HIERARCHY_CACHE),))
    conn.commit()
    conn.execute("VACUUM")
    conn.close()
    return path


def packed(tmp_path: Path) -> tuple[bytes, bytes]:
    """(the database bytes, the same bytes packed with xz)."""
    data = build(Path(tmp_path) / "fake_wfo_source.db").read_bytes()
    return data, lzma.compress(data)
