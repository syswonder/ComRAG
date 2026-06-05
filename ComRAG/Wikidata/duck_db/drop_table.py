import argparse
import re
import sys

import duckdb

try:
    from config import db_path as default_db_path
except Exception:
    default_db_path = "wikidata.duckdb"


IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_table_name(table_name: str) -> str:
    name = str(table_name or "").strip()
    if not name:
        raise ValueError("Table name cannot be empty.")
    if not IDENTIFIER_RE.match(name):
        raise ValueError(
            "Invalid table name. Only letters, numbers, and underscore are allowed, "
            "and it must not start with a number."
        )
    return name


def table_exists(conn: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    rows = conn.execute("SHOW TABLES").fetchall()
    existing = {row[0] for row in rows}
    return table_name in existing


def drop_table(db_path: str, table_name: str, if_exists: bool, dry_run: bool) -> int:
    safe_table_name = validate_table_name(table_name)
    sql = f"DROP TABLE {'IF EXISTS ' if if_exists else ''}\"{safe_table_name}\""

    if dry_run:
        print(f"[DRY RUN] DB: {db_path}")
        print(f"[DRY RUN] SQL: {sql}")
        return 0

    conn = duckdb.connect(db_path)
    try:
        if not if_exists and not table_exists(conn, safe_table_name):
            print(f"Table '{safe_table_name}' does not exist in {db_path}.")
            return 2

        conn.execute(sql)
        print(f"Dropped table '{safe_table_name}' from {db_path}.")
        return 0
    finally:
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Drop a specified table from a DuckDB database.")
    parser.add_argument("--db", default=default_db_path, help="Path to DuckDB file.")
    parser.add_argument("--table", required=True, help="Table name to drop.")
    parser.add_argument(
        "--if-exists",
        action="store_true",
        help="Use DROP TABLE IF EXISTS (no error if table does not exist).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print SQL only, do not execute.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        return drop_table(
            db_path=args.db,
            table_name=args.table,
            if_exists=args.if_exists,
            dry_run=args.dry_run,
        )
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    except duckdb.Error as exc:
        print(f"DuckDB error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
