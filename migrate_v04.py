"""Local-only v0.4 migration and content-free preservation report.

No .env, model client, or conversation body is printed or written to the report.
"""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from conversation_store import ConversationStore
from growth_store import GrowthStore
from memory_store import MemoryStore


def table_snapshot(path, table_names=None):
    with closing(sqlite3.connect(path)) as connection:
        names = table_names or [row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        result = {}
        for name in names:
            escaped = '"' + name.replace('"', '""') + '"'
            rows = connection.execute(f"SELECT * FROM {escaped}").fetchall()
            # Stable row order even for WITHOUT ROWID and FTS shadow tables.
            encoded = sorted(json.dumps(row, ensure_ascii=False, separators=(",", ":"),
                                         default=lambda value: {"bytes_hex": value.hex()}) for row in rows)
            digest = hashlib.sha256("\n".join(encoded).encode("utf-8")).hexdigest()
            result[name] = {"rows": len(rows), "sha256": digest}
        return result


def migrate(path):
    path = Path(path).resolve()
    existed = path.is_file()
    before = table_snapshot(path) if existed else {}
    with ConversationStore(path), MemoryStore(path) as memory, GrowthStore(path) as growth:
        after = table_snapshot(path, list(before)) if before else {}
        preserved = before == after
        backup = str(growth.backup_path) if growth.backup_path else None
        backup_preserved = table_snapshot(growth.backup_path, list(before)) == before if growth.backup_path and before else None
        with closing(sqlite3.connect(path)) as connection:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            foreign_errors = len(connection.execute("PRAGMA foreign_key_check").fetchall())
            versions = {"memory": connection.execute("SELECT MAX(version) FROM memory_schema_migrations").fetchone()[0],
                        "growth": connection.execute("SELECT MAX(version) FROM growth_schema_migrations").fetchone()[0]}
            growth_tables = [row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND (name LIKE 'growth_%' OR name LIKE 'self_model_%') ORDER BY name")]
            growth_counts = {name: connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0] for name in growth_tables}
        report = {"database": str(path), "existing_tables_preserved": preserved,
                  "before": before, "after": after, "migration_backup": backup,
                  "backup_existing_tables_preserved": backup_preserved,
                  "memory_migration_backup": str(memory.backup_path) if memory.backup_path else None,
                  "schema_versions": versions, "integrity_check": integrity,
                  "foreign_key_errors": foreign_errors, "growth_table_rows": growth_counts,
                  "api_called": False, "env_read": False}
    if not preserved or integrity != "ok" or foreign_errors:
        raise ValueError("迁移一致性验证失败；请保留备份并检查。")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(__file__).resolve().parent / "data" / "agent.db")
    parser.add_argument("--report", type=Path)
    options = parser.parse_args(argv)
    try:
        report = migrate(options.db)
    except Exception as error:
        print(f"[迁移失败: {type(error).__name__}；未回显数据库内容或第三方信息]")
        return 1
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if options.report:
        options.report.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
