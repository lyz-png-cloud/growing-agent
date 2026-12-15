"""Keep standalone maintenance separate from registered research turns."""

TABLE = "m2_conversation_pairs"


def conversation_maintenance_excluded_ids(connection):
    """Ordinary chat has no research turns. Never treat a mixed database as ordinary."""
    registered = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (TABLE,)
    ).fetchone()
    if registered is not None:
        raise ValueError("Research databases are unsupported. Start with a new chat database.")
    return set()
