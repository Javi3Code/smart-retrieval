import sqlite3
import os
from typing import Any, Dict, List, Optional

class EngramSource:
    """
    Read-only access to the Engram SQLite database.
    """

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            self.db_path = os.path.expanduser("~/.engram/engram.db")
        else:
            self.db_path = os.path.expanduser(db_path)
        
        self._conn: Optional[sqlite3.Connection] = None

    def is_available(self) -> bool:
        """
        Checks if the database is accessible and has the expected schema.
        Must never raise.
        """
        if not os.path.exists(self.db_path):
            return False
        
        try:
            # Try to open in read-only mode
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            cursor = conn.cursor()
            # Check if 'observations' table exists
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='observations';")
            if not cursor.fetchone():
                return False
            conn.close()
            return True
        except Exception:
            return False

    def _get_connection(self) -> Optional[sqlite3.Connection]:
        """Internal helper to get a read-only connection."""
        if self._conn is not None:
            return self._conn
        
        try:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            # Set row_factory to access columns by name
            conn.row_factory = lambda cursor, row: {
                col[0]: row[idx] for idx, col in enumerate(cursor.description)
            }
            self._conn = conn
            return self._conn
        except Exception:
            return None

    def candidates(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Returns a list of candidate observations matching the query.
        Uses a simple SQL LIKE for now (keyword search).
        """
        conn = self._get_connection()
        if conn is None:
            return []

        try:
            cursor = conn.cursor()
            # We search in title and content.
            # Note: Using LIKE '%query%' is a simple fallback.
            # In a real system we'd use FTS.
            sql = """
                SELECT id, title, content 
                FROM observations 
                WHERE deleted_at IS NULL 
                  AND (title LIKE ? OR content LIKE ?)
                ORDER BY created_at DESC
                LIMIT ?
            """
            search_term = f"%{query}%"
            cursor.execute(sql, (search_term, search_term, top_k))
            return cursor.fetchall()
        except Exception:
            return []

    def __del__(self):
        if self._conn:
            self._conn.close()
