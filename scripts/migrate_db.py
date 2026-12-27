"""
ThirdEye Non-Destructive Database Migration Script
==================================================
Safely adds missing columns (e.g., `complaints.suspect_physical_profile`) to
existing MySQL or SQLite databases without modifying or dropping existing records.
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sqlalchemy import inspect, text


def migrate_database(app_instance=None, db_instance=None):
    """Apply safe additive schema migrations on the configured SQLAlchemy database."""
    if app_instance is None or db_instance is None:
        from app import app as default_app, db as default_db
        app_instance = default_app
        db_instance = default_db

    changes = []
    with app_instance.app_context():
        db_instance.create_all()
        inspector = inspect(db_instance.engine)
        if 'complaints' in inspector.get_table_names():
            cols = {c['name'] for c in inspector.get_columns('complaints')}
            if 'suspect_physical_profile' not in cols:
                ddl = "ALTER TABLE complaints ADD COLUMN suspect_physical_profile TEXT NULL"
                db_instance.session.execute(text(ddl))
                db_instance.session.commit()
                changes.append("Added column complaints.suspect_physical_profile")
    return changes


if __name__ == '__main__':
    target_db = os.environ.get('THIRDEYE_DB_NAME', '(default .env DB)')
    applied = migrate_database()
    if applied:
        for item in applied:
            print(f"[MIGRATE] Applied on {target_db}: {item}")
    else:
        print(f"[MIGRATE] Schema already up to date on {target_db}.")
