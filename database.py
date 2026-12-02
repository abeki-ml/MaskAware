
import sqlite3
import numpy as np
import os

DB_NAME = "data/maskaware.db"


def create_table():
    os.makedirs("data", exist_ok=True)

    conn = sqlite3.connect(DB_NAME)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            embedding BLOB NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def register_user(name, embedding):
    conn = sqlite3.connect(DB_NAME)

    conn.execute(
        "INSERT INTO users (name, embedding) VALUES (?, ?)",
        (name, embedding.astype(np.float32).tobytes())
    )

    conn.commit()
    conn.close()


def get_users():
    conn = sqlite3.connect(DB_NAME)

    rows = conn.execute(
        "SELECT id, name, embedding FROM users"
    ).fetchall()

    conn.close()

    users = []

    for user_id, name, embedding in rows:
        vector = np.frombuffer(embedding, dtype=np.float32)

        users.append({
            "id": user_id,
            "name": name,
            "embedding": vector
        })

    return users
