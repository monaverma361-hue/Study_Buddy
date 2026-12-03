

import os
from psycopg import connect
from psycopg.rows import dict_row
import os


from dotenv import load_dotenv

load_dotenv()

DB_URI = os.getenv("DATABASE_URL")

conn = connect(

    DB_URI,

    autocommit=True,

    prepare_threshold=0,

    row_factory=dict_row

)

# --------------------------------
# Create Long-Term Memory Table
# --------------------------------



def save_thread_metadata(thread_id, title):
    query = """
        INSERT INTO thread_metadata
        (thread_id, title, updated_at)
        VALUES (%s, %s, CURRENT_TIMESTAMP)
        ON CONFLICT (thread_id) DO UPDATE
        SET updated_at = CURRENT_TIMESTAMP
    """

    with conn.cursor() as cur:
        cur.execute(query, (str(thread_id), title))


def retrieve_all_threads():
    query = """
        SELECT thread_id, title, updated_at
        FROM thread_metadata
        ORDER BY updated_at DESC
    """

    with conn.cursor() as cur:
        cur.execute(query)
        return cur.fetchall()


def cleanup_old_threads(active_thread_id, checkpointer, keep=10):
    """Keep the active thread and the most recently active remaining threads."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT thread_id FROM thread_metadata ORDER BY updated_at DESC, thread_id DESC"
        )
        thread_ids = [str(row["thread_id"]) for row in cur.fetchall()]

    active_thread_id = str(active_thread_id)
    retained_ids = [thread_id for thread_id in thread_ids if thread_id != active_thread_id]
    retained_ids = retained_ids[: max(keep - 1, 0)]
    retained_ids.append(active_thread_id)
    retained_ids = set(retained_ids)

    for thread_id in thread_ids:
        if thread_id not in retained_ids:
            checkpointer.delete_thread(thread_id)
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM thread_metadata WHERE thread_id = %s",
                    (thread_id,),
                )

    return retrieve_all_threads()
