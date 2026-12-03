import os
import sys
import json
from pathlib import Path
from typing import Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from langchain_community.embeddings import JinaEmbeddings
from backend.database import conn
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
load_dotenv()

embedder = JinaEmbeddings(
    jina_api_key=os.getenv("JINA_API_KEY"),
    model_name="jina-embeddings-v5-omni-nano"
)


class MemoryComparison(BaseModel):
    classification: Literal["DUPLICATE", "UPDATE", "NEW", "UNCERTAIN"]
    existing_memory_id: Optional[str] = Field(
        default=None,
        description="ID of the existing memory to update, when classification is UPDATE.",
    )

def create_long_term_memory_table():

    # Enable pgvector extension
    conn.execute("""
        CREATE EXTENSION IF NOT EXISTS vector;
    """)

    conn.commit()

    # Register vector with existing connection
    register_vector(conn)

    # Create table only if it doesn't already exist
    conn.execute("""
        CREATE TABLE IF NOT EXISTS long_term_memory (

            memory_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

            student_id TEXT NOT NULL,

            memory_type TEXT NOT NULL,

            memory_text TEXT NOT NULL,

            embedding VECTOR(768) NOT NULL,

            metadata JSONB DEFAULT '{}'::jsonb,

            source_thread_id TEXT,

            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,

            is_active BOOLEAN DEFAULT TRUE

        );
    """)

    conn.commit()

    print("Long-term memory table is ready!")





def save_long_term_memories(extraction, student_id, thread_id, model):

    # Check whether the LLM found useful memories
    if not extraction.is_worth_saving:
        print("No important memories to save.")
        return

    for memory in extraction.memories:

        memory_text = memory.memory_text

        # Step 1: Check for exact duplicates
        existing_memory = conn.execute("""
            SELECT memory_id
            FROM long_term_memory
            WHERE student_id = %s
            AND memory_type = %s
            AND memory_text = %s
            AND is_active = TRUE
        """, (
            student_id,
            memory.memory_type,
            memory_text
        )).fetchone()

        if existing_memory:
            print("Duplicate memory skipped.")
            continue

        # Step 2: Search active memories for this student by semantic similarity.
        embedding = embedder.embed_query(memory_text)
        similar_memories = conn.execute("""
            SELECT memory_id::text AS memory_id, memory_type, memory_text
            FROM long_term_memory
            WHERE student_id = %s
              AND is_active = TRUE
            ORDER BY embedding <=> %s::vector
            LIMIT 5
        """, (student_id, embedding)).fetchall()

        if similar_memories:
            comparison_model = model.with_structured_output(MemoryComparison)
            comparison = comparison_model.invoke([
                SystemMessage(content=(
                    "Compare the newly extracted student memory with the supplied "
                    "existing active memories. Classify it as DUPLICATE when it states "
                    "the same information with different wording; UPDATE when it "
                    "clearly changes or corrects one existing fact; NEW when it adds "
                    "distinct information; or UNCERTAIN when the relationship is "
                    "unclear. Do not infer missing facts. For UPDATE, select the ID "
                    "of the existing memory that should be updated."
                )),
                HumanMessage(content=json.dumps({
                    "new_memory": {
                        "memory_type": memory.memory_type,
                        "memory_text": memory_text,
                        "metadata": memory.metadata or {},
                    },
                    "similar_existing_memories": [
                        {
                            "memory_id": row["memory_id"],
                            "memory_type": row["memory_type"],
                            "memory_text": row["memory_text"],
                        }
                        for row in similar_memories
                    ],
                }, ensure_ascii=False))
            ])

            if comparison.classification in ("DUPLICATE", "UNCERTAIN"):
                print(f"{comparison.classification.title()} memory skipped.")
                continue

            if comparison.classification == "UPDATE":
                matching_ids = {row["memory_id"] for row in similar_memories}
                if comparison.existing_memory_id not in matching_ids:
                    print("Uncertain memory comparison; update skipped.")
                    continue
                conn.execute("""
                    UPDATE long_term_memory
                    SET memory_type = %s,
                        memory_text = %s,
                        embedding = %s,
                        metadata = %s,
                        source_thread_id = %s
                    WHERE memory_id = %s::uuid
                      AND student_id = %s
                      AND is_active = TRUE
                """, (
                    memory.memory_type,
                    memory_text,
                    embedding,
                    Jsonb(memory.metadata or {}),
                    str(thread_id),
                    comparison.existing_memory_id,
                    student_id,
                ))
                print("Existing memory updated.")
                continue

        # Step 3: Insert a new memory and embedding.
        conn.execute("""
            INSERT INTO long_term_memory
            (
                student_id,
                memory_type,
                memory_text,
                embedding,
                metadata,
                source_thread_id
            )
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (
            student_id,
            memory.memory_type,
            memory_text,
            embedding,
            Jsonb(memory.metadata or {}),
            str(thread_id)
        ))

    # Commit all inserted memories
    conn.commit()

    print("Long-term memories saved successfully.")



