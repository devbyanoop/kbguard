"""The starter kbguard.yaml written by `kbguard init`."""

import json

_STORE_BLOCKS = {
    "chroma": """\
  settings:
    path: ./chroma_data          # your Chroma persist directory
""",
    "pgvector": """\
  settings:
    host: localhost
    port: 5432
    user: postgres
    dbname: my_app
    password_env: PGVECTOR_PASSWORD   # name of an env var, not the password
""",
    "qdrant": """\
  settings:
    url: http://localhost:6333
    # api_key_env: QDRANT_API_KEY     # name of an env var, if your instance needs one
  text_field: text               # payload field holding the chunk text
""",
    "pinecone": """\
  settings:
    api_key_env: PINECONE_API_KEY     # name of an env var, not the key
  text_field: text               # metadata field holding the chunk text
""",
}

ADAPTERS = sorted(_STORE_BLOCKS)


def starter_config(adapter: str, collection: str, provider: str | None) -> str:
    if provider is None:
        judge = """\
# Uncomment to find contradicting facts using an LLM
# (pip install "kbguard[litellm,nlp]", then: python -m spacy download en_core_web_sm)
# judge:
#   provider: anthropic          # openai | anthropic | groq | ollama
"""
        contradictions = "false"
    else:
        judge = f"""\
# The API key is read from your environment or ./.env
judge:
  provider: {provider}
  # max_calls: 200               # cap on new LLM calls per scan
"""
        contradictions = "true"

    return f"""\
# kbguard configuration. Check it with: kbguard doctor

store:
  adapter: {adapter}
  collection: {json.dumps(collection)}
{_STORE_BLOCKS[adapter]}
# Which of your metadata fields hold these values. stale_versions and
# contradictions need them to tell documents apart.
metadata_map:
  source: source
  # title: title
  # version: version
  # updated_at: updated_at

checks:
  duplicates: {{enabled: true}}
  stale_versions: {{enabled: true}}
  chunking_damage: {{enabled: true}}
  contradictions: {{enabled: {contradictions}}}
  pii_secrets: {{enabled: true}}   # secrets and personal data; no LLM needed

{judge}"""
