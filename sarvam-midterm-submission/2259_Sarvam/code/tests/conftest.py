import os

# Tests must never read or append to the real LLM response archive.
os.environ["LLM_ARCHIVE"] = "off"
