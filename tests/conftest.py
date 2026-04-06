import os

# Tests run without real upstream services. The unit tests below never
# instantiate the live SDK clients; integration tests (under tests/integration)
# require docker-compose up.
os.environ.setdefault("ANTHROPIC_API_KEY", "test")
os.environ.setdefault("VOYAGE_API_KEY", "test")
