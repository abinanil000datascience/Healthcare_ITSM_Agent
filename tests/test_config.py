from config import Settings


def test_settings_builds_valid_database_url():
    cfg = Settings(
        postgres_user="test_user",
        postgres_password="test_password",
        postgres_db="test_db",
        postgres_host="localhost",
        postgres_port=5432,
    )
    assert cfg.database_url == (
        "postgresql+psycopg2://test_user:test_password@localhost:5432/test_db"
    )
    assert cfg.embedding_model == "all-MiniLM-L6-v2"