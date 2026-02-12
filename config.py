from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra='ignore')
    debug: bool = Field(default=False)

    # AI Models
    google_api_key: str
    mistral_api_key: str
    ai_model: str = Field(default="gemini")  # gemini or mistral

    # Specific Model Names
    gemini_embedding_model: str = Field(default="gemini-embedding-001")
    gemini_flash_lite_model: str = Field(default="gemini-2.0-flash-lite")
    gemini_flash_model: str = Field(default="gemini-2.0-flash")
    gemini_flash_lite_25_model: str = Field(default="gemini-2.5-flash-lite")
    mistral_embedding_model: str = Field(default="mistral-embed")
    mistral_large_model: str = Field(default="mistral-large-latest")

    # External APIs
    composio_api_key: str
    composio_mcp_url: str = Field(default="https://api.composio.com/mcp")
    supermemory_api_key: str
    firecrawl_api_key: str

    # Database
    database_url: str

    # Embeddings
    embedding_dimension: int = Field(default=768)

    # R2 Storage
    r2_account_id: str
    r2_access_key_id: str
    r2_secret_access_key: str
    r2_bucket: str
    s3_url: str


config = Config()

# Backward compatibility: assign to uppercase variables
GOOGLE_API_KEY = config.google_api_key
MISTRAL_API_KEY = config.mistral_api_key
AI_MODEL = config.ai_model
COMPOSIO_API_KEY = config.composio_api_key
COMPOSIO_MCP_URL = config.composio_mcp_url
SUPERMEMORY_API_KEY = config.supermemory_api_key
FIRECRAWL_API_KEY = config.firecrawl_api_key
DATABASE_URL = config.database_url
EMBEDDING_DIMENSION = config.embedding_dimension

# Specific Model Names
GEMINI_EMBEDDING_MODEL = config.gemini_embedding_model
GEMINI_FLASH_LITE_MODEL = config.gemini_flash_lite_model
GEMINI_FLASH_MODEL = config.gemini_flash_model
GEMINI_FLASH_LITE_25_MODEL = config.gemini_flash_lite_25_model
MISTRAL_EMBEDDING_MODEL = config.mistral_embedding_model
MISTRAL_LARGE_MODEL = config.mistral_large_model

# R2 Storage
R2_ACCOUNT_ID = config.r2_account_id
R2_ACCESS_KEY_ID = config.r2_access_key_id
R2_SECRET_ACCESS_KEY = config.r2_secret_access_key
R2_BUCKET = config.r2_bucket
S3_URL = config.s3_url

