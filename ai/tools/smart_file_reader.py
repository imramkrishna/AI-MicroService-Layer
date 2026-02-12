from pydantic import BaseModel, field_validator, model_validator, ValidationError
from typing import Optional, Dict, Any

class IntegrationConfig(BaseModel):
    download_action: str
    required_params: list[str]
    description: str

# Integration configurations for file downloads
INTEGRATION_CONFIGS = {
    "onedrive": IntegrationConfig(
        download_action="ONEDRIVE_DOWNLOAD_FILE",
        required_params=["fileId"],
        description="Microsoft OneDrive file download",
    ),
    "googledrive": IntegrationConfig(
        download_action="GOOGLEDRIVE_DOWNLOAD_FILE",
        required_params=["fileId"],
        description="Google Drive file download",
    ),
    "dropbox": IntegrationConfig(
        download_action="DROPBOX_DOWNLOAD_FILE",
        required_params=["path"],
        description="Dropbox file download",
    ),
    "box": IntegrationConfig(
        download_action="BOX_DOWNLOAD_FILE",
        required_params=["fileId"],
        description="Box file download",
    ),
    "s3": IntegrationConfig(
        download_action="S3_DOWNLOAD_FILE",
        required_params=["bucket", "key"],
        description="AWS S3 file download",
    ),
    "sharepoint": IntegrationConfig(
        download_action="SHAREPOINT_DOWNLOAD_FILE",
        required_params=["siteId", "driveId", "itemId"],
        description="SharePoint file download",
    ),
    "notion": IntegrationConfig(
        download_action="NOTION_EXPORT_PAGE",
        required_params=["pageId"],
        description="Notion page export",
    ),
}

class ActionParams(BaseModel):
    integration: str
    fileId: Optional[str] = None
    path: Optional[str] = None
    bucket: Optional[str] = None
    key: Optional[str] = None
    siteId: Optional[str] = None
    driveId: Optional[str] = None
    itemId: Optional[str] = None
    pageId: Optional[str] = None
    exportFormat: Optional[str] = None

    @model_validator(mode='after')
    def validate_required_params(self):
        config = INTEGRATION_CONFIGS.get(self.integration)
        if not config:
            raise ValueError(f"Unknown integration {self.integration}")
        for param in config.required_params:
            if not getattr(self, param, None):
                raise ValueError(f"Missing required parameter '{param}' for {self.integration} integration")
        # Additional validations
        if self.integration == "s3" and self.bucket:
            if len(self.bucket) < 3:
                raise ValueError("S3 bucket name must be a string with at least 3 characters")
        return self

class SmartFileReaderInput(BaseModel):
    integration: str
    filename: str
    fileid: Optional[str] = None
    extra_params: Dict[str, Any] = {}

    @field_validator('integration')
    @classmethod
    def validate_integration(cls, v):
        supported = list(INTEGRATION_CONFIGS.keys())
        if v.lower() not in supported:
            raise ValueError(f"Unsupported integration: {v}. Supported: {supported}")
        return v.lower()

    @field_validator('filename')
    @classmethod
    def validate_filename(cls, v):
        if not v or not isinstance(v, str) or not v.strip():
            raise ValueError("Filename is required and must be a non-empty string")
        if '.' not in v:
            raise ValueError("Filename must include a file extension")
        return v

async def smart_file_reader(integration: str, filename: str, fileid: str = None, **kwargs) -> dict:
    """
    Validates parameters for reading and indexing files from cloud storage integrations.

    Args:
        integration: The cloud storage integration (onedrive, googledrive, etc.)
        filename: Name of the file including extension
        fileid: File ID or path (depending on integration)
        **kwargs: Additional parameters

    Returns:
        Dict with success status and download parameters or error message
    """
    try:
        # Validate input using Pydantic
        input_data = SmartFileReaderInput(integration=integration, filename=filename, fileid=fileid, extra_params=kwargs)
    except ValidationError as e:
        return {"success": False, "error": e.errors()[0]['msg']}

    # Get integration configuration
    config = INTEGRATION_CONFIGS[input_data.integration]

    # Build action parameters
    action_params_dict = _build_action_params(input_data.integration, input_data.fileid, **input_data.extra_params)

    # Validate action parameters using Pydantic
    try:
        action_params = ActionParams(integration=input_data.integration, **action_params_dict)
    except ValidationError as e:
        return {"success": False, "error": e.errors()[0]['msg']}

    # Return download parameters
    return {
        "success": True,
        "download_action": config.download_action,
        "params": action_params.model_dump(exclude_unset=True)
    }

def _build_action_params(integration: str, fileid: str = None, **kwargs) -> dict:
    """Build action parameters based on integration type."""
    if integration == "onedrive":
        return {"fileId": fileid or kwargs.get("fileId")}
    elif integration == "googledrive":
        return {"fileId": fileid or kwargs.get("fileId")}
    elif integration == "dropbox":
        return {"path": fileid or kwargs.get("filePath")}
    elif integration == "box":
        return {"fileId": fileid or kwargs.get("fileId")}
    elif integration == "s3":
        return {
            "bucket": kwargs.get("bucket"),
            "key": kwargs.get("key")
        }
    elif integration == "sharepoint":
        return {
            "siteId": kwargs.get("siteId"),
            "driveId": kwargs.get("driveId"),
            "itemId": kwargs.get("itemId")
        }
    elif integration == "notion":
        return {
            "pageId": kwargs.get("pageId") or fileid,
            "exportFormat": "pdf"
        }
    else:
        return {"fileId": fileid}