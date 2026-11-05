import io
import hashlib
from PIL import Image

def calculate_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def bytes_to_pil(image_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")
