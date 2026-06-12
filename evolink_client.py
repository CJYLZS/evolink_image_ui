"""EvoLink GPT Image 2 API client."""

from __future__ import annotations

import base64
import io
import time
from typing import Any, Callable

import requests
from PIL import Image

API_BASE = "https://api.evolink.ai"
FILES_API_BASE = "https://files-api.evolink.ai"
MODEL = "gpt-image-2"

# API-supported aspect ratios (width:height), max aspect ≤ 3:1
SUPPORTED_RATIOS: tuple[tuple[str, int, int], ...] = (
    ("1:1", 1, 1),
    ("1:2", 1, 2),
    ("2:1", 2, 1),
    ("1:3", 1, 3),
    ("3:1", 3, 1),
    ("2:3", 2, 3),
    ("3:2", 3, 2),
    ("3:4", 3, 4),
    ("4:3", 4, 3),
    ("4:5", 4, 5),
    ("5:4", 5, 4),
    ("9:16", 9, 16),
    ("16:9", 16, 9),
    ("9:21", 9, 21),
    ("21:9", 21, 9),
)


class EvoLinkError(Exception):
    """Raised when an EvoLink API call fails."""


def _headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _raise_for_error(response: requests.Response) -> None:
    if response.ok:
        return
    try:
        payload = response.json()
        message = payload.get("error", {}).get("message") or payload.get("msg") or response.text
    except ValueError:
        message = response.text
    raise EvoLinkError(f"HTTP {response.status_code}: {message}")


def image_to_data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{encoded}"


def closest_aspect_ratio(width: int, height: int) -> str:
    """Pick the nearest API-supported ratio for the given pixel dimensions."""
    if width <= 0 or height <= 0:
        return "1:1"
    target = width / height
    best_label = "1:1"
    best_diff = float("inf")
    for label, w, h in SUPPORTED_RATIOS:
        diff = abs(target - w / h)
        if diff < best_diff:
            best_diff = diff
            best_label = label
    return best_label


def resolve_size(size: str, image: Image.Image) -> str:
    """Map ``auto`` to the closest supported ratio matching the input image."""
    if size != "auto":
        return size
    return closest_aspect_ratio(image.width, image.height)


def upload_image(api_key: str, image: Image.Image, file_name: str = "input.png") -> str:
    """Upload a PIL image and return its public file_url."""
    response = requests.post(
        f"{FILES_API_BASE}/api/v1/files/upload/base64",
        headers=_headers(api_key),
        json={
            "base64_data": image_to_data_url(image),
            "file_name": file_name,
            "upload_path": "gpt-image-edit",
        },
        timeout=120,
    )
    _raise_for_error(response)
    payload = response.json()
    if not payload.get("success"):
        raise EvoLinkError(payload.get("msg", "Image upload failed"))
    file_url = payload.get("data", {}).get("file_url")
    if not file_url:
        raise EvoLinkError("Upload succeeded but no file_url returned")
    return file_url


def create_image_edit_task(
    api_key: str,
    prompt: str,
    image_url: str,
    *,
    mask_url: str | None = None,
    size: str = "auto",
    resolution: str = "1K",
    quality: str = "medium",
) -> str:
    """Create an image edit task and return task_id."""
    body: dict[str, Any] = {
        "model": MODEL,
        "prompt": prompt,
        "image_urls": [image_url],
        "size": size,
        "resolution": resolution,
        "quality": quality,
        "n": 1,
    }
    if mask_url:
        body["mask_url"] = mask_url

    response = requests.post(
        f"{API_BASE}/v1/images/generations",
        headers=_headers(api_key),
        json=body,
        timeout=60,
    )
    _raise_for_error(response)
    payload = response.json()
    task_id = payload.get("id")
    if not task_id:
        raise EvoLinkError("Task created but no task id returned")
    return task_id


def wait_for_task(
    api_key: str,
    task_id: str,
    *,
    poll_interval: float = 2.0,
    timeout: float = 300.0,
    on_progress: Callable[[str, int], None] | None = None,
) -> list[str]:
    """Poll task status until completed and return result image URLs."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = requests.get(
            f"{API_BASE}/v1/tasks/{task_id}",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        _raise_for_error(response)
        payload = response.json()
        status = payload.get("status")
        progress = payload.get("progress", 0)

        if on_progress:
            on_progress(status, progress)

        if status == "completed":
            results = payload.get("results") or []
            if not results:
                raise EvoLinkError("Task completed but no result images returned")
            return results

        if status == "failed":
            error = payload.get("error") or {}
            raise EvoLinkError(error.get("message", "Image generation failed"))

        time.sleep(poll_interval)

    raise EvoLinkError(f"Task timed out after {int(timeout)} seconds")


def download_image(url: str) -> Image.Image:
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    return Image.open(io.BytesIO(response.content)).convert("RGB")


def edit_image(
    api_key: str,
    image: Image.Image,
    prompt: str,
    *,
    mask: Image.Image | None = None,
    size: str = "auto",
    resolution: str = "1K",
    quality: str = "medium",
    on_progress: Callable[[str, int], None] | None = None,
) -> Image.Image:
    """Full pipeline: upload, edit, poll, download."""
    resolved_size = resolve_size(size, image)
    if on_progress and size == "auto":
        on_progress(
            f"auto → {resolved_size} ({image.width}×{image.height})",
            0,
        )

    image_url = upload_image(api_key, image)
    mask_url = upload_image(api_key, mask, "mask.png") if mask else None
    task_id = create_image_edit_task(
        api_key,
        prompt,
        image_url,
        mask_url=mask_url,
        size=resolved_size,
        resolution=resolution,
        quality=quality,
    )
    result_urls = wait_for_task(api_key, task_id, on_progress=on_progress)
    return download_image(result_urls[0])
