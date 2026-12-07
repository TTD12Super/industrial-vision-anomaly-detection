from __future__ import annotations

import io

import pytest
from PIL import Image

from backend.storage.file_storage import FileStorage, new_prediction_id


def test_decoded_image_pixel_limit_is_enforced_before_load_and_inference(tmp_path):
    source = tmp_path / "synthetic.png"
    Image.new("RGB", (101, 101), "red").save(source)
    storage = FileStorage(tmp_path / "predictions", max_image_pixels=10_000)
    with pytest.raises(ValueError, match="dimensions exceed"):
        storage.save_upload(new_prediction_id(), source)


def test_accepted_image_dimensions_remain_supported(tmp_path):
    source = tmp_path / "synthetic.png"
    Image.new("RGB", (100, 100), "green").save(source)
    storage = FileStorage(tmp_path / "predictions", max_image_pixels=10_000)
    result = storage.save_upload(new_prediction_id(), source)
    assert result.is_file()
    assert Image.open(result).size == (100, 100)
