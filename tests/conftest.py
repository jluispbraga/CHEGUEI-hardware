import os
import shutil
import tempfile
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest


@pytest.fixture
def temp_known_faces_dir():
    """Creates a temporary directory for known faces."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_face_encoding():
    """Returns a simulated face encoding (128 float values)."""
    return np.random.rand(128).astype(np.float64)


@pytest.fixture
def sample_face_location():
    """Returns a simulated face location (top, right, bottom, left)."""
    return (50, 150, 150, 50)


@pytest.fixture
def sample_frame():
    """Returns a simulated frame (numpy array image)."""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_rgb_frame():
    """Returns a simulated RGB frame."""
    return np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)


@pytest.fixture
def mock_video_capture():
    """OpenCV VideoCapture mock."""
    mock = MagicMock()
    mock.isOpened.return_value = True
    mock.read.return_value = (
        True,
        np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),
    )
    return mock


@pytest.fixture
def sample_image_file(temp_known_faces_dir):
    """Creates a temporary image file."""
    person_dir = os.path.join(temp_known_faces_dir, "test_person")
    os.makedirs(person_dir, exist_ok=True)

    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    img_path = os.path.join(person_dir, "test_img.jpg")
    cv2.imwrite(img_path, img)

    return img_path, person_dir
