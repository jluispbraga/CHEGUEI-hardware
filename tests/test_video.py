"""
Unit tests for base/video.py.
Each test validates a single behavior (AAA pattern).
Video uses Faces.load_from_api(), not load().
"""
import pytest
import numpy as np
import cv2
from unittest.mock import MagicMock, patch

from base.video import Video


class TestVideoInit:
    """Tests for Video class initialization."""

    @patch('base.video.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_should_initialize_correctly_when_camera_opens(
        self, mock_load_from_api, mock_video_capture
    ):
        # Arrange
        mock_load_from_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video_capture.return_value = mock_video

        # Act
        video = Video(camera_index=0)

        # Assert
        assert video.video == mock_video
        assert video.face_locations is None
        assert video.face_encodings is None
        assert video.frame is None
        mock_video_capture.assert_called_once_with(0)
        mock_load_from_api.assert_called_once()

    @patch('base.video.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_should_raise_runtime_error_when_camera_fails_to_open(
        self, mock_load_from_api, mock_video_capture
    ):
        # Arrange
        mock_load_from_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = False
        mock_video_capture.return_value = mock_video

        # Act & Assert
        with pytest.raises(RuntimeError, match="Não foi possível abrir a câmera"):
            Video()


class TestVideoReduceFrame:
    """Tests for reduce_frame static method."""

    def test_should_reduce_frame_to_quarter_and_convert_to_rgb(self, sample_frame):
        # Act
        result = Video.reduce_frame(sample_frame)

        # Assert
        assert result.shape[0] == sample_frame.shape[0] // 4
        assert result.shape[1] == sample_frame.shape[1] // 4
        assert result.shape[2] == 3  # RGB


class TestVideoLoadFaceLocations:
    """Tests for load_face_locations static method."""

    @patch('base.video.face_recognition.face_locations')
    def test_should_return_face_recognition_locations(
        self, mock_face_locations, sample_rgb_frame
    ):
        # Arrange
        expected_locations = [(50, 150, 150, 50)]
        mock_face_locations.return_value = expected_locations

        # Act
        result = Video.load_face_locations(sample_rgb_frame)

        # Assert
        assert result == expected_locations
        mock_face_locations.assert_called_once_with(sample_rgb_frame)


class TestVideoLoadFaceEncodings:
    """Tests for load_face_encodings static method."""

    @patch('base.video.face_recognition.face_encodings')
    def test_should_return_face_recognition_encodings(
        self, mock_face_encodings, sample_rgb_frame, sample_face_encoding
    ):
        # Arrange
        face_locations = [(50, 150, 150, 50)]
        expected_encodings = [sample_face_encoding]
        mock_face_encodings.return_value = expected_encodings

        # Act
        result = Video.load_face_encodings(sample_rgb_frame, face_locations)

        # Assert
        assert len(result) == 1
        assert np.array_equal(result[0], expected_encodings[0])
        mock_face_encodings.assert_called_once_with(
            sample_rgb_frame, face_locations
        )


class TestVideoDrawBoxes:
    """Tests for draw_boxes method."""

    @patch('base.video.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_should_call_rectangle_and_puttext(
        self, mock_load_from_api, mock_video_capture, sample_frame
    ):
        # Arrange
        mock_load_from_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video_capture.return_value = mock_video

        video = Video()
        video.frame = sample_frame.copy()
        face_location = (25, 75, 75, 25)

        # Act
        with patch('base.video.cv2.rectangle') as mock_rect, \
             patch('base.video.cv2.putText') as mock_text:
            video.draw_boxes("Test Person", face_location)

            # Assert
            mock_rect.assert_called_once()
            mock_text.assert_called_once()

    @patch('base.video.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_draw_boxes_should_do_nothing_when_frame_is_none(
        self, mock_load_from_api, mock_video_capture
    ):
        # Arrange
        mock_load_from_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video_capture.return_value = mock_video

        video = Video()
        video.frame = None

        # Act
        with patch('base.video.cv2.rectangle') as mock_rect, \
             patch('base.video.cv2.putText') as mock_text:
            video.draw_boxes("Test Person", (25, 75, 75, 25))

            # Assert
            mock_rect.assert_not_called()
            mock_text.assert_not_called()


class TestVideoSplitChannels:
    """Tests for split_channels method."""

    @patch('base.video.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_should_process_frame_when_read_succeeds(
        self, mock_load_from_api, mock_video_capture, sample_frame
    ):
        # Arrange
        mock_load_from_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video.read.return_value = (True, sample_frame)
        mock_video_capture.return_value = mock_video

        video = Video()

        with patch('base.video.face_recognition.face_locations') as mock_locations, \
             patch('base.video.face_recognition.face_encodings') as mock_encodings:
            mock_locations.return_value = []
            mock_encodings.return_value = []

            # Act
            video.split_channels()

            # Assert
            assert video.frame is not None
            assert video.ret is True

    @patch('base.video.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_should_convert_bgra_to_bgr_when_frame_has_4_channels(
        self, mock_load_from_api, mock_video_capture
    ):
        # Arrange - BGRA frame (4 channels) to trigger lines 31-33
        bgra_frame = np.random.randint(0, 255, (480, 640, 4), dtype=np.uint8)
        mock_load_from_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video.read.return_value = (True, bgra_frame.copy())
        mock_video_capture.return_value = mock_video

        video = Video()

        with patch('base.video.face_recognition.face_locations') as mock_locations, \
             patch('base.video.face_recognition.face_encodings') as mock_encodings:
            mock_locations.return_value = []
            mock_encodings.return_value = []

            # Act - real cv2.cvtColor handles BGRA2BGR
            video.split_channels()

            # Assert - frame should now be 3 channels (BGR) after conversion
            assert video.frame is not None
            assert video.frame.shape[2] == 3

    @patch('base.video.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_show_video_should_call_imshow(self, mock_load_from_api, mock_video_capture, sample_frame):
        # Arrange
        mock_load_from_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video_capture.return_value = mock_video

        video = Video()
        video.frame = sample_frame

        # Act
        with patch('base.video.cv2.imshow') as mock_imshow:
            video.show_video("Test Window")

            # Assert
            mock_imshow.assert_called_once_with("Test Window", sample_frame)

    @patch('base.video.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_show_video_should_not_call_imshow_when_frame_is_none(
        self, mock_load_from_api, mock_video_capture
    ):
        # Arrange
        mock_load_from_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video_capture.return_value = mock_video

        video = Video()
        video.frame = None

        # Act
        with patch('base.video.cv2.imshow') as mock_imshow:
            video.show_video("Test Window")

            # Assert
            mock_imshow.assert_not_called()

    @patch('base.video.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_should_set_ret_false_and_reset_locations_when_read_fails(
        self, mock_load_from_api, mock_video_capture
    ):
        # Arrange
        mock_load_from_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video.read.return_value = (False, None)
        mock_video_capture.return_value = mock_video

        video = Video()
        video.face_locations = [(25, 75, 75, 25)]
        video.face_encodings = [np.random.rand(128)]

        # Act
        video.split_channels()

        # Assert
        assert video.ret is False
        assert video.face_locations == []
        assert video.face_encodings == []


class TestVideoRelease:
    """Tests for release method."""

    @patch('base.video.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    @patch('base.video.cv2.destroyAllWindows')
    def test_should_release_video_and_destroy_windows(
        self, mock_destroy, mock_load_from_api, mock_video_capture
    ):
        # Arrange
        mock_load_from_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video_capture.return_value = mock_video

        video = Video()

        # Act
        video.release()

        # Assert
        mock_video.release.assert_called_once()
        mock_destroy.assert_called_once()


class TestVideoExitContextManager:
    """Tests for __exit__ context manager."""

    @patch('base.video.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    @patch('base.video.cv2.destroyAllWindows')
    def test_should_call_release_and_return_false(
        self, mock_destroy, mock_load_from_api, mock_video_capture
    ):
        # Arrange
        mock_load_from_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video_capture.return_value = mock_video

        video = Video()

        # Act
        result = video.__exit__(None, None, None)

        # Assert
        assert result is False
        mock_video.release.assert_called_once()
        mock_destroy.assert_called_once()
