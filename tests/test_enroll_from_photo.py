from unittest.mock import MagicMock, patch

import numpy as np

from base import enroll_from_photo as efp


class TestEncodingFromBase64:
    @patch("base.enroll_from_photo.face_recognition.face_encodings")
    @patch("base.enroll_from_photo.cv2.imdecode")
    def test_should_return_encoding_when_single_face(self, mock_decode, mock_enc):
        mock_decode.return_value = np.zeros((4, 4, 3), dtype=np.uint8)
        mock_enc.return_value = [np.ones(128)]

        assert efp.encoding_from_base64("aGk=").shape == (128,)

    @patch("base.enroll_from_photo.face_recognition.face_encodings")
    @patch("base.enroll_from_photo.cv2.imdecode")
    def test_should_return_none_when_zero_or_many_faces(self, mock_decode, mock_enc):
        mock_decode.return_value = np.zeros((4, 4, 3), dtype=np.uint8)
        mock_enc.return_value = []
        assert efp.encoding_from_base64("aGk=") is None
        mock_enc.return_value = [np.ones(128), np.ones(128)]
        assert efp.encoding_from_base64("aGk=") is None

    def test_should_return_none_when_image_is_invalid(self):
        assert efp.encoding_from_base64("%%%") is None


class TestEnrollPending:
    @patch("base.enroll_from_photo.encoding_from_base64")
    def test_should_save_encoding_for_each_user_with_valid_photo(self, mock_encoding):
        api = MagicMock()
        api.get_users_pending_encoding.return_value = [
            {"id": 1, "username": "maria", "face_images": "x"},
            {"id": 2, "username": "joao", "face_images": "y"},
        ]
        mock_encoding.side_effect = [np.ones(128), None]
        api.save_encoding.return_value = True

        assert efp.enroll_pending(api) == 1
        api.save_encoding.assert_called_once()
        assert api.save_encoding.call_args[0][0] == 1

    def test_should_do_nothing_without_pending_users(self):
        api = MagicMock()
        api.get_users_pending_encoding.return_value = []

        assert efp.enroll_pending(api) == 0
        api.save_encoding.assert_not_called()
