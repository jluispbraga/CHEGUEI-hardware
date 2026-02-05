"""
Unit tests for operations/f_registration.py.
"""
import pytest
import os
import cv2
import numpy as np
from unittest.mock import MagicMock, patch

from operations import f_registration


class TestRegistration:
    """Tests for the Registration class."""

    def test_pre_process_image_should_create_directory_and_return_name_for_new_person(
        self, temp_known_faces_dir
    ):
        """Given new name - when pre_process_image - then creates dir and returns name."""
        with patch('operations.f_registration.dv.KNOWN_FACES_DIR', temp_known_faces_dir):
            img_filename, person_dir = f_registration.Registration.pre_process_image("João Silva")
            
            assert img_filename == "joao_silva_img.jpg"
            assert person_dir == os.path.join(temp_known_faces_dir, "joao_silva")
            assert os.path.exists(person_dir)
    
    def test_pre_process_image_should_increment_number_when_person_already_exists(
        self, temp_known_faces_dir
    ):
        person_dir = os.path.join(temp_known_faces_dir, "joao_silva")
        os.makedirs(person_dir, exist_ok=True)
        
        # Create existing image
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        cv2.imwrite(os.path.join(person_dir, "joao_silva_img.jpg"), img)
        
        with patch('operations.f_registration.dv.KNOWN_FACES_DIR', temp_known_faces_dir):
            img_filename, person_dir = f_registration.Registration.pre_process_image("João Silva")
            
            # Should add number
            assert "joao_silva" in img_filename
            assert "img.jpg" in img_filename
            assert img_filename != "joao_silva_img.jpg"  # Should be different
    
    def test_pre_process_image_should_remove_invalid_characters(
        self, temp_known_faces_dir
    ):
        with patch('operations.f_registration.dv.KNOWN_FACES_DIR', temp_known_faces_dir):
            img_filename, person_dir = f_registration.Registration.pre_process_image("João<>Silva|Test")
            
            assert "<" not in img_filename
            assert ">" not in img_filename
            assert "|" not in img_filename
            assert "_" in img_filename
    
    def test_pre_process_image_should_normalize_unicode(
        self, temp_known_faces_dir
    ):
        with patch('operations.f_registration.dv.KNOWN_FACES_DIR', temp_known_faces_dir):
            img_filename, person_dir = f_registration.Registration.pre_process_image("José María")
            
            # Should remove accents
            assert "é" not in img_filename.lower()
            assert "í" not in img_filename.lower()
    
    def test_validate_face_detected_should_return_false_when_no_face(self):
        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.face_locations = []
            
            result = registration.validate_face_detected()
            
            assert result is False
    
    def test_validate_face_detected_should_return_false_when_multiple_faces(self):
        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.face_locations = [(10, 20, 30, 40), (50, 60, 70, 80)]
            
            result = registration.validate_face_detected()
            
            assert result is False
    
    def test_validate_face_detected_should_return_true_when_single_face(self):
        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.face_locations = [(10, 20, 30, 40)]
            
            result = registration.validate_face_detected()
            
            assert result is True
    
    @patch('operations.f_registration.input')
    @patch('operations.f_registration.cv2.imwrite')
    @patch('operations.f_registration.Registration.save_on_database')
    def test_register_faces_should_save_image_and_call_save_on_database(
        self, mock_save_db, mock_imwrite, mock_input
    ):
        mock_input.return_value = "João Silva"
        mock_imwrite.return_value = True
        
        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.face_locations = [(10, 20, 30, 40)]
            registration.frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            with patch('operations.f_registration.Registration.pre_process_image') as mock_preprocess:
                mock_preprocess.return_value = ("joao_silva_img.jpg", "/tmp/joao_silva")
                
                result = registration.register_faces()
                
                assert result is not None
                mock_imwrite.assert_called_once()
                mock_save_db.assert_called_once()
    
    @patch('operations.f_registration.input')
    def test_register_faces_should_return_none_when_no_face(
        self, mock_input
    ):
        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.face_locations = []
            
            result = registration.register_faces()
            
            assert result is None

    @patch('operations.f_registration.input')
    def test_register_faces_should_retry_when_empty_name(self, mock_input):
        # Arrange - first two empty, then valid (line 52)
        mock_input.side_effect = ["", "", "João Silva"]
        
        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.face_locations = [(10, 20, 30, 40)]
            registration.frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            with patch('operations.f_registration.Registration.pre_process_image') as mock_pre, \
                 patch('operations.f_registration.cv2.imwrite') as mock_imwrite, \
                 patch('operations.f_registration.Registration.save_on_database'):
                mock_pre.return_value = ("joao_silva_img.jpg", "/tmp/joao_silva")
                mock_imwrite.return_value = True
                
                result = registration.register_faces()
                
                assert result is not None
                assert mock_input.call_count == 3

    @patch('operations.f_registration.input')
    def test_register_faces_should_return_none_on_exception(self, mock_input):
        # Arrange - pre_process_image raises (lines 69-71)
        mock_input.return_value = "João"
        
        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.face_locations = [(10, 20, 30, 40)]
            registration.frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            with patch('operations.f_registration.Registration.pre_process_image') as mock_pre:
                mock_pre.side_effect = OSError("Permission denied")
                
                result = registration.register_faces()
                
                assert result is None
    
    @patch('operations.f_registration.input')
    @patch('operations.f_registration.cv2.imwrite')
    def test_register_faces_should_return_none_when_imwrite_fails(
        self, mock_imwrite, mock_input
    ):
        mock_input.return_value = "João Silva"
        mock_imwrite.return_value = False  # Save failed
        
        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.face_locations = [(10, 20, 30, 40)]
            registration.frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            
            with patch('operations.f_registration.Registration.pre_process_image') as mock_preprocess:
                mock_preprocess.return_value = ("joao_silva_img.jpg", "/tmp/joao_silva")
                
                result = registration.register_faces()
                
                assert result is None
                mock_imwrite.assert_called_once()
    
    @patch('operations.f_registration.input')
    @patch('operations.f_registration.APIRequest')
    def test_save_on_database_should_call_api_when_valid_encoding(
        self, mock_api_class, mock_input, temp_known_faces_dir
    ):
        # Arrange
        mock_input.side_effect = ["test_user", "test@example.com"]
        mock_encoding = np.random.rand(128).astype(np.float64)

        img_path = os.path.join(temp_known_faces_dir, "test_img.jpg")
        os.makedirs(temp_known_faces_dir, exist_ok=True)
        cv2.imwrite(img_path, np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))

        mock_api_instance = MagicMock()
        mock_api_instance.post_or_patch_request.return_value = True
        mock_api_instance.serialize_encoding.return_value = mock_encoding.tolist()
        mock_api_class.return_value = mock_api_instance

        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

            with patch.object(
                registration, 'reduce_frame'
            ) as mock_reduce, patch.object(
                registration, 'load_face_locations'
            ) as mock_load_locations, patch.object(
                registration, 'load_face_encodings'
            ) as mock_load_encodings:

                mock_reduce.return_value = np.random.randint(
                    0, 255, (120, 160, 3), dtype=np.uint8
                )
                mock_load_locations.return_value = [(10, 20, 30, 40)]
                mock_load_encodings.return_value = [mock_encoding]

                # Act - save_on_database receives only img_path (full path)
                registration.save_on_database(img_path)

                # Assert
                mock_api_instance.post_or_patch_request.assert_called_once()
                call_kwargs = mock_api_instance.post_or_patch_request.call_args[1]
                payload = call_kwargs['payload']
                assert payload['username'] == "test_user"
                assert payload['email'] == "test@example.com"
                assert 'face_encodings' in payload
                assert len(payload['face_encodings']) == 128

    @patch('operations.f_registration.input')
    def test_save_on_database_should_not_call_api_when_no_encoding(
        self, mock_input, temp_known_faces_dir
    ):
        # Arrange
        mock_input.side_effect = ["test_user", "test@example.com"]
        img_path = os.path.join(temp_known_faces_dir, "test_img.jpg")
        os.makedirs(temp_known_faces_dir, exist_ok=True)
        cv2.imwrite(img_path, np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))

        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

            with patch.object(
                registration, 'reduce_frame'
            ) as mock_reduce, patch.object(
                registration, 'load_face_locations'
            ) as mock_load_locations, patch.object(
                registration, 'load_face_encodings'
            ) as mock_load_encodings, patch(
                'operations.f_registration.APIRequest'
            ) as mock_api_class:

                mock_reduce.return_value = np.random.randint(
                    0, 255, (120, 160, 3), dtype=np.uint8
                )
                mock_load_locations.return_value = [(10, 20, 30, 40)]
                mock_load_encodings.return_value = []  # No encoding

                # Act
                registration.save_on_database(img_path)

                # Assert - API should not be instantiated or called
                mock_api_class.assert_not_called()

    @patch('operations.f_registration.input')
    def test_save_on_database_should_retry_when_empty_user(self, mock_input, temp_known_faces_dir):
        # Arrange - empty user first, then valid (line 81)
        mock_input.side_effect = ["", "", "valid_user", "test@example.com"]
        img_path = os.path.join(temp_known_faces_dir, "test.jpg")
        os.makedirs(temp_known_faces_dir, exist_ok=True)
        cv2.imwrite(img_path, np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))

        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

            with patch.object(registration, 'reduce_frame') as mock_reduce, \
                 patch.object(registration, 'load_face_locations') as mock_load_loc, \
                 patch.object(registration, 'load_face_encodings') as mock_load_enc, \
                 patch('operations.f_registration.APIRequest') as mock_api:
                mock_reduce.return_value = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
                mock_load_loc.return_value = [(10, 20, 30, 40)]
                mock_load_enc.return_value = [np.random.rand(128).astype(np.float64)]
                mock_api.return_value.post_or_patch_request.return_value = True
                mock_api.return_value.serialize_encoding.return_value = [0.1] * 128

                registration.save_on_database(img_path)

                assert mock_input.call_count >= 4

    @patch('operations.f_registration.input')
    def test_save_on_database_should_retry_when_invalid_email(self, mock_input, temp_known_faces_dir):
        # Arrange - invalid email first (line 87)
        mock_input.side_effect = ["user", "invalid", "no-at", "valid@email.com"]
        img_path = os.path.join(temp_known_faces_dir, "test.jpg")
        os.makedirs(temp_known_faces_dir, exist_ok=True)
        cv2.imwrite(img_path, np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))

        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

            with patch.object(registration, 'reduce_frame') as mock_reduce, \
                 patch.object(registration, 'load_face_locations') as mock_load_loc, \
                 patch.object(registration, 'load_face_encodings') as mock_load_enc, \
                 patch('operations.f_registration.APIRequest') as mock_api:
                mock_reduce.return_value = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
                mock_load_loc.return_value = [(10, 20, 30, 40)]
                mock_load_enc.return_value = [np.random.rand(128).astype(np.float64)]
                mock_api.return_value.post_or_patch_request.return_value = True
                mock_api.return_value.serialize_encoding.return_value = [0.1] * 128

                registration.save_on_database(img_path)

                assert mock_input.call_count >= 4

    @patch('operations.f_registration.input')
    def test_save_on_database_should_print_warning_when_api_fails(
        self, mock_input, temp_known_faces_dir
    ):
        # Arrange - API returns False (lines 116-117)
        mock_input.side_effect = ["user", "user@test.com"]
        img_path = os.path.join(temp_known_faces_dir, "test.jpg")
        os.makedirs(temp_known_faces_dir, exist_ok=True)
        cv2.imwrite(img_path, np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))

        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

            with patch.object(registration, 'reduce_frame') as mock_reduce, \
                 patch.object(registration, 'load_face_locations') as mock_load_loc, \
                 patch.object(registration, 'load_face_encodings') as mock_load_enc, \
                 patch('operations.f_registration.APIRequest') as mock_api:
                mock_reduce.return_value = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
                mock_load_loc.return_value = [(10, 20, 30, 40)]
                mock_load_enc.return_value = [np.random.rand(128).astype(np.float64)]
                mock_api.return_value.post_or_patch_request.return_value = False
                mock_api.return_value.serialize_encoding.return_value = [0.1] * 128

                registration.save_on_database(img_path)

                mock_api.return_value.post_or_patch_request.assert_called_once()

    @patch('operations.f_registration.input')
    def test_save_on_database_should_handle_exception(self, mock_input, temp_known_faces_dir):
        # Arrange - exception during API call (lines 119-121)
        mock_input.side_effect = ["user", "user@test.com"]
        img_path = os.path.join(temp_known_faces_dir, "test.jpg")
        os.makedirs(temp_known_faces_dir, exist_ok=True)
        cv2.imwrite(img_path, np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))

        with patch('operations.f_registration.Video.__init__', lambda x: None):
            registration = f_registration.Registration()
            registration.frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

            with patch.object(registration, 'reduce_frame') as mock_reduce, \
                 patch.object(registration, 'load_face_locations') as mock_load_loc, \
                 patch.object(registration, 'load_face_encodings') as mock_load_enc, \
                 patch('operations.f_registration.APIRequest') as mock_api:
                mock_reduce.return_value = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
                mock_load_loc.return_value = [(10, 20, 30, 40)]
                mock_load_enc.return_value = [np.random.rand(128).astype(np.float64)]
                mock_api.return_value.serialize_encoding.return_value = [0.1] * 128
                mock_api.return_value.post_or_patch_request.side_effect = Exception("API down")

                registration.save_on_database(img_path)  # Should not raise

    @patch('operations.f_registration.cv2.destroyAllWindows')
    @patch('operations.f_registration.cv2.waitKey')
    @patch('operations.f_registration.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_run_should_exit_on_q_key(
        self, mock_load_api, mock_video_capture, mock_wait_key, mock_destroy
    ):
        # Arrange
        mock_load_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video_capture.return_value = mock_video
        mock_wait_key.return_value = ord('q')

        with patch.object(f_registration.Registration, 'split_channels'), \
             patch.object(f_registration.Registration, 'show_video'):
            reg = f_registration.Registration()
            reg.run()

        mock_video.release.assert_called()
        mock_destroy.assert_called()

    @patch('operations.f_registration.cv2.destroyAllWindows')
    @patch('operations.f_registration.cv2.waitKey')
    @patch('operations.f_registration.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_run_should_call_register_faces_when_s_key_pressed(
        self, mock_load_api, mock_video_capture, mock_wait_key, mock_destroy
    ):
        # Arrange - first 's' then 'q' to cover line 140
        mock_load_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video_capture.return_value = mock_video
        mock_wait_key.side_effect = [ord('s'), ord('q')]

        with patch.object(f_registration.Registration, 'split_channels'), \
             patch.object(f_registration.Registration, 'show_video'), \
             patch.object(f_registration.Registration, 'register_faces') as mock_register:
            reg = f_registration.Registration()
            reg.run()

        mock_register.assert_called_once()
        mock_destroy.assert_called()

    @patch('operations.f_registration.cv2.destroyAllWindows')
    @patch('operations.f_registration.cv2.waitKey')
    @patch('operations.f_registration.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_run_should_handle_generic_exception(
        self, mock_load_api, mock_video_capture, mock_wait_key, mock_destroy
    ):
        # Arrange - split_channels raises to trigger except Exception (lines 150-151)
        mock_load_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video_capture.return_value = mock_video
        mock_wait_key.return_value = ord('q')

        with patch.object(f_registration.Registration, 'split_channels') as mock_split, \
             patch.object(f_registration.Registration, 'show_video'):
            mock_split.side_effect = RuntimeError("Camera error")
            reg = f_registration.Registration()
            reg.run()  # Should not raise

        mock_destroy.assert_called()

    @patch('operations.f_registration.cv2.destroyAllWindows')
    @patch('operations.f_registration.cv2.waitKey')
    @patch('operations.f_registration.cv2.VideoCapture')
    @patch('base.video.Faces.load_from_api')
    def test_run_should_handle_keyboard_interrupt(
        self, mock_load_api, mock_video_capture, mock_wait_key, mock_destroy
    ):
        # Arrange
        mock_load_api.return_value = ([], [])
        mock_video = MagicMock()
        mock_video.isOpened.return_value = True
        mock_video_capture.return_value = mock_video
        mock_wait_key.side_effect = KeyboardInterrupt()

        with patch.object(f_registration.Registration, 'split_channels'):
            reg = f_registration.Registration()
            reg.run()

        mock_destroy.assert_called()
