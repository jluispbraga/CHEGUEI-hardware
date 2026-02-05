"""
Unit tests for base/load_faces.py.
Each test validates a single behavior (AAA pattern).
Faces.load_from_api() loads faces from the API, not from the filesystem.
"""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from base.load_faces import Faces


class TestFacesLoadFromApi:
    """Tests for Faces.load_from_api()."""

    @patch('base.load_faces.APIRequest')
    def test_should_return_empty_lists_when_api_returns_empty_users(
        self, mock_api_class
    ):
        # Arrange
        mock_api = MagicMock()
        mock_api.get_users_with_faces.return_value = []
        mock_api_class.return_value = mock_api

        # Act
        known_faces, known_names = Faces.load_from_api()

        # Assert
        assert known_faces == []
        assert known_names == []

    @patch('base.load_faces.APIRequest')
    def test_should_load_face_when_user_has_valid_128_value_encoding(
        self, mock_api_class
    ):
        # Arrange
        encoding = np.random.rand(128).astype(np.float64).tolist()
        mock_api = MagicMock()
        mock_api.get_users_with_faces.return_value = [
            {"username": "joao", "face_encodings": encoding}
        ]
        mock_api_class.return_value = mock_api

        # Act
        known_faces, known_names = Faces.load_from_api()

        # Assert
        assert len(known_faces) == 1
        assert len(known_names) == 1
        assert known_names[0] == "joao"
        assert np.array_equal(known_faces[0], np.array(encoding, dtype=np.float64))

    @patch('base.load_faces.APIRequest')
    def test_should_use_name_when_username_absent(self, mock_api_class):
        # Arrange
        encoding = np.random.rand(128).astype(np.float64).tolist()
        mock_api = MagicMock()
        mock_api.get_users_with_faces.return_value = [
            {"name": "Maria Silva", "face_encodings": encoding}
        ]
        mock_api_class.return_value = mock_api

        # Act
        known_faces, known_names = Faces.load_from_api()

        # Assert
        assert known_names[0] == "Maria Silva"

    @patch('base.load_faces.APIRequest')
    def test_should_use_no_name_when_username_and_name_absent(self, mock_api_class):
        # Arrange
        encoding = np.random.rand(128).astype(np.float64).tolist()
        mock_api = MagicMock()
        mock_api.get_users_with_faces.return_value = [
            {"face_encodings": encoding}
        ]
        mock_api_class.return_value = mock_api

        # Act
        known_faces, known_names = Faces.load_from_api()

        # Assert
        assert known_names[0] == "Sem nome"

    @patch('base.load_faces.APIRequest')
    def test_should_ignore_user_with_invalid_encoding_size_not_128(
        self, mock_api_class
    ):
        # Arrange - encoding with 100 values (invalid)
        encoding_invalido = [0.1] * 100
        encoding_valido = np.random.rand(128).astype(np.float64).tolist()
        mock_api = MagicMock()
        mock_api.get_users_with_faces.return_value = [
            {"username": "invalido", "face_encodings": encoding_invalido},
            {"username": "valido", "face_encodings": encoding_valido},
        ]
        mock_api_class.return_value = mock_api

        # Act
        known_faces, known_names = Faces.load_from_api()

        # Assert - only user with valid encoding
        assert len(known_faces) == 1
        assert len(known_names) == 1
        assert known_names[0] == "valido"

    @patch('base.load_faces.APIRequest')
    def test_should_ignore_user_without_face_encodings(self, mock_api_class):
        # Arrange
        encoding = np.random.rand(128).astype(np.float64).tolist()
        mock_api = MagicMock()
        mock_api.get_users_with_faces.return_value = [
            {"username": "sem_encoding"},
            {"username": "com_encoding", "face_encodings": encoding},
        ]
        mock_api_class.return_value = mock_api

        # Act
        known_faces, known_names = Faces.load_from_api()

        # Assert
        assert len(known_faces) == 1
        assert known_names[0] == "com_encoding"

    @patch('base.load_faces.APIRequest')
    def test_should_return_empty_lists_when_exception_occurs(self, mock_api_class):
        # Arrange
        mock_api_class.side_effect = Exception("Erro de conexão")

        # Act
        known_faces, known_names = Faces.load_from_api()

        # Assert
        assert known_faces == []
        assert known_names == []

    @patch('base.load_faces.APIRequest')
    def test_should_load_multiple_valid_users(self, mock_api_class):
        # Arrange
        enc1 = np.random.rand(128).astype(np.float64).tolist()
        enc2 = np.random.rand(128).astype(np.float64).tolist()
        mock_api = MagicMock()
        mock_api.get_users_with_faces.return_value = [
            {"username": "joao", "face_encodings": enc1},
            {"username": "maria", "face_encodings": enc2},
        ]
        mock_api_class.return_value = mock_api

        # Act
        known_faces, known_names = Faces.load_from_api()

        # Assert
        assert len(known_faces) == 2
        assert len(known_names) == 2
        assert known_names == ["joao", "maria"]
