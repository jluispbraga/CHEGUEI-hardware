"""
Unit tests for operations/f_recognition.py.
"""
import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch

from operations.f_recognition import Recognition


class TestRecognition:
    """Tests for the Recognition class."""
    
    def test_compare_faces_should_not_raise_when_no_encodings(self):
        with patch('operations.f_recognition.Video.__init__', lambda x: None):
            recognition = Recognition()
            recognition.face_encodings = []
            recognition.face_locations = []
            
            # Should not raise
            recognition.compare_faces()
    
    def test_compare_faces_should_draw_no_faces_registered_when_no_known_faces(self):
        with patch('operations.f_recognition.Video.__init__', lambda x: None):
            recognition = Recognition()
            recognition.face_encodings = [np.random.rand(128).astype(np.float64)]
            recognition.face_locations = [(10, 20, 30, 40)]
            recognition.known_faces = []
            recognition.known_names = []
            
            with patch.object(recognition, 'draw_boxes') as mock_draw:
                recognition.compare_faces()
                
                # Should draw "Nenhuma face cadastrada"
                mock_draw.assert_called()
                call_args = mock_draw.call_args
                assert "Nenhuma face cadastrada" in call_args[0][0]
    
    @patch('operations.f_recognition.face_recognition.face_distance')
    def test_compare_faces_should_display_name_when_distance_within_tolerance(
        self, mock_distance
    ):
        known_encoding = np.random.rand(128).astype(np.float64)
        detected_encoding = np.random.rand(128).astype(np.float64)
        
        # Simulate low distance (match)
        mock_distance.return_value = np.array([0.3])  # Less than TOLERANCE (0.6)
        
        with patch('operations.f_recognition.Video.__init__', lambda x: None):
            recognition = Recognition()
            recognition.face_encodings = [detected_encoding]
            recognition.face_locations = [(10, 20, 30, 40)]
            recognition.known_faces = [known_encoding]
            recognition.known_names = ["João"]
            
            with patch.object(recognition, 'draw_boxes') as mock_draw:
                recognition.compare_faces()
                
                mock_draw.assert_called_once()
                call_args = mock_draw.call_args
                assert "João" in call_args[0][0]
    
    @patch('operations.f_recognition.face_recognition.face_distance')
    def test_compare_faces_should_display_unknown_when_distance_exceeds_tolerance(
        self, mock_distance
    ):
        known_encoding = np.random.rand(128).astype(np.float64)
        detected_encoding = np.random.rand(128).astype(np.float64)
        
        # Simulate high distance (no match)
        mock_distance.return_value = np.array([0.8])  # Greater than TOLERANCE (0.6)
        
        with patch('operations.f_recognition.Video.__init__', lambda x: None):
            recognition = Recognition()
            recognition.face_encodings = [detected_encoding]
            recognition.face_locations = [(10, 20, 30, 40)]
            recognition.known_faces = [known_encoding]
            recognition.known_names = ["João"]
            
            with patch.object(recognition, 'draw_boxes') as mock_draw:
                recognition.compare_faces()
                
                mock_draw.assert_called_once()
                call_args = mock_draw.call_args
                assert "Desconhecido" in call_args[0][0]
    
    @patch('operations.f_recognition.face_recognition.face_distance')
    def test_compare_faces_should_choose_best_match_among_multiple_known_faces(
        self, mock_distance
    ):
        known_encoding1 = np.random.rand(128).astype(np.float64)
        known_encoding2 = np.random.rand(128).astype(np.float64)
        detected_encoding = np.random.rand(128).astype(np.float64)
        
        # Simulate second face is closer
        mock_distance.return_value = np.array([0.7, 0.4])  # Second is better match
        
        with patch('operations.f_recognition.Video.__init__', lambda x: None):
            recognition = Recognition()
            recognition.face_encodings = [detected_encoding]
            recognition.face_locations = [(10, 20, 30, 40)]
            recognition.known_faces = [known_encoding1, known_encoding2]
            recognition.known_names = ["João", "Maria"]
            
            with patch.object(recognition, 'draw_boxes') as mock_draw:
                recognition.compare_faces()
                
                mock_draw.assert_called_once()
                call_args = mock_draw.call_args
                assert "Maria" in call_args[0][0]  # Should choose the closest one
    
    @patch('operations.f_recognition.face_recognition.face_distance')
    def test_compare_faces_should_draw_error_when_exception_occurs(self, mock_distance):
        mock_distance.side_effect = Exception("Erro na comparação")
        
        with patch('operations.f_recognition.Video.__init__', lambda x: None):
            recognition = Recognition()
            recognition.face_encodings = [np.random.rand(128).astype(np.float64)]
            recognition.face_locations = [(10, 20, 30, 40)]
            recognition.known_faces = [np.random.rand(128).astype(np.float64)]
            recognition.known_names = ["João"]
            
            with patch.object(recognition, 'draw_boxes') as mock_draw:
                recognition.compare_faces()
                
                # Should draw "Erro" on exception
                mock_draw.assert_called_once()
                call_args = mock_draw.call_args
                assert "Erro" in call_args[0][0]
    
    @patch('operations.f_recognition.face_recognition.face_distance')
    def test_compare_faces_should_process_each_detected_face(self, mock_distance):
        known_encoding = np.random.rand(128).astype(np.float64)
        detected_encoding1 = np.random.rand(128).astype(np.float64)
        detected_encoding2 = np.random.rand(128).astype(np.float64)
        
        mock_distance.side_effect = [
            np.array([0.3]),  # First face - match
            np.array([0.8])   # Second face - no match
        ]
        
        with patch('operations.f_recognition.Video.__init__', lambda x: None):
            recognition = Recognition()
            recognition.face_encodings = [detected_encoding1, detected_encoding2]
            recognition.face_locations = [(10, 20, 30, 40), (50, 60, 70, 80)]
            recognition.known_faces = [known_encoding]
            recognition.known_names = ["João"]
            
            with patch.object(recognition, 'draw_boxes') as mock_draw:
                recognition.compare_faces()
                
                # Should draw for both faces
                assert mock_draw.call_count == 2
