"""
Unit tests for base/api.py.
Each test validates a single behavior (AAA pattern).
"""

from unittest.mock import Mock

import numpy as np
import requests

from base.api import APIRequest
from utils import defaults_vars as dv


class TestAPIRequestInit:
    """Tests for APIRequest class initialization."""

    def test_should_set_base_endpoint_when_no_arguments(self):
        # Arrange & Act
        api = APIRequest()

        # Assert
        assert api.endpoint == dv.API
        assert api.base_endpoint == dv.API
        assert api.request == requests

    def test_should_concatenate_endpoint_when_provided(self):
        # Arrange & Act
        api = APIRequest(endpoint="core/user/")

        # Assert
        assert api.endpoint == dv.API + "core/user/"
        assert api.base_endpoint == dv.API + "core/user/"

    def test_should_set_params_on_endpoint_when_provided(self):
        # Arrange & Act
        api = APIRequest(endpoint="core/user/", params="id=1")

        # Assert
        assert api.endpoint == f"{dv.API}core/user/?id=1"


class TestAPIRequestClearParams:
    """Tests for clear_params method."""

    def test_should_remove_params_and_restore_base_endpoint(self):
        # Arrange
        api = APIRequest(endpoint="core/user/", params="id=1")

        # Act
        api.clear_params()

        # Assert
        assert api.endpoint == dv.API + "core/user/"


class TestAPIRequestCheckUserExists:
    """Tests for check_user_exists method."""

    def test_should_return_user_when_exists_in_results(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"results": [{"id": 1, "username": "joao"}]}
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.check_user_exists("joao")

        # Assert
        assert result == {"id": 1, "username": "joao"}

    def test_should_return_none_when_user_does_not_exist(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"results": []}
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.check_user_exists("inexistente")

        # Assert
        assert result is None

    def test_should_return_none_when_timeout(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.request = Mock()
        api.request.get.side_effect = requests.exceptions.Timeout("Timeout")

        # Act
        result = api.check_user_exists("joao")

        # Assert
        assert result is None

    def test_should_return_none_when_connection_error(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.request = Mock()
        api.request.get.side_effect = requests.exceptions.ConnectionError("Erro")

        # Act
        result = api.check_user_exists("joao")

        # Assert
        assert result is None

    def test_should_return_user_when_dict_has_id_directly(self):
        # Arrange - data dict with id but no results list (line 37)
        api = APIRequest(endpoint="core/user/")
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"id": 1, "username": "joao"}
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.check_user_exists("joao")

        # Assert
        assert result == {"id": 1, "username": "joao"}

    def test_should_return_user_when_dict_username_matches(self):
        # Arrange - data dict with username match, no id (line 37)
        api = APIRequest(endpoint="core/user/")
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"username": "joao"}
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.check_user_exists("joao")

        # Assert
        assert result == {"username": "joao"}

    def test_should_return_user_when_results_empty_but_data_has_id(self):
        # Arrange - results=[] but data has id (covers line 38: data.get('id') branch)
        api = APIRequest(endpoint="core/user/")
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"results": [], "id": 5, "username": "maria"}
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.check_user_exists("maria")

        # Assert
        assert result == {"results": [], "id": 5, "username": "maria"}

    def test_should_return_user_when_results_empty_username_matches_no_id(self):
        # Arrange - results=[], no id, username matches (covers line 38-39: username branch)
        api = APIRequest(endpoint="core/user/")
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"results": [], "username": "ana"}
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.check_user_exists("ana")

        # Assert
        assert result == {"results": [], "username": "ana"}

    def test_should_return_none_when_request_exception(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.request = Mock()
        api.request.get.side_effect = requests.exceptions.RequestException("Error")

        # Act
        result = api.check_user_exists("joao")

        # Assert
        assert result is None

    def test_should_return_none_when_json_raises_keyerror(self):
        # Arrange - response.json() or data access raises KeyError/TypeError
        api = APIRequest(endpoint="core/user/")
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.side_effect = KeyError("key")
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.check_user_exists("joao")

        # Assert
        assert result is None


class TestAPIRequestPostOrPatch:
    """Tests for post_or_patch_request method."""

    def test_should_return_true_when_post_success_201(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.check_user_exists = Mock(return_value=None)  # user does not exist -> POST
        mock_response = Mock()
        mock_response.status_code = 201
        mock_response.json.return_value = {"id": 1}
        api.request = Mock()
        api.request.post.return_value = mock_response

        payload = {"username": "joao", "email": "joao@test.com"}

        # Act
        result = api.post_or_patch_request(payload=payload, username="joao")

        # Assert
        assert result is True

    def test_should_return_true_when_patch_success_200(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.check_user_exists = Mock(return_value={"id": 1, "username": "joao"})
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"id": 1}
        api.request = Mock()
        api.request.patch.return_value = mock_response

        payload = {"username": "joao", "email": "joao@test.com"}

        # Act
        result = api.post_or_patch_request(payload=payload, username="joao")

        # Assert
        assert result is True

    def test_should_return_false_when_status_not_201_or_200(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.check_user_exists = Mock(return_value=None)
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.text = "Bad Request"
        api.request = Mock()
        api.request.post.return_value = mock_response

        payload = {"username": "joao"}

        # Act
        result = api.post_or_patch_request(payload=payload, username="joao")

        # Assert
        assert result is False

    def test_should_return_false_when_post_timeout(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.check_user_exists = Mock(return_value=None)
        api.request = Mock()
        api.request.post.side_effect = requests.exceptions.Timeout("Timeout")

        payload = {"username": "joao"}

        # Act
        result = api.post_or_patch_request(payload=payload, username="joao")

        # Assert
        assert result is False

    def test_should_return_false_when_username_none_and_absent_in_payload(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        mock_check = Mock()
        api.check_user_exists = mock_check
        payload = {"email": "test@test.com"}

        # Act
        result = api.post_or_patch_request(payload=payload, username=None)

        # Assert
        assert result is False
        mock_check.assert_not_called()

    def test_should_return_false_when_existing_user_has_no_id(self):
        # Arrange - existing_user exists but has no 'id' key (lines 71-72)
        api = APIRequest(endpoint="core/user/")
        api.check_user_exists = Mock(return_value={"username": "joao"})  # no id
        payload = {"username": "joao"}

        # Act
        result = api.post_or_patch_request(payload=payload, username="joao")

        # Assert
        assert result is False

    def test_should_return_false_when_patch_connection_error(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.check_user_exists = Mock(return_value={"id": 1, "username": "joao"})
        api.request = Mock()
        api.request.patch.side_effect = requests.exceptions.ConnectionError("Error")

        payload = {"username": "joao"}

        # Act
        result = api.post_or_patch_request(payload=payload, username="joao")

        # Assert
        assert result is False

    def test_should_return_false_when_post_request_exception(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.check_user_exists = Mock(return_value=None)
        api.request = Mock()
        api.request.post.side_effect = requests.exceptions.RequestException("Error")

        payload = {"username": "joao"}

        # Act
        result = api.post_or_patch_request(payload=payload, username="joao")

        # Assert
        assert result is False


class TestAPIRequestGetRequest:
    """Tests for get_request method."""

    def test_should_return_json_when_status_200(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        expected_data = {"results": []}
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = expected_data
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.get_request()

        # Assert
        assert result == expected_data

    def test_should_return_false_when_status_not_200(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        mock_response = Mock()
        mock_response.status_code = 500
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.get_request()

        # Assert
        assert result is False

    def test_should_return_false_when_timeout(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.request = Mock()
        api.request.get.side_effect = requests.exceptions.Timeout("Timeout")

        # Act
        result = api.get_request()

        # Assert
        assert result is False

    def test_should_return_false_when_connection_error(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.request = Mock()
        api.request.get.side_effect = requests.exceptions.ConnectionError("Error")

        # Act
        result = api.get_request()

        # Assert
        assert result is False

    def test_should_return_false_when_request_exception(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.request = Mock()
        api.request.get.side_effect = requests.exceptions.RequestException("Error")

        # Act
        result = api.get_request()

        # Assert
        assert result is False


class TestAPIRequestGetUsersWithFaces:
    """Tests for get_users_with_faces method."""

    def test_should_return_results_when_dict_has_results(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.get_request = Mock(return_value={"results": [{"id": 1, "username": "joao"}]})

        # Act
        result = api.get_users_with_faces()

        # Assert
        assert result == [{"id": 1, "username": "joao"}]

    def test_should_return_empty_list_when_get_fails(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.get_request = Mock(return_value=False)

        # Act
        result = api.get_users_with_faces()

        # Assert
        assert result == []

    def test_should_return_list_when_response_is_list(self):
        # Arrange
        api = APIRequest(endpoint="core/user/")
        api.get_request = Mock(return_value=[{"id": 1}, {"id": 2}])

        # Act
        result = api.get_users_with_faces()

        # Assert
        assert result == [{"id": 1}, {"id": 2}]

    def test_should_return_empty_list_when_dict_has_no_results_key(self):
        # Arrange - dict without "results" key (line 147)
        api = APIRequest(endpoint="core/user/")
        api.get_request = Mock(return_value={"count": 0})

        # Act
        result = api.get_users_with_faces()

        # Assert
        assert result == []


class TestAPIRequestSerializeEncoding:
    """Tests for serialize_encoding static method."""

    def test_should_serialize_numpy_array_to_list(self, sample_face_encoding):
        # Act
        result = APIRequest.serialize_encoding(sample_face_encoding)

        # Assert
        assert isinstance(result, list)
        assert len(result) == 128
        assert np.array_equal(result, sample_face_encoding.tolist())

    def test_should_return_list_unchanged_when_already_list(self):
        # Arrange
        encoding_list = [0.1, 0.2, 0.3] * 43

        # Act
        result = APIRequest.serialize_encoding(encoding_list)

        # Assert
        assert result == encoding_list

    def test_should_return_value_unchanged_when_not_numpy(self):
        # Arrange
        encoding_str = "test"

        # Act
        result = APIRequest.serialize_encoding(encoding_str)

        # Assert
        assert result == encoding_str


class TestAPIRequestGetUserByUsername:
    """Tests for get_user_by_username method."""

    def test_should_return_first_user_when_results_in_dict(self):
        # Arrange
        api = APIRequest()
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "count": 1,
            "results": [{"id": 1, "username": "joao", "email": "joao@example.com"}],
        }
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.get_user_by_username("joao")

        # Assert
        assert result == {"id": 1, "username": "joao", "email": "joao@example.com"}

    def test_should_return_none_when_results_is_empty_list(self):
        # Arrange
        api = APIRequest()
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"count": 0, "results": []}
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.get_user_by_username("inexistente")

        # Assert
        assert result is None

    def test_should_return_user_dict_when_returned_directly_without_results(self):
        # Arrange - direct user object: {"id": 1, "username": "joao"}
        api = APIRequest()
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 1,
            "username": "joao",
            "email": "joao@example.com",
        }
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.get_user_by_username("joao")

        # Assert
        assert result == {"id": 1, "username": "joao", "email": "joao@example.com"}

    def test_should_return_first_element_when_response_is_list(self):
        # Arrange
        api = APIRequest()
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = [{"id": 1, "username": "joao"}]
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.get_user_by_username("joao")

        # Assert
        assert result == {"id": 1, "username": "joao"}

    def test_should_return_none_when_response_is_empty_list(self):
        # Arrange
        api = APIRequest()
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = []
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.get_user_by_username("joao")

        # Assert
        assert result is None

    def test_should_return_none_when_status_not_200(self):
        # Arrange
        api = APIRequest()
        mock_response = Mock()
        mock_response.status_code = 404
        api.request = Mock()
        api.request.get.return_value = mock_response

        # Act
        result = api.get_user_by_username("joao")

        # Assert
        assert result is None

    def test_should_return_none_when_request_exception(self):
        # Arrange
        api = APIRequest()
        api.request = Mock()
        api.request.get.side_effect = requests.exceptions.RequestException("Network error")

        # Act
        result = api.get_user_by_username("joao")

        # Assert
        assert result is None
