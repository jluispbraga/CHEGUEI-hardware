"""
Unit tests for base/api.py.
Each test validates a single behavior (AAA pattern).
"""

import importlib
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


class TestBuildAuthHeaders:
    """Tests for the service-token headers in utils/defaults_vars.py."""

    def test_should_add_token_authorization_when_token_set(self):
        # Act
        headers = dv.build_auth_headers("abc123")

        # Assert
        assert headers["Authorization"] == "Token abc123"
        assert headers["Content-Type"] == "application/json"

    def test_should_omit_authorization_when_token_empty(self):
        # Act
        headers = dv.build_auth_headers("")

        # Assert
        assert "Authorization" not in headers

    def test_should_not_mutate_json_headers(self):
        # Act
        dv.build_auth_headers("abc123")

        # Assert
        assert "Authorization" not in dv.JSON_HEADERS

    def test_should_read_token_from_env_on_import(self, monkeypatch):
        # Arrange
        monkeypatch.setenv("HARDWARE_SERVICE_TOKEN", "  env-token  ")

        try:
            # Act
            reloaded = importlib.reload(dv)

            # Assert
            assert reloaded.HARDWARE_SERVICE_TOKEN == "env-token"
            for headers in (reloaded.GET_HEADERS, reloaded.POST_HEADERS, reloaded.PATCH_HEADERS):
                assert headers["Authorization"] == "Token env-token"
        finally:
            monkeypatch.undo()
            importlib.reload(dv)

    def test_should_keep_beat_headers_without_token(self, monkeypatch):
        # Arrange - invalid tokens make DRF reject even AllowAny routes
        monkeypatch.setenv("HARDWARE_SERVICE_TOKEN", "env-token")
        monkeypatch.setenv("HARDWARE_API_KEY", "device-key")

        try:
            # Act
            reloaded = importlib.reload(dv)

            # Assert
            assert "Authorization" not in reloaded.BEAT_HEADERS
            assert reloaded.BEAT_HEADERS["X-Hardware-Api-Key"] == "device-key"
        finally:
            monkeypatch.undo()
            importlib.reload(dv)


class TestAPIRequestSendsServiceToken:
    """Ensures every authenticated call uses the token-bearing headers."""

    TOKEN_HEADERS = {"Accept": "application/json", "Authorization": "Token svc"}

    def _api_with_mock(self, monkeypatch, status_code=200, json_value=None):
        monkeypatch.setattr(dv, "GET_HEADERS", self.TOKEN_HEADERS)
        monkeypatch.setattr(dv, "POST_HEADERS", self.TOKEN_HEADERS)
        monkeypatch.setattr(dv, "PATCH_HEADERS", self.TOKEN_HEADERS)
        api = APIRequest(endpoint="core/user/")
        mock_response = Mock()
        mock_response.status_code = status_code
        mock_response.json.return_value = json_value if json_value is not None else {"results": []}
        api.request = Mock()
        api.request.get.return_value = mock_response
        api.request.post.return_value = mock_response
        api.request.patch.return_value = mock_response
        return api

    def test_get_request_sends_token(self, monkeypatch):
        # Arrange
        api = self._api_with_mock(monkeypatch)

        # Act
        api.get_request()

        # Assert
        assert api.request.get.call_args.kwargs["headers"] == self.TOKEN_HEADERS

    def test_get_enterprises_sends_token(self, monkeypatch):
        # Arrange
        api = self._api_with_mock(monkeypatch)

        # Act
        api.get_enterprises()

        # Assert
        assert api.request.get.call_args.kwargs["headers"] == self.TOKEN_HEADERS

    def test_get_user_by_username_sends_token(self, monkeypatch):
        # Arrange
        api = self._api_with_mock(monkeypatch)

        # Act
        api.get_user_by_username("joao")

        # Assert
        assert api.request.get.call_args.kwargs["headers"] == self.TOKEN_HEADERS

    def test_post_user_sends_token(self, monkeypatch):
        # Arrange
        api = self._api_with_mock(monkeypatch, status_code=201, json_value={"id": 1})
        api.check_user_exists = Mock(return_value=None)

        # Act
        api.post_or_patch_request(payload={"username": "joao"}, username="joao")

        # Assert
        assert api.request.post.call_args.kwargs["headers"] == self.TOKEN_HEADERS

    def test_patch_user_sends_token(self, monkeypatch):
        # Arrange
        api = self._api_with_mock(monkeypatch, json_value={"id": 1})
        api.check_user_exists = Mock(return_value={"id": 1, "username": "joao"})

        # Act
        api.post_or_patch_request(payload={"username": "joao"}, username="joao")

        # Assert
        assert api.request.patch.call_args.kwargs["headers"] == self.TOKEN_HEADERS

    def test_create_employee_sends_token_on_check_and_post(self, monkeypatch):
        # Arrange
        api = self._api_with_mock(monkeypatch, status_code=201, json_value={"id": 7})
        api.request.get.return_value = Mock(status_code=200, json=Mock(return_value={"results": []}))

        # Act
        result = api.create_employee(user_id=1, enterprise_id=2)

        # Assert
        assert result is True
        assert api.request.get.call_args.kwargs["headers"] == self.TOKEN_HEADERS
        assert api.request.post.call_args.kwargs["headers"] == self.TOKEN_HEADERS

    def test_register_beat_does_not_send_token(self, monkeypatch):
        # Arrange
        api = self._api_with_mock(monkeypatch, json_value={"beat_type": "in"})

        # Act
        api.register_beat("joao")

        # Assert
        assert "Authorization" not in api.request.post.call_args.kwargs["headers"]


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


class TestApiUrlFromEnvironment:
    """The API address comes from CHEGUEI_API_URL, with a local default."""

    def test_should_use_environment_url_with_single_trailing_slash(self, monkeypatch):
        monkeypatch.setenv("CHEGUEI_API_URL", "https://api.exemplo.com/api///")
        try:
            assert importlib.reload(dv).API == "https://api.exemplo.com/api/"
        finally:
            monkeypatch.delenv("CHEGUEI_API_URL")
            importlib.reload(dv)

    def test_should_default_to_local_api(self, monkeypatch):
        monkeypatch.delenv("CHEGUEI_API_URL", raising=False)
        assert importlib.reload(dv).API == "http://127.0.0.1:8000/api/"
