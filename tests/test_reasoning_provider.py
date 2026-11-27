"""Verify the real SDK's URL construction without making provider requests."""
import json

import httpx
import openai
import pytest

from src.reasoning.reasoning_accident import (
    DEFAULT_MODEL,
    OPENROUTER_BASE_URL,
    _resolve_provider,
    analyze_accident,
)

FACTS = {
    'summary': 'Validation only',
    'road_type': 'unknown',
    'traffic_control': 'unknown',
    'vehicles': [],
    'impact': '',
    'behaviors': [],
    'unknowns': [],
    'relevant_sections': [],
    'queries': [],
}


def _mock_client(monkeypatch, handler):
    factory = openai.OpenAI
    monkeypatch.setattr(openai, 'OpenAI', lambda **kw: factory(
        **kw, http_client=httpx.Client(transport=httpx.MockTransport(handler))))


@pytest.mark.parametrize('base_url,expected_url,expected_model', [
    (OPENROUTER_BASE_URL, f'{OPENROUTER_BASE_URL}/chat/completions', DEFAULT_MODEL),
    (f' {OPENROUTER_BASE_URL}/chat/completions/ ', f'{OPENROUTER_BASE_URL}/chat/completions', DEFAULT_MODEL),
    ('https://api.groq.com/openai/v1/chat/completions', 'https://api.groq.com/openai/v1/chat/completions', DEFAULT_MODEL),
    ('https://provider.invalid/custom/v1/', 'https://provider.invalid/custom/v1/chat/completions', DEFAULT_MODEL),
])
def test_sdk_requests_chat_endpoint_exactly_once(monkeypatch, base_url, expected_url, expected_model):
    requests = []
    report = {'overall_assessment': 'No incident evidence supplied.'}

    def handler(request):
        requests.append(request)
        assert str(request.url) == expected_url
        payload = json.loads(request.content)
        assert payload['model'] == expected_model
        assert payload['response_format'] == {'type': 'json_object'}
        content = FACTS if len(requests) == 1 else report
        return httpx.Response(200, json={'choices': [{'message': {'content': json.dumps(content)}}]})

    _mock_client(monkeypatch, handler)
    assert analyze_accident('Validation only', {}, [], api_key='test-key', base_url=base_url) == report
    # One call extracts facts, the second performs the fault analysis.
    assert len(requests) == 2


def test_provider_resolution_preserves_explicit_models_and_matches_exact_host():
    assert _resolve_provider('sk-or-v1-test', '', 'anthropic/test') == (
        OPENROUTER_BASE_URL, 'anthropic/test')
    # With no base URL the default provider is OpenRouter.
    assert _resolve_provider('test', '', 'custom') == (
        OPENROUTER_BASE_URL, 'openai/custom')
    assert _resolve_provider('test', 'https://provider.invalid/openrouter.ai/v1', 'custom') == (
        'https://provider.invalid/openrouter.ai/v1', 'custom')
    assert _resolve_provider('test', OPENROUTER_BASE_URL, 'gpt-oss-120b') == (
        OPENROUTER_BASE_URL, 'openai/gpt-oss-120b')
    assert _resolve_provider('test', 'https://api.groq.com/openai/v1', 'gpt-oss-120b') == (
        'https://api.groq.com/openai/v1', 'openai/gpt-oss-120b')
    assert _resolve_provider('gsk_test', '', 'gpt-oss-120b') == (
        OPENROUTER_BASE_URL, 'openai/gpt-oss-120b')


def test_404_reports_configuration_error_without_exposing_credentials(monkeypatch):
    def handler(request):
        return httpx.Response(404, json={'error': {'message': 'Not Found', 'code': 404}})

    _mock_client(monkeypatch, handler)
    with pytest.raises(RuntimeError, match='Verify OPENAI_BASE_URL') as error:
        analyze_accident('Validation only', {}, [], api_key='secret-test-key', base_url='https://provider.invalid/v1')
    assert 'REASONING_MODEL' in str(error.value)
    assert 'secret-test-key' not in str(error.value)


def test_finish_reason_length_reports_truncation_actionably(monkeypatch):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(200, json={
                'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(FACTS)}}]
            })
        assert requests[-1]['max_tokens'] == 5000
        return httpx.Response(200, json={
            'choices': [{
                'finish_reason': 'length',
                'message': {'content': '{"overall_assessment": "cut off mid-sentence'},
            }]
        })

    _mock_client(monkeypatch, handler)
    with pytest.raises(RuntimeError, match='output was truncated because it reached max_tokens') as error:
        analyze_accident('Validation only', {}, [], api_key='test-key', max_tokens=5000)
    assert 'REASONING_MAX_TOKENS' in str(error.value)


def test_truncated_fact_extraction_falls_back_to_raw_evidence(monkeypatch):
    requests = []
    report = {'overall_assessment': 'Analysis continued from raw evidence.'}

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            assert requests[-1]['max_tokens'] == 1500
            return httpx.Response(200, json={
                'choices': [{'finish_reason': 'length', 'message': {'content': ''}}]
            })
        assert requests[-1]['max_tokens'] == 4096
        return httpx.Response(200, json={
            'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(report)}}]
        })

    _mock_client(monkeypatch, handler)
    assert analyze_accident(
        'Validation only',
        {},
        [],
        api_key='test-key',
        max_tokens=4096,
        fact_max_tokens=1500,
    ) == report
    assert len(requests) == 2


def test_unterminated_string_reports_truncation_actionably(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(200, json={
                'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(FACTS)}}]
            })
        return httpx.Response(200, json={
            'choices': [{
                'finish_reason': 'stop',
                'message': {'content': '{"overall_assessment": "unterminated string without closing quote'},
            }]
        })

    _mock_client(monkeypatch, handler)
    with pytest.raises(RuntimeError, match='output was truncated') as error:
        analyze_accident('Validation only', {}, [], api_key='test-key')
    assert 'REASONING_MAX_TOKENS' in str(error.value)
