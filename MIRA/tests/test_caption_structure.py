import json
import pytest
from t2m_agent.providers.caption import MusicFlamingoCaptionProvider


def test_structured_caption_and_json_repair_without_model_loading():
    responses = iter(
        [
            '{"summary": "soft piano"}',
            '```json\n{"requirement_checks": [{"requirement": "piano", "status": "pass", "evidence": "piano notes"}]}\n```',
        ]
    )

    class Text:
        def text_complete(self, *args, **kwargs):
            return next(responses)

    provider = MusicFlamingoCaptionProvider(text_provider=Text())
    provider._generate_raw_caption = lambda *args, **kwargs: "Soft piano notes."
    result = json.loads(provider.audio_caption("unused.wav", requirements=["piano"]))
    assert result["requirement_checks"][0]["status"] == "pass"
    assert provider.last_raw_caption == "Soft piano notes."
    with pytest.raises(ValueError, match="coverage"):
        provider._validate_structured(json.dumps(result), ["drums"])
