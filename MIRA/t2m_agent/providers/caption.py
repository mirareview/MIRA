import json
import os
import re
from typing import Any, Dict, List, Optional

CAPTION_STRUCTURER_TEMPLATE = 'You are a strict audio-caption post-processor.\nConvert the raw audio caption into ONLY a JSON object with keys:\n- requirement_checks: array of objects, one per requirement in the checklist:\n  {{"requirement":"...", "status":"pass|fail|uncertain", "evidence":"short evidence from caption"}}\n- tempo_bpm, tempo_confidence\n- key, key_confidence\n- time_signature, time_signature_confidence\n- is_instrumental\n- vocals\n- instrumentation\n- structure\n- mix_notes\n- summary\n\nRules:\n1. Cover every requirement from checklist exactly once.\n2. If evidence is insufficient, use uncertain.\n3. Output JSON only.\n\nRequirement checklist:\n{requirements_json}\n\nRaw audio caption:\n{raw_caption}\n'
DEFAULT_MUSICFLAMINGO_PROMPT = "Describe this music track in full detail. Cover genre, tempo, key, instrumentation, structure, vocal presence, production style, mix traits, and overall mood. Be concrete and evidence-based."
REQUIREMENT_AUDIT_PROMPT = 'After the overall description, perform a strict Requirement Audit.\nFor EACH requirement below, answer in this exact plain-text style:\n\n1. Requirement: <copy the requirement>\n   Status: Heard clearly / Not clearly heard / Contradicted\n   Evidence: <one short audible cue from the audio>\n\nRules for the audit:\n- Only write "Heard clearly" if the audio itself clearly supports the requirement.\n- Do NOT confirm a requirement just because it appears in the prompt.\n- Do NOT copy the requirement as evidence; describe what is audible.\n- If evidence is weak, ambiguous, only implied, or not mentioned, write "Not clearly heard".\n- If the audio appears to do the opposite, write "Contradicted".\n- Prefer false negatives over unsupported positives.\n\nRequirements:\n{requirements_text}\n'
CAPTION_JSON_REPAIR_TEMPLATE = 'You are repairing malformed JSON.\nReturn ONLY a valid JSON object.\n\nSchema requirements:\n- requirement_checks: array of objects, one per requirement in the checklist:\n  {{"requirement":"...", "status":"pass|fail|uncertain", "evidence":"short evidence from caption"}}\n- tempo_bpm, tempo_confidence\n- key, key_confidence\n- time_signature, time_signature_confidence\n- is_instrumental\n- vocals\n- instrumentation\n- structure\n- mix_notes\n- summary\n\nRules:\n1. Keep the original meaning whenever possible.\n2. Fix syntax only as needed to produce valid JSON.\n3. Ensure every checklist requirement appears exactly once in requirement_checks.\n4. Output JSON only.\n\nRequirement checklist:\n{requirements_json}\n\nMalformed JSON:\n{broken_json}\n'


class MusicFlamingoCaptionProvider:
    """Local Music Flamingo caption provider via Hugging Face Transformers."""

    def __init__(
        self,
        model_id: str = "models/music_flamingo",
        device_map: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.2,
        top_p: float = 0.9,
        attn_implementation: str = "",
        prompt_template: str = DEFAULT_MUSICFLAMINGO_PROMPT,
        text_provider: Optional[Any] = None,
        verbose: bool = True,
    ):
        self.model_id = model_id
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.max_new_tokens = int(max_new_tokens)
        self.do_sample = bool(do_sample)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.attn_implementation = attn_implementation.strip()
        self.prompt_template = prompt_template.strip() or DEFAULT_MUSICFLAMINGO_PROMPT
        self.text_provider = text_provider
        self.verbose = bool(verbose)
        self._processor = None
        self._model = None
        self._model_class_name = ""
        self.last_raw_caption = ""
        self.last_structured_caption = ""

    def _resolve_torch_dtype(self):
        import torch

        dtype_name = (self.torch_dtype or "auto").strip().lower()
        if dtype_name in {"", "auto"}:
            return "auto"
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if dtype_name not in mapping:
            raise ValueError(
                f"Unsupported MUSICFLAMINGO_TORCH_DTYPE: {self.torch_dtype}"
            )
        return mapping[dtype_name]

    def _resolve_model_class(self):
        import transformers

        preferred = (
            "MusicFlamingoForConditionalGeneration"
            if "music-flamingo-2601" in self.model_id.lower()
            or "music_flamingo" in self.model_id.lower()
            else "AudioFlamingo3ForConditionalGeneration"
        )
        for name in (
            preferred,
            "MusicFlamingoForConditionalGeneration",
            "AudioFlamingo3ForConditionalGeneration",
        ):
            model_cls = getattr(transformers, name, None)
            if model_cls is not None:
                self._model_class_name = name
                return model_cls
        raise ImportError(
            "MusicFlamingoForConditionalGeneration/AudioFlamingo3ForConditionalGeneration is not available in the current transformers install. Install or activate a transformers build that supports nvidia/music-flamingo-2601-hf before running CAPTION_PROVIDER=flamingo."
        )

    def _ensure_loaded(self) -> None:
        if self._processor is not None and self._model is not None:
            return
        from transformers import AutoProcessor

        model_cls = self._resolve_model_class()
        kwargs: Dict[str, Any] = {"device_map": self.device_map}
        dtype = self._resolve_torch_dtype()
        if dtype != "auto":
            kwargs["torch_dtype"] = dtype
        if self.attn_implementation:
            kwargs["attn_implementation"] = self.attn_implementation
        if self.verbose:
            print(
                f"    [MusicFlamingo] loading model={self.model_id} class={self._model_class_name}",
                flush=True,
            )
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = model_cls.from_pretrained(self.model_id, **kwargs)

    def _build_prompt(self, requirements: Optional[List[str]]) -> str:
        reqs = [str(req).strip() for req in requirements or [] if str(req).strip()]
        if not reqs:
            return self.prompt_template
        req_text = "\n".join((f"- {req}" for req in reqs))
        return f"{self.prompt_template}\n\n{REQUIREMENT_AUDIT_PROMPT.format(requirements_text=req_text)}"

    def _generate_raw_caption(
        self, audio_path: str, requirements: Optional[List[str]]
    ) -> str:
        if not audio_path or not os.path.isfile(audio_path):
            raise ValueError("MusicFlamingo requires a local audio_path")
        self._ensure_loaded()
        assert self._processor is not None
        assert self._model is not None
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self._build_prompt(requirements)},
                    {"type": "audio", "path": os.path.abspath(audio_path)},
                ],
            }
        ]
        inputs = self._processor.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=True, return_dict=True
        )
        inputs = inputs.to(self._model.device)
        model_dtype = getattr(self._model, "dtype", None)
        if model_dtype is not None:
            for key, value in list(inputs.items()):
                if hasattr(value, "dtype") and getattr(
                    value.dtype, "is_floating_point", False
                ):
                    inputs[key] = value.to(dtype=model_dtype)
        kwargs: Dict[str, Any] = {"max_new_tokens": self.max_new_tokens}
        if self.do_sample:
            kwargs.update(
                {
                    "do_sample": True,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                }
            )
        if self.verbose:
            print(
                f"    [MusicFlamingo] generating caption model={self.model_id}",
                flush=True,
            )
        outputs = self._model.generate(**inputs, **kwargs)
        prompt_len = inputs.input_ids.shape[1]
        decoded = self._processor.batch_decode(
            outputs[:, prompt_len:], skip_special_tokens=True
        )
        return (decoded[0] if decoded else "").strip()

    @staticmethod
    def _extract_json_object(text: str) -> Dict[str, Any]:
        text = (text or "").strip()
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            pass
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return {}
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else {}

    @staticmethod
    def _validate_structured(raw_text: str, requirements: List[str]) -> str:
        obj = MusicFlamingoCaptionProvider._extract_json_object(raw_text)
        checks = obj.get("requirement_checks")
        if not isinstance(checks, list):
            raise ValueError("missing requirement_checks")
        reqs = [str(x).strip() for x in requirements if str(x).strip()]
        seen = [
            str(row.get("requirement") or "").strip()
            for row in checks
            if isinstance(row, dict)
        ]
        if set(seen) != set(reqs):
            raise ValueError("requirement coverage mismatch")
        return json.dumps(obj, ensure_ascii=False)

    @staticmethod
    def _coerce_json_object_text(text: str) -> str:
        text = (
            (text or "").strip().replace("“", '"').replace("”", '"').replace("’", "'")
        )
        try:
            obj = MusicFlamingoCaptionProvider._extract_json_object(text)
            if obj:
                return json.dumps(obj, ensure_ascii=False)
        except Exception:
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return text[start : end + 1]
        raise ValueError("caption response is not JSON")

    def audio_caption(
        self,
        audio_path: str,
        audio_format: str = "wav",
        audio_url: Optional[str] = None,
        requirements: Optional[List[str]] = None,
    ) -> str:
        del audio_format, audio_url
        raw_caption = self._generate_raw_caption(audio_path, requirements=requirements)
        if not raw_caption:
            raise RuntimeError("MusicFlamingo returned empty caption")
        self.last_raw_caption = raw_caption
        self.last_structured_caption = ""
        requirements_list = requirements or []
        if not requirements_list:
            return raw_caption
        if self.text_provider is None:
            return raw_caption
        req_text = json.dumps(requirements_list, ensure_ascii=False)
        struct_raw = self.text_provider.text_complete(
            CAPTION_STRUCTURER_TEMPLATE.format(
                requirements_json=req_text, raw_caption=raw_caption
            ),
            temperature=0.0,
        )
        try:
            structured = MusicFlamingoCaptionProvider._validate_structured(
                struct_raw, requirements_list
            )
            self.last_structured_caption = structured
            return structured
        except Exception:
            broken = self._coerce_json_object_text(struct_raw)
            repaired = self.text_provider.text_complete(
                CAPTION_JSON_REPAIR_TEMPLATE.format(
                    requirements_json=req_text, broken_json=broken
                ),
                temperature=0.0,
            )
            structured = MusicFlamingoCaptionProvider._validate_structured(
                repaired, requirements_list
            )
            self.last_structured_caption = structured
            return structured
