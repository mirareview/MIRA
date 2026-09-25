import math
import os
from t2m_agent.providers.audio_windows import drop_empty_trailing_audio_windows
from typing import Any, Dict, List, Optional


DEFAULT_YES_FORMS = ["yes", "Yes", "YES", " yes", " Yes", " YES"]
DEFAULT_NO_FORMS = ["no", "No", "NO", " no", " No", " NO"]


def logsumexp(values: List[float]) -> float:
    max_value = max(values)
    return max_value + math.log(sum(math.exp(value - max_value) for value in values))


def token_ids_for(tokenizer: Any, forms: List[str]) -> List[int]:
    ids: List[int] = []
    for form in forms:
        encoded = tokenizer.encode(form, add_special_tokens=False)
        if len(encoded) == 1:
            ids.append(int(encoded[0]))
    return sorted(set(ids))


def mean(values: List[float]) -> Optional[float]:
    vals = [float(value) for value in values if value is not None]
    return (sum(vals) / len(vals)) if vals else None


class MusicFlamingoRubricScorer:
    """Direct yes/no rubric scorer using a loaded MusicFlamingo caption provider."""

    def __init__(
        self,
        caption_provider: Any,
        *,
        yes_forms: Optional[List[str]] = None,
        no_forms: Optional[List[str]] = None,
    ):
        if not hasattr(caption_provider, "_ensure_loaded"):
            raise TypeError(
                "MusicFlamingoRubricScorer requires MusicFlamingoCaptionProvider"
            )
        self.provider = caption_provider
        self.provider._ensure_loaded()
        self.processor = getattr(self.provider, "_processor", None)
        self.model = getattr(self.provider, "_model", None)
        if self.processor is None or self.model is None:
            raise RuntimeError("MusicFlamingo failed to load")
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.yes_ids = token_ids_for(tokenizer, yes_forms or DEFAULT_YES_FORMS)
        self.no_ids = token_ids_for(tokenizer, no_forms or DEFAULT_NO_FORMS)
        if not self.yes_ids or not self.no_ids:
            raise RuntimeError(
                f"Could not resolve yes/no token ids: yes={self.yes_ids}, no={self.no_ids}"
            )

    def score(
        self, audio_path: str, requirement: str, *, question_variant: str = "strict"
    ) -> Dict[str, Any]:
        import torch

        if question_variant == "listener_evidence":
            prompt = (
                "Listen carefully to the music and judge only what can be heard in the recording.\n"
                f'Claim: A listener can clearly hear the following musical property: "{requirement}".\n'
                "Is this claim supported by audible evidence? Reply with exactly one word: yes or no.\nReply:"
            )
        else:
            prompt = (
                "You are a strict music audio verifier. Listen to the audio and answer the question.\n"
                "Use only audible evidence. If the requirement is ambiguous, weak, only implied, "
                "or not clearly audible, answer no.\n"
                f'Question: Does the audio clearly satisfy this requirement: "{requirement}"?\n'
                "Answer with exactly one word: yes or no.\nAnswer:"
            )
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "audio", "path": os.path.abspath(audio_path)},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )
        inputs = drop_empty_trailing_audio_windows(inputs)
        inputs = inputs.to(self.model.device)
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is not None:
            for key, value in list(inputs.items()):
                if hasattr(value, "dtype") and getattr(
                    value.dtype, "is_floating_point", False
                ):
                    inputs[key] = value.to(dtype=model_dtype)
        with torch.no_grad():
            output = self.model(**inputs)
            logits = output.logits[0, -1].float().detach().cpu()
        yes_logit = logsumexp([float(logits[token_id]) for token_id in self.yes_ids])
        no_logit = logsumexp([float(logits[token_id]) for token_id in self.no_ids])
        p_yes = math.exp(yes_logit) / (math.exp(yes_logit) + math.exp(no_logit))
        return {
            "requirement": requirement,
            "p_yes": float(p_yes),
            "yes_logit": float(yes_logit),
            "no_logit": float(no_logit),
            "question_variant": question_variant,
        }

    def score_many(
        self,
        audio_path: str,
        requirements: List[str],
        *,
        pass_threshold: float,
        question_variant: str = "strict",
    ) -> Dict[str, Any]:
        checks: List[Dict[str, Any]] = []
        for requirement in requirements:
            row = self.score(audio_path, requirement, question_variant=question_variant)
            row["status"] = "pass" if float(row["p_yes"]) >= pass_threshold else "fail"
            checks.append(row)

        scores = [float(row["p_yes"]) for row in checks]
        passed = [str(row["requirement"]) for row in checks if row["status"] == "pass"]
        failed = [str(row["requirement"]) for row in checks if row["status"] != "pass"]
        score = mean(scores)
        return {
            "score": float(score) if score is not None else 0.0,
            "passed": passed,
            "failed": failed,
            "checks": checks,
            "summary": _summarize_checks(checks, pass_threshold),
            "pass_threshold": pass_threshold,
        }

    def explain_requirement(
        self, audio_path: str, requirement: str, *, max_new_tokens: int = 128
    ) -> str:
        prompt = (
            "You are a concise music-audio critic helping improve a text-to-music prompt.\n"
            "Listen only to the audio. Do not assume the prompt succeeded.\n"
            f'Requirement: "{requirement}"\n'
            "Return 2 short lines:\n"
            "Audible gap: what is missing, weak, or contradicted.\n"
            "Next cue: one natural musical phrase that could make this more audible."
        )
        return self._generate_text(audio_path, prompt, max_new_tokens=max_new_tokens)

    def explain_failures(
        self, audio_path: str, checks: List[Dict[str, Any]], *, max_items: int = 2
    ) -> List[Dict[str, Any]]:
        failures = [row for row in checks if row.get("status") != "pass"]
        failures.sort(key=lambda row: float(row.get("p_yes", 0.0)))
        out: List[Dict[str, Any]] = []
        for row in failures[: max(0, int(max_items))]:
            requirement = str(row.get("requirement") or "").strip()
            if not requirement:
                continue
            try:
                explanation = self.explain_requirement(audio_path, requirement)
            except Exception as exc:
                explanation = f"Targeted MusicFlamingo QA failed: {exc}"
            out.append(
                {
                    "requirement": requirement,
                    "p_yes": float(row.get("p_yes", 0.0)),
                    "status": row.get("status", "fail"),
                    "qa": explanation.strip(),
                }
            )
        return out

    def _generate_text(
        self, audio_path: str, prompt: str, *, max_new_tokens: int
    ) -> str:
        import torch

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "audio", "path": os.path.abspath(audio_path)},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )
        inputs = inputs.to(self.model.device)
        model_dtype = getattr(self.model, "dtype", None)
        if model_dtype is not None:
            for key, value in list(inputs.items()):
                if hasattr(value, "dtype") and getattr(
                    value.dtype, "is_floating_point", False
                ):
                    inputs[key] = value.to(dtype=model_dtype)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        prompt_len = inputs.input_ids.shape[1]
        decoded = self.processor.batch_decode(
            outputs[:, prompt_len:], skip_special_tokens=True
        )
        return (decoded[0] if decoded else "").strip()


def _summarize_checks(checks: List[Dict[str, Any]], pass_threshold: float) -> str:
    failed = [row for row in checks if row.get("status") != "pass"]
    if not failed:
        return f"MusicFlamingo soft judge marked every requirement above threshold {pass_threshold:.2f}."
    failed_sorted = sorted(failed, key=lambda row: float(row.get("p_yes", 0.0)))
    lowest = [
        f"{row.get('requirement')} (p_yes={float(row.get('p_yes', 0.0)):.3f})"
        for row in failed_sorted[:5]
    ]
    return (
        f"MusicFlamingo soft judge found {len(failed)} requirement(s) below threshold "
        f"{pass_threshold:.2f}. Lowest confidence failures: " + "; ".join(lowest)
    )
