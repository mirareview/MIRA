import json
import shutil
import copy
import hashlib
from typing import Any, Dict, List
from t2m_agent.config import AppConfig
from t2m_agent.intent.controls import (
    guess_vocal_intent,
    normalize_optional_text,
    resolve_generation_controls,
)
from t2m_agent.intent.requirements import RequirementAnalyzer, requirement_texts
from t2m_agent.optimizer.lyrics import LyricsGenerator
from t2m_agent.optimizer.memory import (
    build_refine_targets,
    default_memory,
    ensure_memory,
    recent_experience_notes,
    update_locked_repair_phrases,
    update_memory,
)
from t2m_agent.optimizer.musicflamingo_scorer import MusicFlamingoRubricScorer
from t2m_agent.optimizer.repair import PromptRepairer, render_prompt_for_log
from t2m_agent.optimizer.selector import select_adaptive_beam_rounds, select_best_round
from t2m_agent.optimizer.tree_memory import (
    build_layer_contrast_views,
    default_tree_memory,
    record_tree_node,
)
from t2m_agent.schemas import PromptState
from t2m_agent.storage.run_writer import RunWriter, sanitize_id
from t2m_agent.tools.loop import AnthropicToolLoop


class OptimizationRunner:

    def __init__(
        self,
        *,
        config: AppConfig,
        text_provider: Any,
        music_provider: Any,
        caption_provider: Any,
        tool_loop: AnthropicToolLoop | None = None,
    ):
        self.config = config
        self.text = text_provider
        self.music = music_provider
        self.caption = caption_provider
        self.tool_loop = tool_loop
        self.requirements = RequirementAnalyzer(text_provider)
        self.lyrics_generator = LyricsGenerator(text_provider)
        self.repairer = PromptRepairer(text_provider)
        self._mf_rubric_scorer: MusicFlamingoRubricScorer | None = None

    def run_item(
        self, item: Dict[str, Any], item_idx: int, writer: RunWriter
    ) -> Dict[str, Any]:
        item_id = sanitize_id(str(item.get("id", "")), f"item_{item_idx:04d}")
        item_dir = writer.item_dir(item_id)
        raw_prompt = str(item.get("prompt", "")).strip()
        if not raw_prompt:
            raise ValueError(f"empty prompt for {item_id}")
        prompt_tool_trace: Dict[str, Any] = {
            "enabled": bool(self.tool_loop),
            "augmented": False,
            "original_prompt": raw_prompt,
            "augmented_prompt": raw_prompt,
        }
        original_prompt = raw_prompt
        if self.tool_loop is not None and self.config.tools.enabled:
            context = item.get("prompt_tools_context", {})
            context = dict(context) if isinstance(context, dict) else {}
            for key in (
                "reference_audio_path",
                "reference_audio_paths",
                "audio_reference_path",
                "audio_reference_paths",
            ):
                if key in item and key not in context:
                    context[key] = item[key]
            prompt_tool_trace = self.tool_loop.run(raw_prompt, context=context)
            candidate = str(prompt_tool_trace.get("augmented_prompt") or "").strip()
            if candidate:
                original_prompt = candidate
        (item_dir / "original_prompt.txt").write_text(
            raw_prompt + "\n", encoding="utf-8"
        )
        if original_prompt != raw_prompt:
            (item_dir / "augmented_prompt.txt").write_text(
                original_prompt + "\n", encoding="utf-8"
            )
        (item_dir / "prompt_tool_trace.json").write_text(
            json.dumps(prompt_tool_trace, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        agent_loop_mode = self.config.run.agent_loop_mode
        if agent_loop_mode not in {
            "adaptive_beam",
            "adaptive_beam_fixedseed",
        } or self.config.run.max_rounds not in {3, 9}:
            raise ValueError(
                "MIRA requires budget 3 or 9 and a supported backend seed policy"
            )
        requirements_structured = self.requirements.decompose(original_prompt)
        reqs = requirement_texts(requirements_structured)
        (item_dir / "requirements.json").write_text(
            json.dumps(reqs, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (item_dir / "requirements_structured.json").write_text(
            json.dumps(
                [row.to_dict() for row in requirements_structured],
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        base_prompt = " ".join(original_prompt.split())
        base_lyrics = normalize_optional_text(item.get("lyrics", ""))
        vocal_guess = guess_vocal_intent(base_prompt)
        if base_lyrics:
            vocal_mode = "vocal"
        elif vocal_guess is True:
            vocal_mode = "instrumental"
        elif vocal_guess is False:
            vocal_mode = "vocal"
        else:
            vocal_mode = "auto"
        state = PromptState(
            base_music_prompt=base_prompt,
            music_prompt=base_prompt,
            lyrics_block=base_lyrics,
            vocal_mode=vocal_mode,
        )
        freeze_lyrics = bool(item.get("freeze_lyrics", False))
        allow_lyrics_block = bool(base_lyrics) and (not freeze_lyrics)
        explicit_generation_seed = item.get("generation_seed")
        if explicit_generation_seed is not None and (
            type(explicit_generation_seed) is not int
            or not 0 <= explicit_generation_seed < 2**63
        ):
            raise ValueError("generation_seed must be an integer in [0, 2**63)")
        best_gate_score = float("-inf")
        best_gate_round = 0
        memory = ensure_memory(default_memory(reqs), reqs)
        (item_dir / "item_memory.json").write_text(
            json.dumps(memory, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        rounds: List[Dict[str, Any]] = []
        dimensions = {}
        if dimensions:
            (item_dir / "dimensions.json").write_text(
                json.dumps(dimensions, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        optimizer_judge = self.config.run.optimizer_judge
        if optimizer_judge not in {"musicflamingo_soft"}:
            raise ValueError(f"Unsupported OPTIMIZER_JUDGE: {optimizer_judge}")
        use_adaptive_fixedseed = (
            agent_loop_mode == "adaptive_beam_fixedseed"
            and True
            and (self.config.run.max_rounds >= 2)
        )
        use_tree_contrastive_memory = self.config.run.item_memory
        if use_adaptive_fixedseed and (
            not bool(getattr(self.music, "supports_seed_control", False))
        ):
            raise ValueError(
                f"{agent_loop_mode} requires a music provider with deterministic seed control"
            )
        adaptive_pending: List[Dict[str, Any]] = []
        adaptive_phase = "root"
        adaptive_states: Dict[int, PromptState] = {}
        adaptive_memories: Dict[int, Dict[str, Any]] = {}
        adaptive_fixed_seed = (
            explicit_generation_seed
            if explicit_generation_seed is not None
            else _stable_seed(item_id, "adaptive_beam_fixedseed")
        )
        tree_memory_graph = (
            default_tree_memory(
                item_id=item_id,
                raw_prompt=raw_prompt,
                augmented_prompt=original_prompt,
                requirements=requirements_structured,
                deadband=self.config.run.tree_memory_deadband,
                max_signals=self.config.run.tree_memory_max_signals,
            )
            if use_tree_contrastive_memory
            else None
        )
        if tree_memory_graph is not None:
            (item_dir / "tree_contrastive_memory.json").write_text(
                json.dumps(tree_memory_graph, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        for round_idx in range(1, self.config.run.max_rounds + 1):
            round_dir = writer.round_dir(item_id, round_idx)
            print(
                f"  - {item_id}: round {round_idx}/{self.config.run.max_rounds}",
                flush=True,
            )
            agent_candidate_repair: Dict[str, Any] | None = None
            adaptive_parent_round = 0
            adaptive_search_stage = "root"
            adaptive_search_action = "generate"
            generation_seed: int | None = explicit_generation_seed
            if round_idx > 1:
                if not adaptive_pending:
                    break
                agent_candidate_repair = adaptive_pending.pop(0)
                state = copy.deepcopy(agent_candidate_repair["state"])
                memory = copy.deepcopy(agent_candidate_repair["memory"])
                adaptive_parent_round = int(
                    agent_candidate_repair.get("parent_round") or 0
                )
                adaptive_search_stage = str(
                    agent_candidate_repair.get("search_stage") or "adaptive"
                )
                adaptive_search_action = str(
                    agent_candidate_repair.get("search_action") or "rewrite"
                )
            else:
                adaptive_search_stage = "root"
                adaptive_search_action = "generate"
            if use_adaptive_fixedseed:
                generation_seed = adaptive_fixed_seed
            if freeze_lyrics:
                state.lyrics_block = base_lyrics
                state.vocal_mode = (
                    "instrumental"
                    if item.get("is_instrumental", not bool(base_lyrics))
                    else "vocal"
                )
            controls = resolve_generation_controls(
                item=item,
                state=state,
                original_prompt=original_prompt,
                instrumental_default=self.config.run.instrumental_default,
                supports_structured_controls=bool(
                    getattr(self.music, "supports_structured_controls", False)
                ),
            )
            auto_lyrics_generated = False
            if (
                self.config.run.auto_generate_lyrics
                and (not controls.is_instrumental)
                and (not controls.lyrics)
            ):
                print(
                    f"    [{item_id}] generating lyrics for vocal backend...",
                    flush=True,
                )
                generated_lyrics = self.lyrics_generator.generate(
                    original_prompt=original_prompt,
                    music_prompt=state.music_prompt,
                    duration_sec=self.config.run.duration_sec,
                )
                if generated_lyrics:
                    state.lyrics_block = generated_lyrics
                    state.vocal_mode = "vocal"
                    allow_lyrics_block = True
                    auto_lyrics_generated = True
                    (round_dir / "generated_lyrics.txt").write_text(
                        generated_lyrics + "\n", encoding="utf-8"
                    )
                    controls = resolve_generation_controls(
                        item=item,
                        state=state,
                        original_prompt=original_prompt,
                        instrumental_default=self.config.run.instrumental_default,
                        supports_structured_controls=bool(
                            getattr(self.music, "supports_structured_controls", False)
                        ),
                    )
            (round_dir / "prompt.txt").write_text(
                render_prompt_for_log(state) + "\n", encoding="utf-8"
            )
            (round_dir / "prompt_state.json").write_text(
                json.dumps(state.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            audio_path = str(
                round_dir / f"audio.{getattr(self.music, 'file_format', 'wav')}"
            )
            print(f"    [{item_id}] generating audio...", flush=True)
            gen_kwargs = _build_music_generation_kwargs(
                music=self.music,
                state=state,
                controls=controls,
                output_path=audio_path,
                generation_seed=generation_seed,
            )
            generation = self.music.generate(**gen_kwargs)
            caption = ""
            caption_skipped_for_mf_soft = False
            caption_skipped_for_mf_soft = True
            print(
                f"    [{item_id}] skipping caption; using MusicFlamingo soft judge directly...",
                flush=True,
            )
            mf_requirement_checks: List[Dict[str, Any]] = []
            mf_requirement_score = None
            print(
                f"    [{item_id}] scoring requirements with MusicFlamingo soft judge...",
                flush=True,
            )
            mf_eval = self._score_requirements_with_musicflamingo(audio_path, reqs)
            passed = mf_eval["passed"]
            failed = mf_eval["failed"]
            score = float(mf_eval["score"])
            mf_requirement_score = score
            mf_requirement_checks = mf_eval["checks"]
            critique = {
                "passed": passed,
                "failed": failed,
                "summary": mf_eval["summary"],
            }
            previous_best_gate_score = None if best_gate_round == 0 else best_gate_score
            gate_margin = self.config.run.mf_gate_margin
            gate_accepted = (
                best_gate_round == 0 or score >= best_gate_score + gate_margin
            )
            gate_metric = "musicflamingo soft mean(p_yes)"
            gate_reason = (
                "first round accepted"
                if best_gate_round == 0
                else (
                    f"{gate_metric} {score:.3f} >= best {best_gate_score:.3f} + margin {gate_margin:.3f}"
                    if gate_accepted
                    else f"{gate_metric} {score:.3f} < best {best_gate_score:.3f} + margin {gate_margin:.3f}; next refine rolls back to round {best_gate_round}"
                )
            )
            if gate_accepted:
                best_gate_score = score
                best_gate_round = round_idx
            dimension_scores: Dict[str, Dict[str, Any]] = {}
            adaptive_parent = None
            if adaptive_parent_round > 0:
                adaptive_parent = next(
                    (
                        row
                        for row in rounds
                        if int(row.get("round") or 0) == adaptive_parent_round
                    ),
                    None,
                )
            prev_score = (
                float(adaptive_parent["score_requirement_hit"])
                if adaptive_parent is not None
                else None
            )
            hit_delta = score - prev_score if prev_score is not None else None
            previous_failed = (
                list(adaptive_parent.get("failed", []))
                if adaptive_parent is not None
                else []
            )
            note = ""
            if self.config.run.item_memory:
                update_memory(memory, reqs, round_idx, passed, failed, note)
                branch_improved = hit_delta is None or hit_delta >= 0.0
                lock_candidate_patch = (
                    state.latest_music_prompt_patch if branch_improved else ""
                )
                locked = update_locked_repair_phrases(
                    memory, lock_candidate_patch, previous_failed, passed, hit_delta
                )
                targets = build_refine_targets(memory, failed, requirements_structured)
                recent_notes = recent_experience_notes(memory)
            else:
                locked = []
                targets = _stateless_refine_targets(failed)
                recent_notes = []
            targeted_mf_qa: List[Dict[str, Any]] = []
            (item_dir / "item_memory.json").write_text(
                json.dumps(memory, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            round_record = {
                "round": round_idx,
                "base_prompt": state.base_music_prompt,
                "prompt": state.music_prompt,
                "music_prompt_patch": state.latest_music_prompt_patch,
                "music_prompt_patch_history": state.music_prompt_patch_history,
                "locked_repair_phrases": locked,
                "lyrics_block": state.lyrics_block,
                "vocal_mode": state.vocal_mode,
                "auto_lyrics_generated": auto_lyrics_generated,
                "generation_controls": controls.to_dict(),
                "audio_path": audio_path,
                "audio_url": generation.get("audio_url", ""),
                "caption": caption,
                "caption_skipped_for_mf_soft": caption_skipped_for_mf_soft,
                "optimizer_judge": optimizer_judge,
                "passed": passed,
                "failed": failed,
                "score_requirement_hit": score,
                "mf_requirement_score": mf_requirement_score,
                "mf_pass_threshold": self.config.run.mf_pass_threshold,
                "mf_requirement_checks": mf_requirement_checks,
                "targeted_mf_qa": targeted_mf_qa,
                "dimension_scores": dimension_scores,
                "hit_delta_from_prev": hit_delta,
                "gate": {
                    "decision": "accepted" if gate_accepted else "rejected",
                    "metric": gate_metric,
                    "score": score,
                    "margin": gate_margin,
                    "previous_best_score": previous_best_gate_score,
                    "best_round_after_decision": best_gate_round,
                    "reason": gate_reason,
                },
                "locked_passed": targets["locked_passed"],
                "persistent_failed": targets["persistent_failed"],
                "focus_failed": targets["focus_failed"],
                "deferred_failed": targets["deferred_failed"],
                "summary": critique["summary"],
                "experience_note": note,
                "recent_experience_notes": recent_notes,
                "item_memory_enabled": self.config.run.item_memory,
                "agent_loop_mode": agent_loop_mode,
                "agent_candidate_repair": _repair_payload_for_json(
                    agent_candidate_repair
                ),
                "parent_round": adaptive_parent_round,
                "search_stage": adaptive_search_stage,
                "search_action": adaptive_search_action,
                "branch_memory": (
                    copy.deepcopy(memory) if self.config.run.item_memory else None
                ),
                "generation_seed": generation_seed,
            }
            if tree_memory_graph is not None:
                tree_node = record_tree_node(
                    tree_memory_graph,
                    round_record=round_record,
                    requirements=requirements_structured,
                )
                round_record["tree_memory_node_id"] = tree_node["node_id"]
                round_record["tree_memory_incoming_edge"] = tree_node.get(
                    "incoming_edge"
                )
                (item_dir / "tree_contrastive_memory.json").write_text(
                    json.dumps(tree_memory_graph, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            rounds.append(round_record)
            adaptive_states[round_idx] = copy.deepcopy(state)
            adaptive_memories[round_idx] = copy.deepcopy(memory)
            (round_dir / "round.json").write_text(
                json.dumps(round_record, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(
                f"    [{item_id}] MF soft {score:.3f}; passed {len(passed)}/{max(len(reqs), 1)} @ threshold {self.config.run.mf_pass_threshold:.2f}",
                flush=True,
            )
            all_optimizer_requirements_passed = not failed or False
            if all_optimizer_requirements_passed:
                if round_idx < self.config.run.max_rounds:
                    print(
                        f"    [{item_id}] all optimizer requirements passed; continuing {agent_loop_mode} candidate search",
                        flush=True,
                    )
                else:
                    print(
                        f"    [{item_id}] early stop: all optimizer requirements passed",
                        flush=True,
                    )
                    break
            if round_idx < self.config.run.max_rounds:
                if adaptive_pending:
                    continue
                remaining = self.config.run.max_rounds - round_idx
                if adaptive_phase == "root":
                    adaptive_pending = self._build_adaptive_exploration(
                        original_prompt=original_prompt,
                        source_round=round_idx,
                        source_state=adaptive_states[round_idx],
                        source_memory=adaptive_memories[round_idx],
                        source_row=round_record,
                        allow_lyrics_block=allow_lyrics_block,
                        max_candidates=min(
                            self.config.run.adaptive_explore_branches, remaining
                        ),
                    )
                    adaptive_phase = "explore"
                elif adaptive_phase == "explore":
                    exploit_budget = min(
                        self.config.run.adaptive_beam_width
                        * self.config.run.adaptive_children_per_parent,
                        max(0, remaining - 1) if remaining > 1 else remaining,
                    )
                    adaptive_pending = self._build_adaptive_exploitation(
                        original_prompt=original_prompt,
                        rounds=rounds,
                        states=adaptive_states,
                        memories=adaptive_memories,
                        requirements_structured=requirements_structured,
                        allow_lyrics_block=allow_lyrics_block,
                        max_candidates=exploit_budget,
                        tree_memory_graph=tree_memory_graph,
                    )
                    adaptive_phase = "exploit"
                elif adaptive_phase == "exploit":
                    adaptive_pending = self._build_adaptive_final_action(
                        original_prompt=original_prompt,
                        rounds=rounds,
                        states=adaptive_states,
                        memories=adaptive_memories,
                        requirements_structured=requirements_structured,
                        allow_lyrics_block=allow_lyrics_block,
                        allow_resample=not use_adaptive_fixedseed,
                        tree_memory_graph=tree_memory_graph,
                    )[:remaining]
                    adaptive_phase = "final"
                else:
                    adaptive_pending = []
                (
                    item_dir / f"adaptive_candidates_after_round_{round_idx}.json"
                ).write_text(
                    json.dumps(
                        [_repair_payload_for_json(row) for row in adaptive_pending],
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                if tree_memory_graph is not None:
                    (item_dir / "tree_contrastive_memory.json").write_text(
                        json.dumps(tree_memory_graph, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                continue
        selection_mode = "requirement_mean"
        best_idx = select_best_round(rounds, mode=selection_mode)
        if best_idx < 0:
            raise RuntimeError(f"no successful round for {item_id}")
        best = rounds[best_idx]
        best_path = item_dir / f"best.{getattr(self.music, 'file_format', 'wav')}"
        shutil.copy2(best["audio_path"], best_path)
        summary = {
            "id": item_id,
            "prompt": original_prompt,
            "raw_original_prompt": raw_prompt,
            "prompt_tool_trace": prompt_tool_trace,
            "requirements": reqs,
            "requirements_structured": [
                row.to_dict() for row in requirements_structured
            ],
            "best_round": best["round"],
            "best_selection_metric": "requirement_mean_mean_guarded",
            "best_selection_score": best["score_requirement_hit"],
            "best_score_requirement_hit": best["score_requirement_hit"],
            "best_mf_requirement_score": best.get("mf_requirement_score"),
            "best_typed_scores": best.get("robust_typed_scores")
            or best.get("typed_scores", {}),
            "best_mf_pass_threshold": self.config.run.mf_pass_threshold,
            "score_groundtruth_hit_on_best": best.get("score_groundtruth_hit"),
            "best_dimension_scores": best.get("dimension_scores", {}),
            "best_audio_path": str(best_path),
            "rounds": rounds,
            "agent_loop_mode": agent_loop_mode,
        }
        (item_dir / "item_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary

    def _config_payload(self) -> Dict[str, Any]:
        return {
            "max_rounds": self.config.run.max_rounds,
            "duration_sec": self.config.run.duration_sec,
            "instrumental_default": self.config.run.instrumental_default,
            "music_model": self.config.music.model,
            "music_provider": self.config.music.provider,
            "text_model": self.config.text.model,
            "audio_caption_model": self.config.caption.model,
            "prompt_tools_enabled": bool(self.tool_loop and self.config.tools.enabled),
            "per_round_final_eval": False,
            "optimizer_judge": self.config.run.optimizer_judge,
            "mf_pass_threshold": self.config.run.mf_pass_threshold,
            "mf_gate_margin": self.config.run.mf_gate_margin,
            "auto_soft_eval": False,
            "auto_generate_lyrics": self.config.run.auto_generate_lyrics,
            "agent_loop_mode": self.config.run.agent_loop_mode,
            "mf_targeted_qa_max": self.config.run.mf_targeted_qa_max,
            "adaptive_explore_branches": self.config.run.adaptive_explore_branches,
            "adaptive_beam_width": self.config.run.adaptive_beam_width,
            "adaptive_children_per_parent": self.config.run.adaptive_children_per_parent,
            "adaptive_repair_delta": self.config.run.adaptive_repair_delta,
            "item_memory": self.config.run.item_memory,
            "adaptive_beam_fixedseed_policy": "one_stable_seed_per_item_across_all_rounds; no_identical_prompt_resample",
            "tool_protocol": "anthropic_style_v1",
            "web_proxy_mode": self.config.tools.web_proxy_mode,
        }

    def _score_requirements_with_musicflamingo(
        self,
        audio_path: str,
        requirements: List[str],
        *,
        question_variant: str = "strict",
    ) -> Dict[str, Any]:
        if self._mf_rubric_scorer is None:
            self._mf_rubric_scorer = MusicFlamingoRubricScorer(self.caption)
        return self._mf_rubric_scorer.score_many(
            audio_path,
            requirements,
            pass_threshold=self.config.run.mf_pass_threshold,
            question_variant=question_variant,
        )

    def _explain_failures_with_musicflamingo(
        self, audio_path: str, checks: List[Dict[str, Any]], *, max_items: int
    ) -> List[Dict[str, Any]]:
        if self._mf_rubric_scorer is None:
            self._mf_rubric_scorer = MusicFlamingoRubricScorer(self.caption)
        return self._mf_rubric_scorer.explain_failures(
            audio_path, checks, max_items=max_items
        )

    def _build_adaptive_exploration(
        self,
        *,
        original_prompt: str,
        source_round: int,
        source_state: PromptState,
        source_memory: Dict[str, Any],
        source_row: Dict[str, Any],
        allow_lyrics_block: bool,
        max_candidates: int,
    ) -> List[Dict[str, Any]]:
        repairs = self._build_branch_repairs(
            original_prompt=original_prompt,
            source_state=copy.deepcopy(source_state),
            passed=list(source_row.get("passed", [])),
            mf_requirement_checks=list(source_row.get("mf_requirement_checks", [])),
            targeted_mf_qa=[],
            allow_lyrics_block=allow_lyrics_block,
            locked_passed=list(source_row.get("locked_passed", [])),
            locked_repair_phrases=list(source_memory.get("locked_repair_phrases", [])),
            persistent_failed=list(source_row.get("persistent_failed", [])),
            recent_notes=(
                recent_experience_notes(source_memory)
                if self.config.run.item_memory
                else []
            ),
            max_candidates=max_candidates,
        )
        return [
            _annotate_adaptive_repair(
                repair,
                parent_round=source_round,
                memory=source_memory,
                search_stage="horizontal_explore",
                search_action="rewrite",
            )
            for repair in repairs
        ]

    def _build_adaptive_exploitation(
        self,
        *,
        original_prompt: str,
        rounds: List[Dict[str, Any]],
        states: Dict[int, PromptState],
        memories: Dict[int, Dict[str, Any]],
        requirements_structured: List[Any],
        allow_lyrics_block: bool,
        max_candidates: int,
        tree_memory_graph: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        if max_candidates <= 0:
            return []
        parent_rounds = select_adaptive_beam_rounds(
            rounds, width=min(self.config.run.adaptive_beam_width, max_candidates)
        )
        contrast_views = (
            build_layer_contrast_views(
                tree_memory_graph,
                layer_name="horizontal_frontier",
                candidate_rounds=[int(row.get("round") or 0) for row in rounds],
                selected_rounds=parent_rounds,
            )
            if tree_memory_graph is not None
            else {}
        )
        pending: List[Dict[str, Any]] = []
        remaining = max_candidates
        for parent_index, parent_round in enumerate(parent_rounds):
            if remaining <= 0:
                break
            parent_row = next(
                (row for row in rounds if int(row.get("round") or 0) == parent_round)
            )
            parent_state = states[parent_round]
            parent_memory = memories[parent_round]
            checks = list(parent_row.get("mf_requirement_checks", []))
            failed_checks = [row for row in checks if row.get("status") != "pass"]
            targeted_qa: List[Dict[str, Any]] = []
            if failed_checks and self.config.run.mf_targeted_qa_max > 0:
                print(
                    f"    [adaptive] fresh targeted QA for parent round {parent_round}",
                    flush=True,
                )
                targeted_qa = self._explain_failures_with_musicflamingo(
                    str(parent_row.get("audio_path") or ""),
                    checks,
                    max_items=self.config.run.mf_targeted_qa_max,
                )
            targets = (
                build_refine_targets(
                    parent_memory,
                    list(parent_row.get("failed", [])),
                    requirements_structured,
                )
                if self.config.run.item_memory
                else _stateless_refine_targets(list(parent_row.get("failed", [])))
            )
            child_count = min(self.config.run.adaptive_children_per_parent, remaining)
            strategies = [
                "targeted_delta_repair: produce a complete prompt that makes the weakest currently audible requirements more explicit while retaining the strongest verified musical properties",
                "controlled_reframe: produce a cleaner complete prompt with a different ordering and fewer competing cues, preserving intent while emphasizing the unresolved musical obligations",
            ]
            repairs = self._build_branch_repairs(
                original_prompt=original_prompt,
                source_state=copy.deepcopy(parent_state),
                passed=list(parent_row.get("passed", [])),
                mf_requirement_checks=checks,
                targeted_mf_qa=targeted_qa,
                allow_lyrics_block=allow_lyrics_block,
                locked_passed=targets["locked_passed"],
                locked_repair_phrases=(
                    list(parent_memory.get("locked_repair_phrases", []))
                    if self.config.run.item_memory
                    else []
                ),
                persistent_failed=targets["persistent_failed"],
                recent_notes=(
                    recent_experience_notes(parent_memory)
                    if self.config.run.item_memory
                    else []
                ),
                max_candidates=child_count,
                strategies=strategies[parent_index % len(strategies) :]
                + strategies[: parent_index % len(strategies)],
                contrastive_memory_view=contrast_views.get(parent_round),
            )
            for repair in repairs:
                pending.append(
                    _annotate_adaptive_repair(
                        repair,
                        parent_round=parent_round,
                        memory=parent_memory,
                        search_stage="vertical_exploit",
                        search_action="repair",
                    )
                )
            remaining -= len(repairs)
        return pending

    def _build_adaptive_final_action(
        self,
        *,
        original_prompt: str,
        rounds: List[Dict[str, Any]],
        states: Dict[int, PromptState],
        memories: Dict[int, Dict[str, Any]],
        requirements_structured: List[Any],
        allow_lyrics_block: bool,
        allow_resample: bool = True,
        tree_memory_graph: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        best_idx = select_best_round(rounds, mode="requirement_mean")
        if best_idx < 0:
            return []
        best_row = rounds[best_idx]
        best_round = int(best_row.get("round") or best_idx + 1)
        parent_round = int(best_row.get("parent_round") or 0)
        parent_row = next(
            (row for row in rounds if int(row.get("round") or 0) == parent_round), None
        )
        branch_delta = (
            float(best_row.get("score_requirement_hit", 0.0))
            - float(parent_row.get("score_requirement_hit", 0.0))
            if parent_row is not None
            else 0.0
        )
        checks = list(best_row.get("mf_requirement_checks", []))
        failed_checks = [row for row in checks if row.get("status") != "pass"]
        best_memory = memories[best_round]
        contrast_views = (
            build_layer_contrast_views(
                tree_memory_graph,
                layer_name="vertical_frontier",
                candidate_rounds=[int(row.get("round") or 0) for row in rounds],
                selected_rounds=[best_round],
            )
            if tree_memory_graph is not None
            else {}
        )
        contrastive_memory_view = contrast_views.get(best_round)
        should_repair = (
            bool(failed_checks)
            and branch_delta >= self.config.run.adaptive_repair_delta
        )
        if not should_repair and allow_resample:
            return [
                {
                    "state": copy.deepcopy(states[best_round]),
                    "memory": copy.deepcopy(best_memory),
                    "parent_round": best_round,
                    "search_stage": "final_adaptive",
                    "search_action": "resample",
                    "branch_strategy": "resample the strongest verified prompt without changing its wording",
                    "candidate_index": 1,
                }
            ]
        targeted_qa: List[Dict[str, Any]] = []
        if self.config.run.mf_targeted_qa_max > 0:
            print(
                f"    [adaptive] final targeted QA for best round {best_round}",
                flush=True,
            )
            targeted_qa = self._explain_failures_with_musicflamingo(
                str(best_row.get("audio_path") or ""),
                checks,
                max_items=self.config.run.mf_targeted_qa_max,
            )
        targets = (
            build_refine_targets(
                best_memory, list(best_row.get("failed", [])), requirements_structured
            )
            if self.config.run.item_memory
            else _stateless_refine_targets(list(best_row.get("failed", [])))
        )
        finish_strategy = (
            "precision_finish: make one final complete-prompt revision focused only on persistent weak evidence, while preserving the verified identity, vocal intent, groove, and production strengths"
            if should_repair
            else "balanced_finish: create one new complete prompt distinct from every earlier candidate; preserve the strongest verified musical identity and rebalance only the weakest one or two audible obligations"
        )
        repairs = self._build_branch_repairs(
            original_prompt=original_prompt,
            source_state=copy.deepcopy(states[best_round]),
            passed=list(best_row.get("passed", [])),
            mf_requirement_checks=checks,
            targeted_mf_qa=targeted_qa,
            allow_lyrics_block=allow_lyrics_block,
            locked_passed=targets["locked_passed"],
            locked_repair_phrases=(
                list(best_memory.get("locked_repair_phrases", []))
                if self.config.run.item_memory
                else []
            ),
            persistent_failed=targets["persistent_failed"],
            recent_notes=(
                recent_experience_notes(best_memory)
                if self.config.run.item_memory
                else []
            ),
            max_candidates=1,
            strategies=[finish_strategy],
            contrastive_memory_view=contrastive_memory_view,
        )
        if not allow_resample and repairs:
            existing_prompts = {str(row.get("prompt") or "").strip() for row in rounds}
            candidate_prompt = str(repairs[0]["state"].music_prompt or "").strip()
            if candidate_prompt in existing_prompts:
                retries = self._build_branch_repairs(
                    original_prompt=original_prompt,
                    source_state=copy.deepcopy(states[best_round]),
                    passed=list(best_row.get("passed", [])),
                    mf_requirement_checks=checks,
                    targeted_mf_qa=targeted_qa,
                    allow_lyrics_block=allow_lyrics_block,
                    locked_passed=targets["locked_passed"],
                    locked_repair_phrases=(
                        list(best_memory.get("locked_repair_phrases", []))
                        if self.config.run.item_memory
                        else []
                    ),
                    persistent_failed=targets["persistent_failed"],
                    recent_notes=(
                        recent_experience_notes(best_memory)
                        if self.config.run.item_memory
                        else []
                    ),
                    max_candidates=1,
                    strategies=[
                        "novel_balanced_finish: generate a materially different complete prompt formulation that preserves verified intent while addressing the weakest audible obligations; do not repeat the current wording"
                    ],
                    contrastive_memory_view=contrastive_memory_view,
                )
                if retries:
                    repairs = retries
        return [
            _annotate_adaptive_repair(
                repair,
                parent_round=best_round,
                memory=best_memory,
                search_stage="final_adaptive",
                search_action="repair",
            )
            for repair in repairs
        ]

    def _build_branch_repairs(
        self,
        *,
        original_prompt: str,
        source_state: PromptState,
        passed: List[str],
        mf_requirement_checks: List[Dict[str, Any]],
        targeted_mf_qa: List[Dict[str, Any]],
        allow_lyrics_block: bool,
        locked_passed: List[str],
        locked_repair_phrases: List[str],
        persistent_failed: List[str],
        recent_notes: List[str],
        max_candidates: int,
        strategies: List[str] | None = None,
        contrastive_memory_view: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        failed_checks = [
            row for row in mf_requirement_checks if row.get("status") != "pass"
        ]
        weak_checks = failed_checks
        if not weak_checks:
            weak_checks = [
                {**row, "weak_pass": True}
                for row in sorted(
                    mf_requirement_checks, key=lambda x: float(x.get("p_yes", 0.0))
                )[:3]
            ]
        if not weak_checks:
            return []
        strategies = strategies or [
            "sound_palette_first: create a complete alternate prompt that foregrounds the requested instruments, vocal or instrumental intent, timbres, production texture, and mix space while preserving the original style and mood",
            "motif_arrangement_first: create a complete alternate prompt that foregrounds style identity, lead melody or harmony, groove, structure, and energy arc while preserving the original instrumentation and vocal or instrumental intent",
            "minimalist_guarded: create a shorter complete prompt that keeps only the highest-priority musical obligations and removes over-specific clutter while preserving the original request",
        ]
        repairs: List[Dict[str, Any]] = []
        for idx in range(max(0, int(max_candidates))):
            repair = self.repairer.refine_candidate(
                original_prompt=original_prompt,
                current_state=copy.deepcopy(source_state),
                passed=passed,
                failed_checks=weak_checks,
                targeted_qa=targeted_mf_qa,
                allow_lyrics_block=allow_lyrics_block,
                locked_passed=locked_passed,
                locked_repair_phrases=locked_repair_phrases,
                persistent_failed=persistent_failed,
                recent_experience_notes=recent_notes,
                branch_strategy=strategies[idx % len(strategies)],
                contrastive_memory_view=contrastive_memory_view,
            )
            repair["candidate_index"] = idx + 1
            repairs.append(repair)
        return repairs


def _build_music_generation_kwargs(
    *,
    music: Any,
    state: PromptState,
    controls: Any,
    output_path: str,
    generation_seed: int | None,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "prompt": state.music_prompt,
        "output_path": output_path,
        "is_instrumental": controls.is_instrumental,
        "lyrics_optimizer": controls.lyrics_optimizer,
        "lyrics": controls.lyrics,
    }
    if getattr(music, "supports_structured_controls", False):
        if controls.bpm is not None:
            kwargs["bpm"] = controls.bpm
        if controls.key_scale:
            kwargs["key_scale"] = controls.key_scale
        if controls.time_signature:
            kwargs["time_signature"] = controls.time_signature
    if generation_seed is not None and bool(
        getattr(music, "supports_seed_control", False)
    ):
        kwargs["seed"] = generation_seed
    return kwargs


def _stateless_refine_targets(failed: List[str]) -> Dict[str, List[str]]:
    """Keep only current-round failures when item memory is ablated."""
    focus_failed = [str(value).strip() for value in failed if str(value).strip()]
    return {
        "locked_passed": [],
        "persistent_failed": [],
        "focus_failed": focus_failed,
        "deferred_failed": [],
    }


def _repair_payload_for_json(repair: Dict[str, Any] | None) -> Dict[str, Any] | None:
    if not isinstance(repair, dict):
        return None
    payload: Dict[str, Any] = {}
    for key, value in repair.items():
        if isinstance(value, PromptState):
            payload[key] = value.to_dict()
        else:
            payload[key] = value
    return payload


def _stable_seed(item_id: str, salt: str) -> int:
    digest = hashlib.sha256(f"{item_id}:{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big", signed=False)


def _annotate_adaptive_repair(
    repair: Dict[str, Any],
    *,
    parent_round: int,
    memory: Dict[str, Any],
    search_stage: str,
    search_action: str,
) -> Dict[str, Any]:
    repair["parent_round"] = int(parent_round)
    repair["memory"] = copy.deepcopy(memory)
    repair["search_stage"] = search_stage
    repair["search_action"] = search_action
    return repair
