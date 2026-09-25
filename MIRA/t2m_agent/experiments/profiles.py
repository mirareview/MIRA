"""MIRA and its controlled benchmark comparisons."""

from dataclasses import replace

PROFILES = {
    "mira": dict(budget=9, tools=True, memory=True, search="adaptive"),
    "no_memory": dict(budget=9, tools=True, memory=False, search="adaptive"),
    "direct": dict(budget=1, tools=False, memory=False, search="sampling"),
    "bestof9": dict(budget=9, tools=False, memory=False, search="sampling"),
    "tools_bestof9": dict(budget=9, tools=True, memory=False, search="sampling"),
}
BACKENDS = {
    "yue2": ("yue2", "m-a-p/YuE2-3B", "wav"),
    "acestep": ("acestep", "acestep-v15-turbo", "wav"),
    "songgen2": ("songgeneration2_api", "songgeneration_v2_large", "flac"),
}


def configure(cfg, profile, backend, budget=None):
    p = PROFILES[profile]
    provider, model, fmt = BACKENDS[backend]
    selected_budget = p["budget"] if budget is None else budget
    if p["search"] == "adaptive":
        if selected_budget not in {3, 9}:
            raise ValueError("MIRA budget must be 3 or 9")
    elif selected_budget != p["budget"]:
        raise ValueError("The comparison profile has a fixed budget")
    return replace(
        cfg,
        music=replace(cfg.music, provider=provider, model=model, output_format=fmt),
        tools=replace(cfg.tools, enabled=p["tools"]),
        run=replace(
            cfg.run,
            max_rounds=selected_budget,
            agent_loop_mode=(
                "adaptive_beam" if backend == "songgen2" else "adaptive_beam_fixedseed"
            ),
            item_memory=p["memory"],
            auto_generate_lyrics=False,
            optimizer_judge="musicflamingo_soft",
            mf_pass_threshold=0.60,
            mf_gate_margin=0.0,
            adaptive_explore_branches=3,
            adaptive_beam_width=2,
            adaptive_children_per_parent=2,
            mf_targeted_qa_max=2,
        ),
    )
