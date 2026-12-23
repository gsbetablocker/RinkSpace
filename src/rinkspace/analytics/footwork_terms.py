"""Public footwork vocabulary. Never use a diagnostic key as display text."""
from __future__ import annotations

TECHNICAL = {
    "three_turn": ("转三", "Three-turn"),
    "bracket": ("括弧步", "Bracket"),
    "rocker": ("内勾步", "Rocker"),
    "counter": ("外勾步", "Counter"),
    "mohawk": ("莫霍克步", "Mohawk"),
    "choctaw": ("乔克塔步", "Choctaw"),
    "loop": ("结环步", "Loop"),
    "twizzle": ("捻转步", "Twizzle"),
}
HOPS = {
    "hop_step": ("小跳", "Hop"),
    "turning_hop": ("转体小跳", "Turning hop"),
    "choreo_leap": ("编排跳", "Choreographic leap"),
    "split_or_stag_leap": ("分腿跳", "Leap with legs apart"),
    "split_jump": ("劈叉跳", "Split jump"),
    "stag_jump": ("Stag jump", "Stag jump"),
    "half_toe_jump": ("半周点冰跳", "Half-revolution toe jump"),
    "waltz_jump": ("华尔兹跳", "Waltz jump"),
    "euler_hop": ("Euler", "Euler"),
    "single_axel": ("阿克塞尔一周半跳", "Single Axel"),
    "single_salchow": ("后内结环一周跳", "Single Salchow"),
    "single_loop": ("后外结环一周跳", "Single Loop"),
    "single_toe_loop": ("后外点冰一周跳", "Single Toe Loop"),
    "single_flip": ("后内点冰一周跳", "Single Flip"),
    "single_lutz": ("勾手一周跳", "Single Lutz"),
    "single_toe_jump": ("一周点冰跳", "Single toe jump"),
    "unannotated_multi_rev_jump": ("多周跳", "Multi-revolution jump"),
    "change_foot_hop": ("换足小跳", "Hop with a change of foot"),
    "feet_together_hop": ("双脚并拢小跳", "Hop with feet together"),
}
FIELD_MOVES = {
    "hydroblade": ("Hydroblade", "Hydroblade"),
    "ina_bauer": ("鲍步", "Ina Bauer"),
    "spread_eagle": ("大一字", "Spread eagle"),
    "spiral": ("燕式滑行", "Spiral"),
    "lunge": ("弓步滑行", "Lunge"),
    "illusion": ("Illusion", "Illusion"),
    "cantilever": ("Cantilever", "Cantilever"),
    "shoot_the_duck": ("Shoot-the-duck", "Shoot-the-duck"),
}
GLIDE_FIELD_MOVES = frozenset(FIELD_MOVES) - {"illusion"}
TWO_FOOT_FIELD_MOVES = frozenset({"ina_bauer", "spread_eagle", "lunge", "cantilever"})
NAMES = {
    **TECHNICAL, **HOPS, **FIELD_MOVES,
    "chasse": ("Chassé", "Chassé"),
    "cross_roll": ("Cross roll", "Cross roll"),
    "toe_step": ("刀齿步", "Toe step"),
    "change_edge": ("变刃", "Change of edge"),
    "turn": ("转身", "Turn"),
    "one_foot_turn": ("单足转身", "One-foot turn"),
    "two_foot_turn": ("双足转身", "Two-foot turn"),
    "change_foot_turn": ("换足转身", "Turn with a change of foot"),
    "change_foot": ("换足", "Change of foot"),
    "continuous_rotation": ("连续转体", "Continuous rotation"),
    "turn_in_place": ("原地转身", "Turn in place"),
    "full_turn": ("单足转一周", "One full turn on one foot"),
    "turn_into_curve": ("转身后沿弧线滑出", "Turn into a curve"),
    "toe_turn": ("点冰转身", "Turn using the toe pick"),
    "toe_transfer": ("点冰换足", "Change of foot using the toe pick"),
    "crossed_step": ("交叉换足", "Crossed step"),
    "crossed_turn": ("交叉转身", "Turn with crossed feet"),
    "crossover": ("交叉步", "Crossover"),
    "lunge_transfer": ("弓步换足", "Change of foot in a lunge"),
    "lunge_turn": ("弓步转身", "Turn in a lunge"),
    "knee_slide_turn": ("跪滑中转身", "Turn during a knee slide"),
    "knee_slide": ("跪滑", "Knee slide"),
    "cartwheel": ("侧手翻", "Cartwheel"),
    "quick_transfer": ("快速换足", "Quick change of foot"),
    "spin_exit": ("旋转滑出", "Spin exit"),
    "landing_step": ("落冰后迈步", "Step after landing"),
}
# Only routine skating is opt-in. A change of foot *during a turn*, a
# crossed step, a landing or a quick transfer still carries useful information.
BASIC_STEPS = frozenset({"change_foot", "crossover"})


def subtitle_layer(identity: str) -> str:
    if identity not in NAMES:
        raise ValueError("Unapproved movement")
    return "basic" if identity in BASIC_STEPS else "main"


TRANSFERS = frozenset(("mohawk", "choctaw", "change_foot", "change_foot_turn", "quick_transfer",
                       "lunge_transfer", "toe_transfer", "crossed_step", "change_foot_hop"))
GRADES = {
    "clear": ("清晰", "Clear"),
    "shallow_or_short": ("浅刃或短弧", "Shallow edge / Short arc"),
    "limited": ("证据有限", "Limited evidence"),
}
REASONS = {
    "short_arc": ("弧段短", "Short arc"),
    "shallow": ("刃浅", "Shallow edge"),
    "brief": ("倾角只短时可见", "Brief inclination"),
    "los_ice_trace": ("视角受限", "Limited view"),
    "direction_unclear": ("前后滑不明", "Travel unclear"),
    "unclear_edge": ("刃别不明", "Edge unclear"),
    "indirect_edge": ("刃别由其他线索推断", "Inferred edge"),
    "window_conflict": ("两种取窗不一致", "Window disagreement"),
    "signal_conflict": ("线索冲突", "Conflicting cues"),
    "continuity_hint": ("邻步提示", "Adjacent turn"),
    "body_unclear": ("身体转向不明", "Body rotation unclear"),
    "body_opposes": ("身体与刀转向相反", "Opposite rotations"),
    "unstable_crossing": ("交点不稳定", "Unstable crossing"),
    "loop_edge": ("结环用刃不清", "Loop edge unclear"),
    "mixed_rotation": ("连续转体分界由轨迹推断", "Inferred boundary between turns"),
    "rotation_window": ("快转截短", "Truncated rotation"),
    "rotation_mismatch": ("转数或方向不符", "Rotation mismatch"),
    "rotation_transfer": ("转动中含换足", "Includes a step"),
    "bilateral_transfer": ("可能双足支撑", "Possible two-foot support"),
    "transfer_unclear": ("换足不清", "Transfer unclear"),
    "support_unclear": ("单足支撑不清", "Support unclear"),
    "possible_touch": ("浮足可能触冰", "Possible touch"),
    "inferred_legs": ("下肢由模型补出", "Inferred legs"),
    "support_unseen": ("看不清支撑", "Support obscured"),
    "short_air": ("腾空短", "Brief flight"),
    "low_clearance": ("离冰低", "Low clearance"),
    "weak_air": ("腾空存疑", "Flight uncertain"),
    "intervening_turn": ("插入转体", "Intervening turn"),
    "edge_mismatch": ("接刃不符", "Edge mismatch"),
    "edge_unknown": ("接刃不明", "Edge unknown"),
    "curve_reversal": ("中间弧向反转", "Curve reversal"),
    "spacing": ("时间间隔异常", "Timing gap"),
    "air": ("腾空", "Flight"),
    "flow_break": ("滑行中断", "Break in flow"),
    "foot_change": ("中途换足", "Change of foot"),
    "unresolved_turn": ("转体待判", "Unresolved turn"),
    "repetition": ("类型重复", "Repetition"),
    "ambiguous": ("动作细节不明", "Movement details unclear"),
    "unavailable": ("未提供", "Unavailable"),
}
# Local readings and provenance for the expandable report. They never
# replace the three execution grades or get concatenated into a subtitle.
DETAILS = {
    "one_foot": ("单足", "One foot"), "foot_change": ("换足", "Change of foot"),
    "both_near_ice": ("双刀接近冰面", "Both blades near the ice"),
    "uncertain_support": ("支撑脚不明", "Support unclear"),
    "clear": ("局部读数清晰", "Clear local reading"),
    "shallow_or_brief": ("浅或短促", "Shallow or brief"),
    "los_ice_trace": ("视角受限", "Limited view"),
    "inclination": ("倾角", "Inclination"), "brief_inclination": ("短时倾角", "Brief inclination"),
    "inclination_fallback": ("视角受限下的倾角估计", "Estimated inclination"),
    "blade_path": ("拟合刀轨", "Fitted blade path"), "com_path": ("质心轨迹", "Centre-of-mass path"),
    "smoothed_com": ("平滑质心轨迹", "Smoothed path"), "unresolved": ("无法判断", "Unknown"),
    "phase_ok": ("身体方向可读", "Body orientation available"),
    "stable": ("小环稳定", "Stable lobe"), "traveling_rotation": ("行进中转动", "Travelling rotation"),
    "candidate": ("可能腾空", "Possible flight"), "review": ("腾空存疑", "Flight uncertain"),
    "registered": ("已登记", "Registered"), "motion_air": ("运动状态提示腾空", "Flight flag"),
    "geometry": ("双刀高度估计", "Blade geometry"), "source_annotated": ("有源标注", "Source annotation"),
    "scored_jump": ("计分跳跃", "Listed jump"), "spin_entry_or_hop": ("旋转跳入或小跳", "Spin entry or hop"),
    "choreo_leap_or_hop": ("编排跳或小跳", "Choreographic leap or hop"),
    "first_detected_run": ("首段检测结果", "First detected series"),
    "pairs": ("左右足组合配对", "Paired combinations"),
    "kind": ("原分类", "Original class"), "movement_hypotheses": ("备选动作", "Alternatives"),
    "is_difficult_candidate": ("难度候选", "Difficulty candidate"), "review_only": ("仅供分析", "For review"),
    "in_registered_step_sequence": ("登记接续步内", "In step sequence"),
    "nearby_pts": ("窗外邻近动作", "Nearby actions"), "both_directions": ("双向完成的类别", "Both directions"),
    "capped_count": ("限次后数量", "Capped count"), "dense_footwork_window": ("步法密集段", "Dense footwork"),
    "one_foot_difficult_clusters": ("单足难度转体组合", "One-foot combinations"),
    "attempts": ("组合尝试", "Attempts"),
    **dict.fromkeys(("flat", "partial_or_flat", "short_or_flat"), ("刃别不明", "Edge unclear")),
}
# Safe descriptions for older reports that lack a final decision.
LEGACY = {
    "step_turn_flat": "change_foot_turn", "unclassified_turn": "one_foot_turn",
    "two_foot_transition": "change_foot", "multi_turn_or_pivot": "one_foot_turn",
    "multi_turn_or_slow_twizzle": "continuous_rotation", "loop_or_multi_turn": "continuous_rotation",
    "compound_turn": "continuous_rotation", "mixed_turns": "continuous_rotation",
}


def named_hop(name):
    """A generic registration alias carries no evidence of a specific jump."""
    text = str(name).strip().casefold()
    if text in {"欧拉", "欧拉跳", "欧勒跳", "编排欧勒跳", "euler"}:
        return "euler_hop"
    return next((key for key, labels in HOPS.items() if text in {v.casefold() for v in labels}), None)


def display_identity(key):
    return key if key in NAMES else LEGACY.get(key, "turn")


def evidence(event, extra=()):
    """Attach only named observations. Absence of curvature does not prove a flat edge."""
    issues = list(event.get("review_reasons", ())) + list(extra)
    for arc in event.get("edge_evidence", {}).values():
        if arc["samples"] <= 3 or not arc["contiguous"]:
            issues.append("short_arc")
        if arc["quality"] == "los_ice_trace" or arc["non_los_samples"] < .35 * arc["samples"]:
            issues.append("los_ice_trace")
        if arc["quality"] == "shallow_or_brief" and arc["samples"] > 3 and arc["sign"]:
            issues.append("brief" if arc["method"] == "brief_inclination" else "shallow")
    if event.get("air_status") == "review":
        issues.append("weak_air")
    if "review_reasons" not in event or any(k not in REASONS for k in issues):
        issues.append("unavailable")
    reasons = list(dict.fromkeys(k for k in issues if k in REASONS))
    grade = "clear"
    if reasons:
        grade = "shallow_or_short" if set(reasons) <= {"short_arc", "shallow", "brief"} else "limited"
    return {"grade": grade, "reasons": reasons}
