"""필터 편집값 -> 쁘띠 시술 추천.

일부러 두 단계로 나눠 둔다.

1. recommend(...)  규칙 기반, 결정적. 같은 편집값과 선호면 항상 같은 시술·점수·등급이
   나오고, 모든 점수는 그 점수를 만든 필터 기여도를 함께 가진다.
2. apply_llm(...)  그 결과에 대한 LLM의 제안(작은 점수 조정 + 설명 문구)을 정해진
   한도 안에서만 합친다. 규칙 결과는 조정된 결과 옆에 그대로 함께 돌려준다.

점수는 코드 안에서 0~1, 화면에는 0~10(최대 10)으로 보여 준다.

사용법:
    result = recommend(edits, areas={"F10_pores": 0.08}, preference="value")
    prompt_data = llm_input(result)          # 이걸 LLM에 보낸다
    final = apply_llm(result, llm_reply)     # 검증 후 합치기
"""

from math import sqrt

# --- 가중치 --- -----------------------------------------------------------------
MAIN, SUB, REF = 1.0, 0.6, 0.3          # ● ○ △

BRUSH = {"F9_wrinkles", "F10_pores", "F11_scars"}
BRUSH_FULL_AREA = 0.10                  # 얼굴 피부의 10%를 칠하면 전체를 칠한 것으로 본다

PREFERENCES = ("value", "effect")       # 💰 가성비, 💎 효과 위주
VALUE_KEEP = 0.5                        # 가성비 모드: 더 싼 시술도 1위 점수의 50%는 넘어야 한다
BOOSTER_ACTIONS = {                     # 스킨부스터 작용 선호 (F13, 선택)
    "regen": ["리쥬란"],
    "ecm": ["리투오"],
    "collagen": ["쥬베룩 스킨", "고우리"],
}
BOOSTER_OTHER = 0.8

# 표시 점수가 기준 이상이면 해당 등급. 위에서부터 확인한다.
#   추천 6점 이상: 편집이 뚜렷하게 원하는 시술
#   고려 3점 이상: 관련은 있지만 변화가 중간 정도
#   참고 0점 초과: 가벼운 변화. 숨기지 않고 상담 때 함께 물어볼 정보로 보여 준다
LEVELS = ((6.0, "추천"), (3.0, "고려"), (0.1, "참고"))
MAX_SHOWN = 5
LLM_MAX_DELTA = 1.0                     # LLM은 표시 점수를 최대 ±1점까지만 바꿀 수 있다

# --- 시술 --- ------------------------------------------------------------------
# tier: 1 가성비형, 2 중간, 3 효과형 (임시값, 실제 병원 가격 보고 확정 필요)
PROCEDURES = {
    "울쎄라": {"group": "리프팅 장비", "tier": 3},
    "슈링크": {"group": "리프팅 장비", "tier": 1},
    "온다리프팅": {"group": "리프팅 장비", "tier": 2},
    "인모드": {"group": "리프팅 장비", "tier": 2},
    "써마지": {"group": "탄력 고주파", "tier": 3},
    "올리지오": {"group": "탄력 고주파", "tier": 1},
    "리쥬란": {"group": "스킨부스터", "tier": 2},
    "리투오": {"group": "스킨부스터", "tier": 3},
    "쥬베룩 스킨": {"group": "스킨부스터", "tier": 1},
    "고우리": {"group": "스킨부스터", "tier": 3},
    "쥬베룩 볼륨": {"group": "콜라겐 볼륨 부스터", "tier": 1},
    "스컬트라": {"group": "콜라겐 볼륨 부스터", "tier": 3},
    "스킨보톡스": {"group": "모공·흉터", "tier": 1},
    "포텐자": {"group": "모공·흉터", "tier": 3},
}
TIER_LABEL = {1: "₩", 2: "₩₩", 3: "₩₩₩"}

# --- 필터 한글 이름 --- -----------------------------------------------------------
# LLM에는 코드 대신 이 이름으로 넘긴다. filters/ 의 UI 라벨과 맞춘다.
FILTER_NAMES = {
    "F1_jaw_lift": "턱선 리프팅",
    "F2_lower_slim": "하관 슬림",
    "F3_square_jaw": "사각턱 축소",
    "F4_under_jaw": "턱 아래 라인",
    "F5_forehead": "이마 볼륨",
    "F5_temple": "관자 볼륨",
    "F5_front_cheek": "앞볼 볼륨",
    "F5_side_cheek": "뒷볼 볼륨",
    "F5_nasolabial": "팔자 볼륨",
    "F5_chin": "턱끝 볼륨",
    "F5_chin_length": "턱끝 길이",
    "F6_lip_volume": "입술 볼륨",
    "F6_lip_width": "입술 가로",
    "F7_corner_lift": "입꼬리 올리기",
    "F8_bridge": "콧대 볼륨",
    "F8_alar": "콧볼 축소",
    "F8_tip": "코끝 슬림",
    "F9_wrinkles": "표정 주름",
    "F10_pores": "모공 블러",
    "F11_scars": "요철·흉터",
    "F12_firmness": "탄력·잔주름",
    "F13_glow": "결·윤광",
    "F14_redness": "홍조",
    "F15_tone": "톤 균일",
    "F16_aegyo_sal": "애교살",
}


def filter_name(code):
    """필터 코드 -> 한글 이름. 표에 없으면 코드를 그대로 쓴다."""
    return FILTER_NAMES.get(code, code)


def _tier(procedure):
    return PROCEDURES.get(procedure, {}).get("tier", 2)


def _group(procedure):
    return PROCEDURES.get(procedure, {}).get("group")


# --- 필터 -> 시술 연결 --- ---------------------------------------------------------
def _wide_area(strength):
    """F5 이마/관자/앞볼: 약한 변화는 콜라겐 부스터, 큰 변화는 필러가 맞다."""
    if strength < 5:
        return {"filler": 0.5, "booster": MAIN}
    return {"filler": MAIN, "booster": REF}


def _volume(filler, strength, wide):
    w = _wide_area(strength) if wide else {"filler": MAIN, "booster": REF}
    return {filler: w["filler"], "쥬베룩 볼륨": w["booster"], "스컬트라": w["booster"]}


def links(name, strength, preference, wrinkle_share=None, booster=None):
    """필터 하나에 연결된 시술과 가중치. 필터별 조건을 반영한 값."""
    if name == "F1_jaw_lift":
        main, side = ("울쎄라", "슈링크") if strength >= 3 else ("슈링크", "울쎄라")
        return {main: MAIN, side: 0.5, "온다리프팅": SUB}
    if name == "F2_lower_slim":
        return {"인모드": MAIN, "온다리프팅": MAIN,
                "얼굴 윤곽 조각주사": SUB if preference == "value" else REF}
    if name == "F3_square_jaw":
        return {"턱 보톡스": MAIN}
    if name == "F4_under_jaw":
        return {"침샘 보톡스": MAIN}
    if name == "F5_forehead":
        return _volume("이마 필러", strength, wide=True)
    if name == "F5_temple":
        return _volume("관자 필러", strength, wide=True)
    if name == "F5_front_cheek":
        return _volume("앞볼 필러", strength, wide=True)
    if name == "F5_side_cheek":
        return _volume("뒷볼 필러", strength, wide=False)
    if name == "F5_nasolabial":
        return {"팔자 필러": MAIN}
    if name in ("F5_chin", "F5_chin_length"):
        return {"턱끝 필러": MAIN}
    if name in ("F6_lip_volume", "F6_lip_width"):
        return {"립 필러": MAIN}
    if name == "F7_corner_lift":
        return {"마리오네트 보톡스": MAIN}
    if name == "F8_bridge":
        return {"코 필러": MAIN}
    if name == "F8_alar":
        return {"콧볼 보톡스": MAIN}
    if name == "F8_tip":
        return {"코 조각주사": MAIN}
    if name == "F9_wrinkles":
        share = wrinkle_share or {"이마": 1.0, "미간": 1.0}
        top = max(share.values()) or 1.0
        return {f"{part} 보톡스": MAIN * s / top for part, s in share.items() if s > 0}
    if name == "F10_pores":
        return {"스킨보톡스": MAIN, "포텐자": MAIN}
    if name == "F11_scars":
        return {"포텐자": MAIN}
    if name == "F12_firmness":
        return {"써마지": MAIN, "올리지오": MAIN, "인모드": SUB}
    if name == "F13_glow":
        boosters = ["리쥬란", "리투오", "쥬베룩 스킨", "고우리"]
        liked = BOOSTER_ACTIONS.get(booster, boosters)
        return {b: MAIN if b in liked else MAIN * BOOSTER_OTHER for b in boosters}
    if name == "F14_redness":
        return {"혈관 레이저": MAIN, "리쥬란": REF}
    if name == "F15_tone":
        return {"레이저 토닝": MAIN}
    if name == "F16_aegyo_sal":
        return {"애교살 필러": MAIN}
    return {}


# --- 점수 계산 --- ---------------------------------------------------------------
def filter_score(name, strength, areas=None):
    """강도 0~10 -> 0~1. 브러시 필터는 칠한 면적이 작으면 점수를 줄인다."""
    score = max(0.0, min(strength, 10.0)) / 10.0
    if name in BRUSH and areas is not None and name in areas:
        score *= min(1.0, sqrt(max(areas[name], 0.0) / BRUSH_FULL_AREA))
    return score


def _shown(score):
    return round(min(score * 10.0, 10.0), 1)


def _level(shown):
    for threshold, label in LEVELS:
        if shown >= threshold:
            return label
    return None

#가성비/효과위주
def _pick(members, preference):
    """비슷한 시술 그룹의 대표 시술을 고른다."""
    ranked = sorted(members, key=lambda p: (-members[p], -_tier(p), p))
    if preference != "value":
        return ranked[0]
    top = members[ranked[0]]
    close = [p for p in ranked if members[p] > 0 and members[p] >= VALUE_KEEP * top]
    return min(close, key=lambda p: (_tier(p), -members[p], p))


def recommend(edits, areas=None, preference="effect", wrinkle_share=None, booster=None,
              primary=None):
    """규칙 기반 추천.

    edits: {필터 이름: 강도 0~10}
    areas: {브러시 필터 이름: 칠한 면적 / 얼굴 피부 면적 0~1}. 없으면 전체를 칠한 것으로 본다
    preference: "value"(가성비) 또는 "effect"(효과 위주)
    wrinkle_share: F9를 칠한 비율 {"이마": 비율, "미간": 비율}, 알 때만
    booster: None, "regen", "ecm", "collagen" 중 하나 (F13 작용 선호)
    primary: 사용자가 고른 주된 희망 변화(필터 이름). 그 필터의 대표 시술은 점수가 낮아도
             MAX_SHOWN 안에 반드시 넣는다
    """
    if preference not in PREFERENCES:
        raise ValueError(f"preference는 {PREFERENCES} 중 하나여야 합니다")

    used = {}       # 필터 -> 점수
    contrib = {}    # 시술 -> [(필터, 필터 점수, 가중치)]
    for name, strength in edits.items():
        score = filter_score(name, strength, areas)
        if score <= 0:
            continue
        used[name] = score
        for proc, weight in links(name, strength, preference, wrinkle_share, booster).items():
            contrib.setdefault(proc, []).append((name, score, weight))

    proc_score = {p: sum(s * w for _, s, w in c) for p, c in contrib.items()}

    # 그룹은 대표 시술 하나만, 그룹 없는 시술은 각각 한 항목
    entries = []
    groups = {}
    for proc in proc_score:
        g = _group(proc)
        if g:
            groups.setdefault(g, {})[proc] = proc_score[proc]
        else:
            e = _entry(proc, proc_score[proc], contrib[proc], None, {}, preference)
            e["_contrib"] = contrib[proc]
            entries.append(e)

    for g, members in groups.items():
        pick = _pick(members, preference)
        # 그룹 필요도: 필터마다 그룹 안에서 가장 큰 기여 하나만 센다
        best = {}
        for proc in members:
            for name, s, w in contrib[proc]:
                best[name] = max(best.get(name, 0.0), s * w)
        e = _entry(pick, sum(best.values()), contrib[pick], g, members, preference)
        e["_contrib"] = [c for proc in members for c in contrib[proc]]   # 그룹 전체 기여
        entries.append(e)

    for e in entries:
        e["level"] = _level(e["score"])
    shown = sorted((e for e in entries if e["level"]), key=lambda e: (-e["score"], e["procedure"]))

    # 주된 희망 변화: 그 필터가 가장 크게 기여한 항목을 표시하고, 5개 밖이면 마지막 자리와 바꾼다
    if primary in used:
        def part(e):
            return max((sc * w for n, sc, w in e["_contrib"] if n == primary), default=0.0)
        mine = max(shown, key=part, default=None)
        if mine is not None and part(mine) > 0:
            mine["primary"] = True
            if shown.index(mine) >= MAX_SHOWN:
                shown.remove(mine)
                shown.insert(MAX_SHOWN - 1, mine)
    for e in entries:
        e.pop("_contrib", None)
    return {
        "preference": preference,
        "booster": booster,
        "primary": primary if primary in used else None,
        "filters": {n: round(s, 3) for n, s in used.items()},
        "recommendations": shown[:MAX_SHOWN],
        "hidden": [e["procedure"] for e in shown[MAX_SHOWN:]],
    }


def _entry(proc, score, contributions, group, members, preference):
    alternatives = [
        {"procedure": p, "score": _shown(s), "tier": TIER_LABEL[_tier(p)]}
        for p, s in sorted(members.items(), key=lambda kv: -kv[1]) if p != proc and s > 0
    ]
    # 같은 그룹 안의 반대 예산 쪽 시술 ("더 저렴하게 / 더 확실하게" 안내용)
    switch = None
    if alternatives:
        if preference == "value":
            richer = [a for a in alternatives if _tier(a["procedure"]) > _tier(proc)]
            if richer:
                switch = {"label": "더 확실하게", "procedure": richer[0]["procedure"]}
        else:
            cheaper = [a for a in alternatives if _tier(a["procedure"]) < _tier(proc)]
            if cheaper:
                switch = {"label": "더 저렴하게", "procedure": cheaper[0]["procedure"]}
    return {
        "procedure": proc,
        "group": group,
        "tier": TIER_LABEL[_tier(proc)],
        "score": _shown(score),
        "because": [
            {"filter": n, "filter_score": round(s, 3), "weight": round(w, 2)}
            for n, s, w in sorted(contributions, key=lambda c: -c[1] * c[2])
        ],
        "alternatives": alternatives,
        "switch": switch,
        "primary": False,
    }

#LLM에 보낼 데이터 만들기 
# --- LLM 단계 --- --------------------------------------------------------------
def _with_filter_names(result):
    """결과 사본에서 필터 코드를 한글 이름으로 바꾼다 (원본 result는 그대로 둔다)."""
    named = dict(result)
    named["filters"] = {filter_name(n): sc for n, sc in result["filters"].items()}
    named["primary"] = filter_name(result["primary"]) if result.get("primary") else None
    named["recommendations"] = [
        {**e, "because": [{**b, "filter": filter_name(b["filter"])} for b in e["because"]]}
        for e in result["recommendations"]
    ]
    return named


def llm_input(result):
    """LLM에 보낼 데이터: 규칙 결과(필터는 한글 이름) + LLM이 지켜야 할 규칙."""
    return {
        "rule_result": _with_filter_names(result),
        "rules": {
            "procedures": [e["procedure"] for e in result["recommendations"]],
            "max_delta": LLM_MAX_DELTA,
            "levels": {"추천": "6점 이상, 편집이 뚜렷하게 원하는 시술",
                       "고려": "3점 이상, 관련은 있지만 변화가 중간 정도",
                       "참고": "3점 미만, 가벼운 변화라 상담 때 함께 물어볼 정보"},
            "do_not": ["목록에 없는 시술 추가 금지", "등급(추천/고려) 변경 금지", "시술 효과 장담 금지"],
            "reply_format": {
                "adjustments": [{"procedure": "시술 이름", "delta": 0.0, "reason": "점수를 조정한 이유"}],
                "reasons": {"<시술 이름>": "추천 이유, 한두 문장"},
                "summary": "전체 결과를 짧게 요약한 리포트 문구",
                "cautions": ["주의사항 (선택), 예: 시술 간 간격"],
            },
        },
    }


def apply_llm(result, reply):
    """LLM 답변을 정해진 한도 안에서 규칙 결과에 합친다.

    - 결과에 없는 시술에 대한 조정은 버린다
    - 조정값은 ±LLM_MAX_DELTA, 점수는 0~10으로 자른다
    - 등급은 규칙 등급을 유지하고, 조정된 점수는 순서에만 쓴다
    규칙 결과는 "rule_result"에 바꾸지 않고 그대로 돌려준다.
    """
    known = {e["procedure"] for e in result["recommendations"]}
    deltas, dropped = {}, []
    for adj in (reply or {}).get("adjustments", []):
        proc = adj.get("procedure")
        try:
            delta = float(adj.get("delta", 0))
        except (TypeError, ValueError):
            dropped.append(proc)
            continue
        if proc not in known:
            dropped.append(proc)
            continue
        deltas[proc] = {"delta": max(-LLM_MAX_DELTA, min(LLM_MAX_DELTA, delta)),
                        "reason": str(adj.get("reason", ""))}

    reasons = (reply or {}).get("reasons", {})
    adjusted = []
    for e in result["recommendations"]:
        d = deltas.get(e["procedure"], {"delta": 0.0, "reason": ""})
        adjusted.append({
            "procedure": e["procedure"],
            "rule_score": e["score"],
            "score": round(max(0.0, min(10.0, e["score"] + d["delta"])), 1),
            "level": e["level"],
            "delta": d["delta"],
            "delta_reason": d["reason"],
            "reason": str(reasons.get(e["procedure"], "")),
        })
    adjusted.sort(key=lambda a: (-a["score"], a["procedure"]))
    return {
        "rule_result": result,
        "llm_result": {
            "recommendations": adjusted,
            "summary": str((reply or {}).get("summary", "")),
            "cautions": [str(c) for c in (reply or {}).get("cautions", [])],
            "dropped": [p for p in dropped if p is not None],
        },
    }


if __name__ == "__main__":
    import json

    edits = {"F1_jaw_lift": 6, "F2_lower_slim": 4, "F12_firmness": 5, "F13_glow": 7, "F14_redness": 3}
    for pref in PREFERENCES:
        print(f"== {pref} ==")
        print(json.dumps(recommend(edits, preference=pref), ensure_ascii=False, indent=1))
