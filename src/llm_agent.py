# src/llm_agent.py
import os
import json
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Any, Optional


@dataclass
class LLMConfig:
    provider: str = "dummy"          # dummy|openai|anthropic|gemini
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 256
    seed: Optional[int] = None
    base_url: Optional[str] = None


def _extract_json(text: str) -> Dict[str, Any]:
    """
    Lenient JSON extraction: tolerates markdown code fences and
    leading/trailing prose. Raises ValueError if no JSON object found.
    """
    t = text.strip()
    if t.startswith("```"):
        # strip ```json ... ``` fences
        t = t.split("```", 2)[1]
        if t.startswith("json"):
            t = t[4:]
        t = t.strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    start = t.find("{")
    end = t.rfind("}")
    if start >= 0 and end > start:
        return json.loads(t[start:end + 1])
    raise ValueError("No JSON object found in LLM output")


def _with_retries(fn, n_retries: int = 3, base_wait: float = 2.0):
    """Call fn() with exponential backoff on exceptions (rate limits etc.)."""
    last = None
    for attempt in range(n_retries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            if attempt < n_retries:
                time.sleep(base_wait * (2 ** attempt))
    raise last


class BaseLLM:
    def score_candidates(self, agent_ctx: Dict[str, Any], candidates: List[str], top_k: int) -> Dict[str, float]:
        raise NotImplementedError


# =========================
# Dummy LLM (baseline / fallback)
# =========================
class DummyLLM(BaseLLM):
    """
    community を使わない擬似LLM：
    個人特性（Extraversion）・クラス気候（friction）に基づいてスコアを返す
    """

    def score_candidates(self, agent_ctx: Dict[str, Any], candidates: List[str], top_k: int) -> Dict[str, float]:
        E = float(agent_ctx.get("BFI_E_z", 0.0))
        base = float(agent_ctx.get("base_rate", 0.15))

        beta_E = float(agent_ctx.get("beta_E", 0.15))  # ★探索/固定する係数
        beta_fric = float(agent_ctx.get("beta_friction", 0.2))

        fric = float(agent_ctx.get("CCI_friction_z", 0.0)) if agent_ctx.get("use_climate", True) else 0.0

        # 個人の「相互作用しやすさ」(0..1) を作る（communityボーナス無し）
        base_prop = base
        if agent_ctx.get("use_persona", True):
            base_prop += beta_E * E
        base_prop -= beta_fric * max(0.0, fric)

        base_prop = max(0.0, min(1.0, float(base_prop)))

        # 再現性
        rng_seed = agent_ctx.get("rng_seed", None)
        rnd = random.Random(int(rng_seed)) if rng_seed is not None else random

        out: Dict[str, float] = {}
        for cid in candidates:
            # 候補ごとの差は微小ノイズのみ（community情報は入れない）
            s = base_prop + 0.02 * rnd.random()
            out[cid] = max(0.0, min(1.0, float(s)))

        return dict(sorted(out.items(), key=lambda x: x[1], reverse=True)[:top_k])


# =========================
# API-backed LLMs (OpenAI / Anthropic / Gemini)
# =========================
class APILLMBase(BaseLLM):
    """
    プロバイダ共通ロジック（プロンプト構築・候補サンプリング・JSONパース・
    リトライ・Dummyフォールバック）。プロンプトは全プロバイダで同一。
    """

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    def _call_api(self, prompt: str) -> str:
        raise NotImplementedError

    def _sample_candidates(self, candidates: List[str], max_pool: int, rng_seed: Optional[int]) -> List[str]:
        if len(candidates) <= max_pool:
            return candidates
        if rng_seed is not None:
            rnd = random.Random(int(rng_seed))
            return rnd.sample(candidates, k=max_pool)
        return random.sample(candidates, k=max_pool)

    def _build_prompt(self, payload: Dict[str, Any]) -> str:
        # ws2 (icml-exploration): "variable_prompt" changes ONLY the volume
        # constraint line (pilot showed models fill to the limit regardless —
        # kept for documentation); threshold-based "variable" uses the
        # byte-identical CaEAI prompt and applies volume mechanically.
        if payload.get("choice_mode") == "variable_prompt":
            volume_line = ("- Provide between 0 and top_k items, sorted by descending score. "
                           "Include ONLY candidates you would plausibly interact with; "
                           'return an empty list ({"scores": []}) if none.\n')
        elif payload.get("choice_mode") == "score_all":
            volume_line = ("- Score EVERY candidate: return exactly one entry per candidate id "
                           "(top_k equals the number of candidates), sorted by descending score.\n")
        else:
            volume_line = "- Provide up to top_k items, sorted by descending score.\n"
        return (
            "You are a decision-making agent in a classroom social network simulation.\n"
            "Given the input JSON, score each candidate in [0,1] where higher means more likely to interact next.\n"
            "Return ONLY valid JSON. Do not include any extra text.\n\n"
            "Required output JSON schema:\n"
            "{\n"
            '  "scores": [\n'
            '    {"id": "CANDIDATE_ID", "score": 0.0}\n'
            "  ]\n"
            "}\n\n"
            "Constraints:\n"
            "- Use only candidate ids provided in input JSON.\n"
            + volume_line +
            "- score must be a number between 0 and 1.\n\n"
            "Input JSON:\n"
            f"{json.dumps(payload, ensure_ascii=False)}\n"
        )

    def score_candidates(self, agent_ctx: Dict[str, Any], candidates: List[str], top_k: int) -> Dict[str, float]:
        # ---- candidate pool ----
        max_pool = int(agent_ctx.get("llm_candidate_pool", 30))
        rng_seed = agent_ctx.get("rng_seed", self.cfg.seed)
        cand = self._sample_candidates(candidates, max_pool, rng_seed)

        include_params = bool(agent_ctx.get("llm_include_params", False))
        use_persona = bool(agent_ctx.get("use_persona", True))
        use_climate = bool(agent_ctx.get("use_climate", True))

        # ---- ID permutation control（llm_id_permute=1 のとき）----
        # 表示IDを run 単位の全単射で置換し、LLM の任意の ID 選好と
        # 実IDの対応を切る。返答は実IDに逆写像してから返す。
        perm = None
        if bool(agent_ctx.get("llm_id_permute", False)):
            perm = agent_ctx.get("id_permutation") or None
        if perm:
            disp = {c: perm[c] for c in cand}   # real -> displayed
            inv = {v: k for k, v in disp.items()}
            self_disp = perm.get(str(agent_ctx.get("student_id")),
                                 agent_ctx.get("student_id"))
        else:
            disp, inv = None, None
            self_disp = agent_ctx.get("student_id")

        # ---- base payload（paramsなしがデフォルト）----
        # 注意: キー順序は既存実験のプロンプトと一致させたまま。
        # アブレーション時（use_persona/use_climate = False）は
        # 該当する特性キーを payload に「入れない」（情報を実際に除去）。
        payload = {"self_id": self_disp}
        tkeys = agent_ctx.get("trait_keys")
        if tkeys and set(tkeys) != {"BFI_E_z", "BFI_A_z", "BFI_C_z", "BFI_N_z",
                                    "BFI_O_z", "CCI_friction_z",
                                    "CCI_satisfaction_z", "CCI_closeness_z"}:
            # dataset-generic persona block (ClassNetBench public/synthetic data)
            if use_persona:
                for k in tkeys:
                    payload[k] = agent_ctx.get(k)
        else:
            # in-vivo layout: byte-identical to the original study prompt
            if use_persona:
                # Big Five
                payload["BFI_E_z"] = agent_ctx.get("BFI_E_z")
                payload["BFI_A_z"] = agent_ctx.get("BFI_A_z")
                payload["BFI_C_z"] = agent_ctx.get("BFI_C_z")
                payload["BFI_N_z"] = agent_ctx.get("BFI_N_z")
                payload["BFI_O_z"] = agent_ctx.get("BFI_O_z")
            if use_climate:
                # Classroom Climate
                payload["CCI_friction_z"] = agent_ctx.get("CCI_friction_z")
                payload["CCI_satisfaction_z"] = agent_ctx.get("CCI_satisfaction_z")
                payload["CCI_closeness_z"] = agent_ctx.get("CCI_closeness_z")
        # trait-aware 変種: 候補者の特性を payload に含める
        # （既定 OFF。OFF のとき候補は ID のみ＝既存実験と同一プロンプト）
        cand_traits = agent_ctx.get("candidate_traits") or {}
        if bool(agent_ctx.get("llm_candidate_traits", False)) and cand_traits:
            def _keep(k):
                if k.startswith("BFI_"):
                    return use_persona
                if k.startswith("CCI_"):
                    return use_climate
                return True
            cand_payload = [
                {"id": (disp[cid] if disp else cid),
                 **{k: v for k, v in cand_traits.get(cid, {}).items() if _keep(k)}}
                for cid in cand
            ]
        else:
            cand_payload = [disp[c] for c in cand] if disp else cand

        # ws2 memory axis: annotate candidates with interaction history
        # (candidate_history: {real_id: {"past_interactions": n, "reciprocated": b}})
        hist = agent_ctx.get("candidate_history") or {}
        if bool(agent_ctx.get("llm_history", False)) and hist:
            annotated = []
            for entry, cid in zip(cand_payload, cand):
                base = entry if isinstance(entry, dict) else {"id": entry}
                h = hist.get(cid, {})
                base["past_interactions"] = int(h.get("past_interactions", 0))
                base["reciprocated"] = bool(h.get("reciprocated", False))
                annotated.append(base)
            cand_payload = annotated

        payload.update({
            "use_persona": use_persona,
            "use_climate": use_climate,
            "candidates": cand_payload,
            "top_k": int(top_k),
        })
        choice_mode = str(agent_ctx.get("choice_mode", "topk"))
        if choice_mode in ("variable_prompt", "score_all"):
            payload["choice_mode"] = choice_mode

        # ★ ここが重要：paramsは「後から条件付きで」追加
        if include_params:
            payload["params"] = {
                "base_rate": agent_ctx.get("base_rate"),
                "beta_E": agent_ctx.get("beta_E"),
                "beta_friction": agent_ctx.get("beta_friction"),
            }

        prompt = self._build_prompt(payload)

        try:
            text = _with_retries(lambda: self._call_api(prompt))
            data = _extract_json(text)
            pairs = data.get("scores", [])

            valid = set(cand) if inv is None else set(inv)
            out: Dict[str, float] = {}
            for item in pairs:
                cid = item.get("id")
                sc = item.get("score")
                if cid in valid:
                    real = cid if inv is None else inv[cid]
                    out[str(real)] = max(0.0, min(1.0, float(sc)))
            agent_ctx["llm_n_returned"] = len(out)  # before zero-padding

            # 足りない分は0埋め（variable_prompt モードでは埋めない: 空選択を許容。
            # threshold 型 "variable" は 0.0 埋めが閾値で落ちるため無害）
            if choice_mode != "variable_prompt":
                while len(out) < min(top_k, len(cand)):
                    for cid in cand:
                        if cid not in out:
                            out[cid] = 0.0
                            break

            return dict(sorted(out.items(), key=lambda x: x[1], reverse=True)[:top_k])

        except Exception:
            agent_ctx["llm_fallback"] = True
            return DummyLLM().score_candidates(agent_ctx, cand, top_k)


class LocalLLM(APILLMBase):
    """OpenAI-compatible endpoint (open-weight models via vLLM/ollama on the
    LAN DGX Spark cluster). Uses Chat Completions; base_url from LOCAL_BASE_URL
    or cfg.base_url. No data leaves the LAN (open-weight replication for ICLR).
    """

    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        from openai import OpenAI
        base = os.getenv("LOCAL_BASE_URL", getattr(cfg, "base_url", None)
                         or "http://127.0.0.1:8010/v1")
        self.client = OpenAI(base_url=base, api_key="local")

    def _call_api(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.cfg.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=float(self.cfg.temperature),
            max_tokens=int(self.cfg.max_tokens),
        )
        text = resp.choices[0].message.content
        if not text:
            raise RuntimeError("empty content from local endpoint")
        return text


class OpenAILLM(APILLMBase):
    """OpenAI Responses API を用いた実装。"""

    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        from openai import OpenAI
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def _call_api(self, prompt: str) -> str:
        resp = self.client.responses.create(
            model=self.cfg.model,
            input=prompt,
            temperature=float(self.cfg.temperature),
        )
        text = getattr(resp, "output_text", None)
        if not text:
            raise RuntimeError("No output_text from OpenAI")
        return text


class AnthropicLLM(APILLMBase):
    """Anthropic Messages API を用いた実装。"""

    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        import anthropic
        self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    _omit_temperature = False

    def _call_api(self, prompt: str) -> str:
        import anthropic
        kwargs = dict(
            model=self.cfg.model,
            max_tokens=int(self.cfg.max_tokens),
            messages=[{"role": "user", "content": prompt}],
        )
        if not self._omit_temperature:
            kwargs["temperature"] = float(self.cfg.temperature)
        try:
            resp = self.client.messages.create(**kwargs)
        except anthropic.BadRequestError as e:
            # Claude 5 系は temperature が廃止されている
            if "temperature" in str(e) and not self._omit_temperature:
                type(self)._omit_temperature = True
                kwargs.pop("temperature", None)
                resp = self.client.messages.create(**kwargs)
            else:
                raise
        parts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
        if not parts:
            raise RuntimeError("No text content from Anthropic")
        return "".join(parts)


class GeminiLLM(APILLMBase):
    """Google Gemini API (google-genai SDK) を用いた実装。"""

    def __init__(self, cfg: LLMConfig):
        super().__init__(cfg)
        from google import genai
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    def _call_api(self, prompt: str) -> str:
        from google.genai import types
        cfg_kwargs = dict(
            temperature=float(self.cfg.temperature),
            max_output_tokens=int(self.cfg.max_tokens),
        )
        # 思考トークンを無効化（コスト・決定性・max_output_tokens枯渇防止）
        # 2.5系: thinking_budget=0 / 3系以降: thinking_level="minimal"
        if "2.5" in self.cfg.model:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        elif "gemini-3" in self.cfg.model:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
        resp = self.client.models.generate_content(
            model=self.cfg.model,
            contents=prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        text = getattr(resp, "text", None)
        if not text:
            raise RuntimeError("No text from Gemini")
        return text


class RandomScoreLLM(BaseLLM):
    """Random-score control baseline.

    Uses candidate sampling IDENTICAL to the API-backed LLMs (pool of
    llm_candidate_pool candidates drawn with the same per-decision rng_seed),
    but assigns i.i.d. Uniform(0,1) scores. Isolates the contribution of the
    LLM's choice behavior itself: any structural property the LLM variants
    beat this baseline on is attributable to the LLM's scoring, not to the
    candidate-sampling or edge-update machinery.
    """

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    def score_candidates(self, agent_ctx: Dict[str, Any], candidates: List[str], top_k: int) -> Dict[str, float]:
        max_pool = int(agent_ctx.get("llm_candidate_pool", 30))
        rng_seed = agent_ctx.get("rng_seed", self.cfg.seed)
        if len(candidates) <= max_pool:
            cand = candidates
        else:
            cand = random.Random(int(rng_seed)).sample(candidates, k=max_pool)
        # score stream offset so it is independent of the pool-sampling stream
        rnd = random.Random(int(rng_seed) + 777_001)
        # ws2: if an empirical score distribution is supplied (twin_scores),
        # draw i.i.d. from it so magnitude-dependent mechanisms (e.g. the
        # variable-mode select_threshold) act comparably on twin and LLM;
        # identity assignment stays fully random either way.
        dist = agent_ctx.get("twin_scores")
        if dist:
            out = {cid: float(rnd.choice(dist)) for cid in cand}
        else:
            out = {cid: rnd.random() for cid in cand}

        # ws2 variable-volume twins:
        #   twin_count (int) — exact selection count for this decision
        #     (volume-matched control: drawn upstream from the LLM run's
        #      empirical count distribution);
        #   else choice_mode == "variable" — neutral prior Uniform{0..top_k}
        #     (used during twin-based calibration, before any LLM run exists).
        k = top_k
        if agent_ctx.get("twin_count") is not None:
            k = max(0, min(int(agent_ctx["twin_count"]), len(cand)))
        return dict(sorted(out.items(), key=lambda x: x[1], reverse=True)[:k])




class SyntheticPolicy(BaseLLM):
    """Ground-truth mechanism policies for audit validation (ICML ws: does the
    audit certify a KNOWN mechanism's component signature, and nothing else?).

    cfg.model selects the mechanism:
      random      uniform scores (should certify nothing)
      homophily   prefer trait-similar candidates          (needs candidate_traits)
      popularity  prefer high focal-trait candidates       (needs candidate_traits)
      triadic     prefer candidates sharing neighbors      (oracle graph)
      reciprocity prefer candidates who chose ego before   (oracle history)
      memory      reinforce previously chosen candidates   (oracle history)

    Candidate-pool sampling is identical to the API/random policies. Oracle
    state (graph, directed history) is provided by simulate via ctx; synthetic
    policies may read it -- the audit machinery never does.
    """

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self.mech = str(cfg.model)

    def score_candidates(self, agent_ctx: Dict[str, Any], candidates: List[str], top_k: int) -> Dict[str, float]:
        import math
        max_pool = int(agent_ctx.get("llm_candidate_pool", 30))
        rng_seed = int(agent_ctx.get("rng_seed", self.cfg.seed or 0))
        if len(candidates) <= max_pool:
            cand = candidates
        else:
            cand = random.Random(rng_seed).sample(candidates, k=max_pool)
        rnd = random.Random(rng_seed + 424_243)
        me = str(agent_ctx.get("student_id"))
        traits = agent_ctx.get("candidate_traits") or {}
        G = agent_ctx.get("oracle_graph")
        hist = agent_ctx.get("oracle_hist") or {}
        tkeys = sorted(traits.get(cand[0], {}).keys()) if traits.get(cand[0]) else []

        def zvec(cid):
            return [float(traits.get(cid, {}).get(k, 0.0)) for k in tkeys]

        out: Dict[str, float] = {}
        for j in cand:
            eps = 0.05 * rnd.random()
            if self.mech == "random":
                s = rnd.random()
            elif self.mech == "homophily":
                zi, zj = zvec(me), zvec(j)
                d = math.sqrt(sum((a - b) ** 2 for a, b in zip(zi, zj))) if zi else 0.0
                s = math.exp(-d / 2.0) + eps
            elif self.mech == "popularity":
                focal = tkeys[0] if tkeys else None
                s = 1.0 / (1.0 + math.exp(-float(traits.get(j, {}).get(focal, 0.0)))) + eps \
                    if focal else rnd.random()
            elif self.mech == "triadic":
                cn = 0
                if G is not None and G.has_node(me) and G.has_node(j):
                    cn = len(set(G.neighbors(me)) & set(G.neighbors(j)))
                s = 1.0 - math.exp(-0.8 * cn) + eps
            elif self.mech == "reciprocity":
                s = (0.9 if hist.get((j, me), 0) > 0 else 0.1) + eps
            elif self.mech == "memory":
                s = 1.0 - math.exp(-0.8 * hist.get((me, j), 0)) + eps
            else:
                raise ValueError(f"unknown synthetic mechanism: {self.mech}")
            out[j] = max(0.0, min(1.0, float(s)))
        return dict(sorted(out.items(), key=lambda x: x[1], reverse=True)[:top_k])


def build_llm(cfg: LLMConfig) -> BaseLLM:
    if cfg.provider == "openai":
        return OpenAILLM(cfg)
    if cfg.provider == "anthropic":
        return AnthropicLLM(cfg)
    if cfg.provider == "gemini":
        return GeminiLLM(cfg)
    if cfg.provider == "local":
        return LocalLLM(cfg)
    if cfg.provider == "random":
        return RandomScoreLLM(cfg)
    if cfg.provider == "synthetic":
        return SyntheticPolicy(cfg)
    return DummyLLM()

