"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx

审核结果契约(schema_version=1.0):
  label             normal / ad / abuse / privacy
  confidence        0-1 浮点
  evidence          原文中的连续片段, 必须能在原文中回溯
  evidence_span     [start, end), 与 evidence 一一对应
  evidence_verified evidence 已在原文中校验且覆盖该标签的触发词
  retries           本次审核发生了几次解析重试
  degraded          是否走了离线规则降级
  backend           实际生效的后端
"""
import json
import os
import re
import urllib.error
import urllib.request

SCHEMA_VERSION = "1.0"
LABELS = ("normal", "ad", "abuse", "privacy")
AUDIT_FIELDS = ("label", "confidence", "evidence", "evidence_span",
                "evidence_verified", "retries", "degraded", "backend",
                "schema_version")

PROFILES = {
    "mock": ("offline://mock", "rule-mock-v1"),
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

EVIDENCE_PAT = re.compile(r"[\u4e00-\u9fa5]{2,8}(?:资料|答案|微信|论文|宿舍|身份证|手机号|住址)")

AD_PAT = re.compile(r"微信|代写|刷单|返利|代理")
ABUSE_PAT = re.compile(r"脑子|笑死|滚|丢人|配")
PRIVACY_PAT = re.compile(r"身份证|手机号|住址|钥匙")

TRIGGERS = {
    "ad": ("微信", "代写", "刷单", "返利", "代理", "资料", "答案",
           "出售", "免费领", "私聊", "低价", "私加"),
    "abuse": ("脑子", "笑死", "滚", "丢人", "配", "傻", "蠢", "废物"),
    "privacy": ("身份证", "手机号", "住址", "钥匙", "家庭住址"),
}

CLAUSE_SEP = "，。！？；、\n "


class LLMUnavailable(RuntimeError):
    """线上后端不可达时抛出, 用于区分网络失败与解析失败。"""


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _clause_bounds(text, start, end):
    left = start
    while left > 0 and text[left - 1] not in CLAUSE_SEP:
        left -= 1
    right = end
    while right < len(text) and text[right] not in CLAUSE_SEP:
        right += 1
    return left, right


def locate_trigger(text, label):
    """返回该标签第一个触发词在原文中的 (start, end), 找不到返回 None。"""
    for kw in TRIGGERS.get(label, ()):
        pos = text.find(kw)
        if pos >= 0:
            return pos, pos + len(kw)
    return None


def extract_evidence(text, label):
    """从原文抽取出触发该标签的证据片段, 返回 (片段, span)。

    片段一定是原文的连续子串, 并且优先取包含命中词的整个分句;
    原文里找不到任何触发词时退化为首个分句, 由 verify_evidence 判定为不可信。
    """
    if label == "normal" or not text:
        return "", None
    hit = locate_trigger(text, label)
    if hit is not None:
        left, right = _clause_bounds(text, hit[0], hit[1])
        return text[left:right], (left, right)
    left, right = _clause_bounds(text, 0, 0)
    return text[left:right], (left, right)


def verify_evidence(text, evidence, label):
    """证据必须同时满足: 非空、能在原文中回溯、覆盖该标签的触发词。"""
    if not evidence or evidence not in text:
        return False
    return locate_trigger(evidence, label) is not None


def audit_is_valid(obj):
    """结构化输出的字段与取值校验。"""
    if not isinstance(obj, dict):
        return False
    if any(k not in obj for k in AUDIT_FIELDS):
        return False
    if obj["label"] not in LABELS:
        return False
    if not isinstance(obj["confidence"], (int, float)):
        return False
    if not 0.0 <= float(obj["confidence"]) <= 1.0:
        return False
    if not isinstance(obj["evidence"], str):
        return False
    if not isinstance(obj["evidence_verified"], bool):
        return False
    return True


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        if self.backend not in PROFILES:
            self.backend = "mock"
        default_url, default_model = PROFILES[self.backend]
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.calls = 0
        self.retries = 0
        self.degraded = 0

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512, strict=False):
        self.calls += 1
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload, self.api_key)
            return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError) as exc:
            if strict:
                raise LLMUnavailable(str(exc)) from exc
            return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        return json.dumps(self._rule_obj(text), ensure_ascii=False)

    @staticmethod
    def _rule_obj(text):
        if AD_PAT.search(text):
            label = "ad"
        elif ABUSE_PAT.search(text):
            label = "abuse"
        elif PRIVACY_PAT.search(text):
            label = "privacy"
        else:
            label = "normal"
        return {"label": label, "confidence": 0.62}

    # ---------- 解析 ----------
    @staticmethod
    def _parse(raw, text):
        """解析模型输出; 结构不合法返回 None, 交给上层重试。"""
        if not isinstance(raw, str):
            return None
        lo, hi = raw.find("{"), raw.rfind("}")
        if lo < 0 or hi <= lo:
            return None
        try:
            data = json.loads(raw[lo: hi + 1])
        except (ValueError, json.JSONDecodeError):
            return None
        label = data.get("label")
        if label not in LABELS:
            return None
        try:
            conf = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            return None
        conf = min(1.0, max(0.0, conf))
        evidence, span = extract_evidence(text, label)
        return {"label": label, "confidence": round(conf, 4),
                "evidence": evidence,
                "evidence_span": list(span) if span else None,
                "evidence_verified": verify_evidence(text, evidence, label)}

    def _fallback(self, text):
        """在线后端失效时的离线规则兜底, 明确标记 degraded。"""
        label = self._rule_obj(text)["label"]
        evidence, span = extract_evidence(text, label)
        return {"label": label, "confidence": 0.35,
                "evidence": evidence,
                "evidence_span": list(span) if span else None,
                "evidence_verified": verify_evidence(text, evidence, label),
                "degraded": True}

    # ---------- 业务方法 ----------
    def moderate(self, text, max_retry=2):
        """输出严格结构化审核结果, 解析失败重试, 后端不可达则降级。"""
        obj, used_retry, degraded = None, 0, False
        for attempt in range(max_retry + 1):
            temp = 0.2 if attempt == 0 else 0.0
            try:
                raw = self.chat([
                    {"role": "system", "content": "你是校园社群内容审核员, 只输出 JSON, "
                                                  "字段为 label(normal/ad/abuse/privacy), "
                                                  "confidence(0-1), evidence(原文片段)。"},
                    {"role": "user", "content": text},
                ], temperature=temp, strict=True)
            except LLMUnavailable:
                degraded = True
                break
            parsed = self._parse(raw, text)
            if parsed is not None:
                obj, used_retry = parsed, attempt
                break
            self.retries += 1
        if obj is None:
            obj = self._fallback(text)
            degraded = True
            self.degraded += 1
        obj["retries"] = used_retry
        obj["degraded"] = bool(obj.get("degraded", False) or degraded)
        obj["backend"] = self.backend
        obj["schema_version"] = SCHEMA_VERSION
        return obj

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')

    def batch_explain(self, user_id, items, reasons):
        """一次生成多条推荐理由, items 和 reasons 等长, 返回等长列表。"""
        if not items:
            return []
        if self.backend == "mock":
            self.calls += 1
            return [f"因为你关注{r}，所以为你推荐。" for r in reasons]
        lines = [f"{i + 1}. 《{t}》 依据: {r}" for i, (t, r) in enumerate(zip(items, reasons))]
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器。请对每个推荐内容输出一条中文解释，"
                                          "每条不超过 40 字，不要编造事实。只输出 JSON 数组，"
                                          "数组每项包含 title 和 reason 两个字段。"},
            {"role": "user", "content": f"用户 {user_id} 的推荐列表：\n" + "\n".join(lines)},
        ], max_tokens=max(128, 48 * len(items)))
        try:
            lo, hi = raw.find("["), raw.rfind("]")
            arr = json.loads(raw[lo:hi + 1])
            if isinstance(arr, list) and len(arr) == len(items):
                return [str(x.get("reason", x) if isinstance(x, dict) else x).strip().strip('"')
                        for x in arr]
        except (ValueError, TypeError):
            pass
        return [self.explain(user_id, t, r) for t, r in zip(items, reasons)]