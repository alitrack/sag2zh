"""裁判(JEV)冒烟:对 OpenAI 兼容端点打一发,打印 raw 回复与耗时。

环境变量(必填):
  JUDGE_BASE_URL  OpenAI 兼容 base, 形如 http://<host>:<port>/v1(自动拼接 /chat/completions)
  JUDGE_MODEL     端点接受的模型名
"""
import os
import time

import requests

BASE = os.environ.get("JUDGE_BASE_URL", "").strip()
MODEL = os.environ.get("JUDGE_MODEL", "").strip()
if not (BASE and MODEL):
    raise SystemExit("请先 export JUDGE_BASE_URL 与 JUDGE_MODEL(OpenAI 兼容端点)。")
JUDGE_URL = f"{BASE.rstrip('/')}/chat/completions"
SYS = "你是证据判决器。只输出一个 0 到 1 之间的概率数字,表示候选段落是否为回答问题所必需的证据。不要输出其他任何文字。"
def judge(question, passage, context=""):
    user = f"问题:{question}\n\n候选段落:{passage}\n" + (f"已选上下文:{context}" if context else "")
    r = requests.post(JUDGE_URL, json={
        "model": MODEL,
        "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}],
        "temperature": 0, "max_tokens": 8},
        timeout=30, proxies={'http': None, 'https': None})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
t0 = time.time()
out = judge("A公司总部所在的省份是?", "杭州是浙江省的省会城市。")
print(f"raw={out!r} elapsed={time.time()-t0:.2f}s")
