"""裁判 prompt A/B(v1):朴素模板 vs 加多跳说明,3 例。

环境变量(必填):
  JUDGE_BASE_URL  OpenAI 兼容 base, 形如 http://<host>:<port>/v1(自动拼接 /chat/completions)
  JUDGE_MODEL     端点接受的模型名
"""
import os
import time

import requests

BASE = os.environ.get("JUDGE_BASE_URL", "").strip()
M = os.environ.get("JUDGE_MODEL", "").strip()
if not (BASE and M):
    raise SystemExit("请先 export JUDGE_BASE_URL 与 JUDGE_MODEL(OpenAI 兼容端点)。")
URL = f"{BASE.rstrip('/')}/chat/completions"
SYS="你是证据判决器。只输出一个 0 到 1 之间的概率数字,表示候选段落是否为回答问题所必需的证据。不要输出其他任何文字。"
def j(user):
    t0=time.time()
    r=requests.post(URL,json={"model":M,"messages":[{"role":"system","content":SYS},{"role":"user","content":user}],"temperature":0,"max_tokens":8},timeout=30,proxies={'http':None,'https':None})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"], round(time.time()-t0,2)

q="星澜科技总部所在省份位于我国哪个区域?"
d1="星澜科技是一家总部位于杭州市的软件企业。"
d2="杭州是浙江省的省会城市。"
d3="浙江省位于我国东部地区。"
distr="2022年杭州举办了亚洲运动会。"

# A: 朴素(现用)
uA=f"问题:{q}\n\n候选段落:{d2}\n\n已选上下文:{d1}"
# B: 加多跳说明
uB=f"""问题:{q}

本题是多跳问题:可能需要把多个段落依次串联才能回答(例如“A在X市”+“X市在Y省”+“Y省在Z区域”)。

候选段落:{d2}

已选上下文:{d1}

请判断:候选段落是否是回答该问题推理链上不可或缺的一环(包括“不能单独回答问题,但是衔接上下跳所必需”的情况)。"""
for name,u in [("A朴素",uA),("B多跳说明",uB)]:
    for cand,label in [(d2,"gold-二跳"),(d3,"gold-三跳"),(distr,"干扰")]:
        uu=u.replace(f"候选段落:{d2}",f"候选段落:{cand}")
        raw,dt=j(uu)
        print(f"{name} | {label}: raw={raw!r} {dt}s")
