"""裁判 prompt A/B(v2):多跳说明(弱) vs 最终版“新实体即必需”说明,6 例(含干扰段)。

环境变量(必填):
  JUDGE_BASE_URL  OpenAI 兼容 base, 形如 http://<host>:<port>/v1(自动拼接 /chat/completions)
  JUDGE_MODEL     端点接受的模型名
"""
import os

import requests

BASE = os.environ.get("JUDGE_BASE_URL", "").strip()
M = os.environ.get("JUDGE_MODEL", "").strip()
if not (BASE and M):
    raise SystemExit("请先 export JUDGE_BASE_URL 与 JUDGE_MODEL(OpenAI 兼容端点)。")
URL = f"{BASE.rstrip('/')}/chat/completions"
SYS="你是证据判决器。只输出一个 0 到 1 之间的概率数字,表示候选段落是否为回答问题所必需的证据。不要输出其他任何文字。"
def j(user):
    r=requests.post(URL,json={"model":M,"messages":[{"role":"system","content":SYS},{"role":"user","content":user}],"temperature":0,"max_tokens":8},timeout=30,proxies={'http':None,'https':None})
    r.raise_for_status(); return r.json()["choices"][0]["message"]["content"]

cases=[
 ("C5a","青山新能源的主力车型在哪届车展上首次亮相?","青山新能源公司的主力车型是“山水”系列电动车。","",1),
 ("C5b","青山新能源的主力车型在哪届车展上首次亮相?","“山水”系列电动车于2024年成都国际车展首次亮相。","青山新能源公司的主力车型是“山水”系列电动车。",1),
 ("C8a","乌镇影业的摄影棚基地所在地是哪类著名城市?","乌镇影业的摄影棚基地坐落在浙江省绍兴市。","",1),
 ("C8b","乌镇影业的摄影棚基地所在地是哪类著名城市?","绍兴市是国家历史文化名城,以水乡古镇闻名。","乌镇影业的摄影棚基地坐落在浙江省绍兴市。",1),
 ("C5d","青山新能源的主力车型在哪届车展上首次亮相?","青山新能源在长沙设有售后服务中心。","",0),
 ("C8d","乌镇影业的摄影棚基地所在地是哪类著名城市?","乌镇影业投资拍摄了多部古装电影。","",0),
]
uA=lambda q,c,ctx: f"问题:{q}\n\n本题是多跳问题:可能需要把多个段落依次串联才能回答(例如“A在X市”+“X市在Y省”+“Y省在Z区域”)。\n\n候选段落:{c}" + (f"\n\n已选上下文:{ctx}" if ctx else "") + "\n\n请判断:候选段落是否是回答该问题推理链上不可或缺的一环(包括“不能单独回答问题,但是衔接上下跳所必需”的情况)。"
uB=lambda q,c,ctx: f"问题:{q}\n\n本题是多跳问题:回答需要把多个段落依次串联(例如“A在X市”+“X市在Y省”+“Y省在Z区域”)。候选段落只要提供了问题本身尚未包含的新实体或新关系(即使它与问题用词重叠),就是对推理链必需的。\n\n候选段落:{c}" + (f"\n\n已选上下文:{ctx}" if ctx else "") + "\n\n请判断:候选段落是否为回答该问题不可或缺的一环(包括“不能单独回答问题,但是衔接上下跳所必需”的情况)。"
for tag,q,c,ctx,expect in cases:
    ra,rb=j(uA(q,c,ctx)),j(uB(q,c,ctx))
    mark="OK" if (int(float(ra))==expect and int(float(rb))==expect) else ("B-BETTER" if int(float(rb))==expect and int(float(ra))!=expect else "FAIL")
    print(f"{tag} expect={expect} A={ra!r} B={rb!r} -> {mark}")
