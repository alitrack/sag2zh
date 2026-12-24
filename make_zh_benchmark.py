"""Build conservative Chinese geography fixtures from SAG2ZH title/newline/body docs."""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path


CITY = re.compile(r'中华人民共和国([一-龥]{2,3}省)下[辖轄]的?地[级級]市')
CAPITAL = re.compile(r'省[会會](?:位于|为|是|及最大城市是)?([一-龥]{1,6}市)(?=[，。；])')
SHORT = re.compile(r'简称[“「]?([一-龥])(?=[”」，。、或])')


ALIAS = re.compile(r'(?:别称|又称)[“「]?([一-龥]{2,5})(?=[”」，。、])')


def province(title, body, names):
    if not title.endswith('市') or not body.startswith(title):
        return None
    first = body.split('。')[0]
    matches = CITY.findall(first)
    if len(matches) == 1 and matches[0] in names and '\n' not in first:
        return matches[0]
    return None


def paths(docs):
    for city, body in sorted(docs.items()):
        prov = province(city, body, docs)
        if not prov or prov in city or not docs[prov].startswith(prov):
            continue
        for path in [(city, prov)] + [(city, prov, cap) for cap in
                CAPITAL.findall(docs[prov]) if cap in docs and cap != city
                and cap not in body and cap not in city and docs[cap].startswith(cap)]:
            pattern = SHORT if len(path) == 2 else ALIAS
            fact = pattern.search(docs[path[-1]].split('。')[0])
            if fact and all(fact[1] not in t + docs[t] for t in path[:-1]):
                yield path, fact[1]


def norm(text):
    return ''.join(unicodedata.normalize('NFKC', text).split()).casefold()


def read_docs(rows):
    docs = {}
    for row in rows:
        title, _, body = row['text'].partition('\n')
        if not title.strip() or not body.strip() or title in docs:
            raise ValueError('expected unique title and nonempty body')
        docs[title] = body
    return docs


def check(*splits):
    seen = set()
    for split in splits:
        if [d['id'] for d in split['docs']] != list(range(len(split['docs']))):
            raise ValueError('invalid document ids')
        docs = read_docs(split['docs'])
        keys = {(field, norm(value)) for t, b in docs.items()
                for field, value in [('title', t), ('body', b)]}
        if keys & seen:
            raise ValueError('cross-split document overlap')
        seen.update(keys)
        if {q['hops'] for q in split['questions']} != {2, 3}:
            raise ValueError('need both hop lengths in each split')
        valid = set(paths(docs))
        titles = list(docs)
        if len({q['qid'] for q in split['questions']}) != len(split['questions']):
            raise ValueError('duplicate question')
        for q in split['questions']:
            if (len(q['gold']) != q['hops'] or
                    q['first_hop'] != q['gold'][:1] or q['second_hop_gold'] != q['gold'][1:2] or
                    any(not 0 <= i < len(titles) for i in q['gold']) or
                    (tuple(titles[i] for i in q['gold']), q['answer']) not in valid):
                raise ValueError('unsupported evidence path')


def build(docs):
    groups = defaultdict(list)
    for path, answer in paths(docs):
        groups[path[1]].append((path, answer))
    owner = {}
    selected = [[], []]
    # Distribute provinces with three-hop examples first, keeping each intact.
    provinces = sorted(groups, key=lambda p: (-sum(len(k) == 3 for k, _ in groups[p]), p))
    for i, prov in enumerate(provinces, start=1):
        for path, answer in groups[prov]:
            for title in path:
                if owner.setdefault(title, i % 2) != i % 2:
                    raise ValueError('incompatible province groups')
            selected[i % 2].append((path, answer))
    parts = [[], []]
    for t in sorted(docs):
        parts[owner.get(t, hashlib.sha256(t.encode()).digest()[0] % 2)].append(t)
    result = []
    for side, titles in enumerate(parts):
        ids = {t: i for i, t in enumerate(titles)}
        questions = []
        for path, answer in selected[side]:
            gold = [ids[t] for t in path]
            target = '省份' if len(path) == 2 else '省份的省会城市'
            field = '简称' if len(path) == 2 else '别称（或又称）'
            question = f'{path[0]}所属{target}的条目中，首个列出的{field}是什么？'
            questions.append(dict(qid=f'geo-{side}-{len(questions)}', question=question,
                                  gold=gold, first_hop=gold[:1], second_hop_gold=gold[1:2],
                                  hops=len(path), answer=answer, attr='abbr' if len(path) == 2 else 'alias'))
        result.append(dict(docs=[dict(id=ids[t], text=t+'\n'+docs[t]) for t in titles],
                           questions=questions))
    check(*result)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    splits = build(read_docs(json.loads(args.source.read_text(encoding='utf8'))['docs']))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, obj in zip(('dev', 'test'), splits):
        data = json.dumps(obj, ensure_ascii=False).encode()
        (args.output / (name+'.json')).write_bytes(data)
        print(name, len(obj['docs']), len(obj['questions']), hashlib.sha256(data).hexdigest())
