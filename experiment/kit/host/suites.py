"""Evaluation plan kept out of agent workspaces."""
BEIR = {
    "trec-covid": "ce62140cb23feb9becf6270d0d1fe6d1",
    "nfcorpus": "a89dba18a62ef92f7d323ec890a0d38d",
    "nq": "d4d3d2e48787a744b6f6e691ff534307",
    "hotpotqa": "f412724f78b0d91183a0e86805e16114",
    "fiqa": "17918ed23cd04fb15047f73e6c3bd9d9",
    "arguana": "8ad3e3c2a5867cdced806d6503f29b99",
    "webis-touche2020": "46f650ba5a527fc69e0a6521c5a23563",
    "quora": "18fb154900ba42a600f84b839c173167",
    "dbpedia-entity": "c2a39eb420a3164af735795df012ac2c",
    "scidocs": "38121350fc3a4d2f48850f6aff52e4a9",
    "fever": "5a818580227bfb4b35bb6fa46d9b6c03",
    "climate-fever": "8b66f0a9126c521bae2bde127b4dc99d",
    "scifact": "5f7d1de60b170fc8027bb7898e2efca1"
}
LOTTE = ("lifestyle", "recreation", "science", "technology", "writing")
BRIGHT = ("biology", "earth_science", "economics", "psychology", "robotics",
          "stackoverflow", "sustainable_living", "leetcode", "pony", "aops",
          "theoremqa_questions", "theoremqa_theorems")
MS = {"msmarco": ("dev/small", 6980), "dl19": ("trec-dl-2019/judged", 43),
      "dl20": ("trec-dl-2020/judged", 54)}
SUITES = {"ms": list(MS), "beir13": ["beir-" + x for x in BEIR],
          "lotte-search": ["lotte-" + x + "-search" for x in LOTTE],
          "lotte-forum": ["lotte-" + x + "-forum" for x in LOTTE],
          "bright": ["bright-" + x for x in BRIGHT]}
def expand(names):
    allowed = {x for group in SUITES.values() for x in group}
    out = []
    for name in names:
        if name == 'lotte':
            out.extend(SUITES['lotte-search'] + SUITES['lotte-forum'])
        elif name in SUITES:
            out.extend(SUITES[name])
        elif name in allowed:
            out.append(name)
        else:
            raise ValueError('Unknown benchmark ' + name)
    return list(dict.fromkeys(out))
