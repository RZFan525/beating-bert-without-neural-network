"""Closed-class question kinds from function words and a few quantity/place/time head words (general English, fixed in advance)."""
import re
NUM = {'much', 'many', 'long', 'old', 'far', 'tall', 'big', 'fast', 'often', 'large', 'high', 'deep', 'heavy', 'late', 'early', 'hot', 'cold', 'wide',
         'soon'}
MONEY = {'cost', 'price', 'salary', 'pay', 'fee', 'worth', 'rate', 'wage', 'costs', 'prices', 'salaries', 'charge', 'fees'}
QTY = {'temperature', 'population', 'average', 'number', 'age', 'distance', 'phone', 'calories', 'percentage', 'length', 'size', 'weight', 'height'}
PLACE = {'county', 'city', 'located', 'country', 'state'}
WHEN = {'year', 'date', 'day', 'month'}
DEF = {'definition', 'meaning', 'define', 'mean'}
AUX = {'is', 'are', 'was', 'were', 'has', 'have', 'had', 'can', 'could', 'will', 'would', 'should', 'may', 'might', 'must', 'cannot', 'does', 'did'}
WH = {'what', 'whats', "what's", 'who', 'whos', "who's", 'whom', 'whose', 'where', 'when', 'why', 'which', 'how'}
LEAD = WH | AUX | DEF | {'do', 'am', 'shall', 'define', 'wheres', 'whens', 'hows'}
TAIL = {'is', 'are', 'was', 'were', 'by', 'as', 'of', 'in', 'to', 'on', 'for', 'a', 'an', 'the', 'from', 'with', 'at', 'called'}
# ST: declarative text used as a query. QQ: the texts being searched are questions themselves. LT: whole paragraphs used as a query
NK = 25
PARENT = [0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 9, 10, 11]
NP = 12
ST = 22
QQ = 23
LT = 24
# kinds whose rankers also see how well a candidate agrees with the head of its list
LONG = 40
PEERS = (ST, LT)
REL = {'that', 'which', 'who', 'you', 'i', 'we', 'they'}

def statement(t):
    """a sentence, title or paragraph rather than a question or a keyword query"""
    w = re.findall("[a-z0-9']+", t.lower())
    n = len(w)
    x = t.strip()
    if n > LONG:
        return True
    if n < 5 or x.endswith('?'):
        return False
    if n >= 25:
        return True
    if w[0] in LEAD or set(w) & WH or w[-1] in TAIL or ('_' in t):
        return False
    c = re.findall("[A-Za-z][\\w'-]*", x)
    up = sum((y[0].isupper() for y in c))
    dot = x.endswith('.')
    verb = any((v in AUX and (dot or u not in REL) for u, v in zip(w, w[1:])))
    return dot or verb or n >= 10 or (2 * up >= len(c)) if dot or (c and c[0][0].isupper()) else n >= 12 and verb

def kind(t):
    w = re.findall("[a-z0-9']+", t.lower())
    s = set(w)
    a = w[0] if w else ''
    b = w[1] if len(w) > 1 else ''
    n = len(w)
    if s & DEF:
        return 0 if a in ('define', 'definition', 'meaning') else 1
    if s & MONEY or (a == 'how' and b == 'much'):
        return 2 if s & {'salary', 'pay', 'wage', 'salaries', 'wages', 'paid', 'make', 'earn'} else 3
    if a == 'how' and b in NUM or s & QTY:
        return 4 if a == 'how' and b == 'many' else 5 if a == 'how' else 6
    if a in ('where', "where's") or s & PLACE:
        return 7 if a in ('where', "where's") else 8
    if a in ('who', "who's", 'whose'):
        return 9
    if a == 'when' or s & WHEN:
        return 10
    if a in ('how', 'why', 'can', 'does', 'do', 'is', 'are', 'should', 'did', 'was', 'will', 'could', 'would', 'if', 'has', 'have'):
        return 11 if a == 'how' else 12 if a == 'why' else 13
    if a in ('what', "what's", 'which', 'whats') or b == 'what':
        if b in ('is', 'was', "'s") or a == "what's":
            return 14 if n <= 4 else 15
        if b in ('are', 'were'):
            return 16
        if b in ('causes', 'cause', 'happens', 'caused'):
            return 17
        if b in ('does', 'do', 'did'):
            return 18
        return 19
    return 20 if n <= 3 else 21
