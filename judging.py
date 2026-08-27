"""
JUDGING CORE -- the Python side of the mirror.

This file is a deliberate 1:1 port of mobile/www/engine.js. The two apps judge
recitation with the same rules, in two languages, because the desktop runs the
model in Python and the phone runs it in Java. Nothing else justifies the
duplication, so the duplication is kept HONEST rather than tidy:

  * function names, argument order and result shape match engine.js
  * the constants in DEFAULTS match engine.js DEFAULTS name for name
  * tools/parity_test.py feeds the same cases through both and fails on any
    disagreement

If you change a rule here, change it in engine.js in the same commit and run
the parity test. That test is the only thing standing between this file and
the drift that made the two apps disagree between July and August 2026.

    python tools/parity_test.py
"""

from word_map import owners_of

HARAKAT = set('ًٌٍَُِّْٰ')
MADD = set('اۦۥيو')
HAMZA = 'ء'

# Judging strictness. Mirrors engine.js DEFAULTS.
DEFAULTS = {
    'passRate': 0.25,      # share of a word's phonemes allowed wrong (shape)
    'harakaDrop': 2,       # dropped harakat tolerated before a vowel error
    'maddLimit': 1,        # madd length errors tolerated (1 = any madd fails)
    'strictVowel': True,   # any substituted haraka fails the word outright
    'strictLetter': True,  # any substituted LETTER fails the word outright
    'placeTol': 0.35,      # max edit cost per heard phoneme for a free match
    'placeMin': 12,        # shortest phrase that can be placed at all
    'placeMargin': 0.12,   # a WEAK best region must beat the next one by this
    'placeSure': 0.15,     # at or below this cost a match stands on its own
    'slack': 12,           # live-mode alignment look-ahead
}
CFG = dict(DEFAULTS)


def set_config(c):
    for k in DEFAULTS:
        if c and c.get(k) is not None:
            CFG[k] = c[k]


def get_config():
    return dict(CFG)


def reset_config():
    CFG.clear()
    CFG.update(DEFAULTS)


# ---------------------------------------------------------------------------
# Diff
# ---------------------------------------------------------------------------

def edit_ops(a, b):
    """Edit ops turning a into b, plus the distance.

    Same backtrace order as engine.js editOps, which returns the ops alone.
    """
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ai = a[i - 1]
        row, prow = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            row[j] = (prow[j - 1] if ai == b[j - 1]
                      else 1 + min(prow[j], row[j - 1], prow[j - 1]))
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if (i > 0 and j > 0 and a[i - 1] == b[j - 1]
                and dp[i][j] == dp[i - 1][j - 1]):
            ops.append(('match', i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(('replace', i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(('delete', i - 1, j)); i -= 1
        else:
            ops.append(('insert', i, j - 1)); j -= 1
    ops.reverse()
    return ops, dp[n][m]


# ---------------------------------------------------------------------------
# Per-word accounting
# ---------------------------------------------------------------------------

def new_tally():
    return {'ok': 0, 'bad': 0, 'exp': '', 'got': '',
            'vowel': False, 'madd': 0, 'hdrop': 0, 'cons': False}


def tally_op(t, op, e_ch, g_ch):
    """Charge one edit op to one word's tally.

    Mirrors the block engine.js repeats in judgeSelection / judgeLive /
    judgePlacement.
    """
    if op == 'match':
        t['ok'] += 1
        return
    t['bad'] += 1
    if e_ch:
        t['exp'] += e_ch
    if g_ch:
        t['got'] += g_ch
    if op == 'replace' and (e_ch in HARAKAT or g_ch in HARAKAT):
        t['vowel'] = True
    # A swapped LETTER is a wrong letter, not a nuance. passRate alone cannot
    # catch it: one error in a 5-phoneme word is 20%, under the 25% threshold,
    # so a single wrong letter used to pass. Fail it outright, the way
    # strictVowel already fails a swapped haraka.
    if (op == 'replace' and e_ch and g_ch
            and e_ch not in HARAKAT and g_ch not in HARAKAT):
        t['cons'] = True
    # Dropped/added harakat are real vowel errors too -- previously only
    # substitutions counted, so slurring vowels away went unnoticed.
    if op in ('delete', 'insert') and (e_ch in HARAKAT or g_ch in HARAKAT):
        t['hdrop'] += 1
    if op in ('delete', 'insert') and (e_ch in MADD or g_ch in MADD):
        t['madd'] += 1


def verdict(t):
    """(bad, kind, rate) for a finished tally. Mirrors engine.js."""
    total = t['ok'] + t['bad']
    rate = t['bad'] / total if total else 1.0
    vowel_bad = ((CFG['strictVowel'] and t['vowel'])
                 or t['hdrop'] >= CFG['harakaDrop'])
    letter_bad = CFG['strictLetter'] and t['cons']
    bad = (rate > CFG['passRate'] or vowel_bad or letter_bad
           or t['madd'] >= CFG['maddLimit'])
    kind = 'ok'
    if bad:
        if letter_bad or rate > CFG['passRate']:
            kind = 'shape'
        elif vowel_bad:
            kind = 'vowel'
        else:
            kind = 'madd'
    return bad, kind, rate


# ---------------------------------------------------------------------------
# Selection judging
# ---------------------------------------------------------------------------

def edge_of(edges, w):
    """word_map.edge_forms entry for word w, or None when unavailable."""
    if not edges or w < 0 or w >= len(edges) or not edges[w]:
        return None
    e = edges[w]
    return int(e[0]), e[1] or '', int(e[2]), e[3] or ''


def span_piece(phonemes, spans, w_from, w_to, edges=None,
               use_head=True, use_tail=True, key=None):
    """One ayah's contribution to a selection: its text, and who owns it.

    The stored phonemes are the CONNECTED form of the whole ayah -- the
    phonetizer assumes the reciter began at word 0 and stopped on the last
    word. A selection begins and ends somewhere else, so its two OUTER edges
    carry sounds the reciter never makes: the previous word's final haraka,
    its madd repeats, gemination from idgham, and at the tail the next word's
    onset. INTERIOR seams need no correction -- they are connected speech and
    the reciter really does run them together.

    `edges` (word_map.edge_forms) says exactly how much to cut off each outer
    edge and what to put back in its place. Where it has no entry -- the
    phonetizer raises on some isolated fragments -- we fall back to the older
    heuristic of dropping a single leading haraka, which is what the whole
    algorithm used to do everywhere.

    Returns (text, track, head_exact, tail_exact). `track` holds one owner
    list per character of `text`; the caller appends the trailing sentinel.
    """
    a, b = spans[w_from][0], spans[w_to][1]
    head = tail = ''
    head_exact = tail_exact = False

    he = edge_of(edges, w_from) if use_head else None
    te = edge_of(edges, w_to) if use_tail else None
    na = a + (he[0] if he else 0)
    nb = b - (te[2] if te else 0)
    if na < nb:
        if he:
            a, head, head_exact = na, he[1], True
        if te:
            b, tail, tail_exact = nb, te[3], True
    if use_head and not head_exact and a < b and phonemes[a] in HARAKAT:
        a += 1

    first = key(w_from) if key else w_from
    last = key(w_to) if key else w_to
    track = []
    for _ch in head:
        track.append([first])
    for pos in range(a, b):
        ch = phonemes[pos] if pos < len(phonemes) else None
        owners = []
        for w in owners_of(spans, pos, ch):
            # This phoneme is INSIDE the selection's target, so a word the
            # reciter actually said has to own it. owners_of applies the
            # connected-speech rule -- a haraka at a span's start belongs to
            # the word that ENDS there -- which is right mid-ayah and wrong at
            # a selection's edge, where no previous word is in scope: the
            # reciter starts here, so the onset is theirs.
            #
            # Filtering those out instead of clamping charged the error to
            # NOBODY and it went unreported. Measured: 176 undetected vowel
            # substitutions and 189 undetected dropped vowels, every one of
            # them an op landing on an unowned edge position.
            w = w_from if w < w_from else (w_to if w > w_to else w)
            if w not in owners:
                owners.append(w)
        track.append([key(w) for w in owners] if key else owners)
    for _ch in tail:
        track.append([last])
    return head + phonemes[a:b] + tail, track, head_exact, tail_exact


def judge_span(target, track, heard, forgive_head=True, forgive_tail='full'):
    """Tally every owner over one aligned utterance. Returns {owner: tally}.

    Edge forgiveness is a SAFETY NET for edges span_piece could not correct
    exactly:

      * Ibtidaa -- starting here realises hamzat al-wasl, so a hamza or its
        haraka at the very front of the recitation is correct, not extra.
      * Waqf -- stopping here silences the final vowel and may lengthen the
        madd before it.

    Where the edge WAS corrected exactly there is nothing left to forgive, and
    forgiving anyway would hide real mistakes -- so the caller turns it off.

    The one exception is trailing madd. Madd 'aarid is genuinely 2, 4 or 6
    counts at the reciter's discretion, while the stored form commits to one
    of them (madd_aared_len=2). So an exact tail still forgives madd LENGTH --
    forgive_tail='madd' -- but no longer forgives a wrong final vowel.

    Only vowels and madd letters are ever forgiven; a wrong CONSONANT at
    either edge still fails.
    """
    ops, _dist = edit_ops(target, heard)
    last_i = len(target) - 1
    tally = {}
    for op, ii, jj in ops:
        e_ch = target[ii] if 0 <= ii < len(target) else ''
        g_ch = heard[jj] if 0 <= jj < len(heard) else ''
        forgiven = False
        if op != 'match':
            if (forgive_head and op == 'insert' and ii <= 0
                    and (g_ch == HAMZA or g_ch in HARAKAT)):
                forgiven = True
            elif forgive_tail and ii >= last_i:
                if forgive_tail == 'madd':
                    forgiven = e_ch in MADD or g_ch in MADD
                else:
                    forgiven = (e_ch in HARAKAT or e_ch in MADD
                                or g_ch in HARAKAT or g_ch in MADD)
        for w in (track[ii] if 0 <= ii < len(track) else []):
            t = tally.setdefault(w, new_tally())
            if op == 'match' or forgiven:
                t['ok'] += 1
            else:
                tally_op(t, op, e_ch, g_ch)
    return tally


def judge_placement(phon, spans, heard):
    """Free "recite anywhere" judging. Mirrors engine.js judgePlacement.

    Aligns the heard phrase to the BEST-matching region anywhere in the page's
    concatenated target (semi-global: leading and trailing target are free),
    then judges the words that region covers.

    No waqf/ibtidaa forgiveness: this is continuous recitation and the reciter
    is flowing through the seams, exactly as in judge_live.

    Returns {'results': [...], 'start': i, 'end': j, 'cost': per-phoneme cost}
    or a 'reason' saying why it refused to place the phrase at all.
    """
    n, m = len(phon), len(heard)
    if not m or not n:
        return {'results': [], 'start': -1, 'end': -1, 'reason': 'empty'}

    # (a) A short phrase cannot be placed honestly. The page offers ~1500
    #     candidate end positions, so a handful of phonemes will always find
    #     somewhere that fits by luck alone.
    if m < CFG['placeMin']:
        return {'results': [], 'start': -1, 'end': -1, 'reason': 'too-short'}

    # dp[i][j] with a FREE start: dp[i][0] = 0 for every i, so the alignment
    # may begin anywhere in the page at no cost. Only the backtrace directions
    # and the last column are kept -- the full dp table is never needed, and
    # for a 1500-phoneme page it would be the expensive part.
    #   bt: 0 = diagonal, 1 = delete target, 2 = insert heard
    prev = list(range(m + 1))          # row 0: dp[0][j] = j
    prev[0] = 0
    row0 = bytearray(m + 1)
    for j in range(1, m + 1):
        row0[j] = 2
    bt = [row0]
    last_col = [0] * (n + 1)
    last_col[0] = prev[m]
    for i in range(1, n + 1):
        pi = phon[i - 1]
        cur = [0] * (m + 1)            # cur[0] = 0: the free start
        brow = bytearray(m + 1)
        for j in range(1, m + 1):
            best = prev[j - 1] + (0 if pi == heard[j - 1] else 1)
            b = 0
            cu = prev[j] + 1
            if cu < best:
                best, b = cu, 1
            cl = cur[j - 1] + 1
            if cl < best:
                best, b = cl, 2
            cur[j] = best
            brow[j] = b
        bt.append(brow)
        last_col[i] = cur[m]
        prev = cur

    i_end, bestc = 0, last_col[0]
    for i in range(n + 1):
        if last_col[i] < bestc:
            bestc, i_end = last_col[i], i

    # (b) "Best of ~1500 tries" is not evidence of a match: taking the minimum
    #     over that many candidate regions finds a good-looking score by chance
    #     even when the recitation is not on this page at all.
    if bestc / m > CFG['placeTol']:
        return {'results': [], 'start': -1, 'end': -1, 'reason': 'no-match'}

    # (c) A weak match must also be UNIQUELY best. A STRONG one needs no such
    #     test: فبأي آلاء ربكما تكذبان repeats 31 times on its own page, and
    #     text that repeats is not ambiguous -- every occurrence is the same
    #     words, judged the same way.
    if bestc / m > CFG['placeSure']:
        rival = None
        for i in range(n + 1):
            if abs(i - i_end) <= m:
                continue
            if rival is None or last_col[i] < rival:
                rival = last_col[i]
        if rival is not None and (rival - bestc) / m < CFG['placeMargin']:
            return {'results': [], 'start': -1, 'end': -1,
                    'reason': 'ambiguous'}

    i, j = i_end, m
    ops = []
    while j > 0:
        b = bt[i][j]
        if b == 0:
            same = i > 0 and j > 0 and phon[i - 1] == heard[j - 1]
            ops.append(('match' if same else 'replace', i - 1, j - 1))
            i -= 1
            j -= 1
        elif b == 1:
            ops.append(('delete', i - 1, j))
            i -= 1
        else:
            ops.append(('insert', i, j - 1))
            j -= 1
    ops.reverse()
    start = i

    tally = {}
    for op, ii, jj in ops:
        ch = phon[ii] if 0 <= ii < n else None
        for w in owners_of(spans, ii, ch):
            t = tally.setdefault(w, new_tally())
            tally_op(t, op,
                     phon[ii] if 0 <= ii < n else '',
                     heard[jj] if 0 <= jj < m else '')

    results = []
    for w in range(len(spans)):
        a, b = spans[w]
        if b <= start or a >= i_end:
            continue                       # word not in the recited region
        t = tally.get(w)
        if not t or (t['ok'] + t['bad']) < 2:
            continue
        bad, kind, _rate = verdict(t)
        results.append({'word': w, 'status': 'bad' if bad else 'good',
                        'kind': kind, 'expected': t['exp'][:14],
                        'heard': t['got'][:14]})
    return {'results': results, 'start': start, 'end': i_end,
            'cost': bestc / m}


def judge_selection(phonemes, spans, heard, w_from, w_to, edges=None):
    """Judge a selected run of words in one ayah.

    Mirrors engine.js judgeSelection, result shape included.
    """
    w_from = max(0, min(w_from, len(spans) - 1))
    w_to = max(w_from, min(w_to, len(spans) - 1))
    target, track, he, te = span_piece(phonemes, spans, w_from, w_to, edges)
    tally = judge_span(target, track + [[]], heard,
                       forgive_head=not he,
                       forgive_tail=('madd' if te else 'full'))

    results = []
    for w in range(w_from, w_to + 1):
        t = tally.get(w)
        # The user explicitly selected these words and recited them. If nothing
        # aligned to a word, that is a failed attempt -- NOT "no information".
        # Returning "unknown" here let a stale green survive a bad recitation.
        if not t or (t['ok'] + t['bad']) == 0:
            results.append({'word_idx': w, 'status': 'bad', 'kind': 'missing',
                            'expected': phonemes[spans[w][0]:spans[w][1]][:14],
                            'heard': ''})
            continue
        bad, kind, _rate = verdict(t)
        results.append({'word_idx': w, 'status': 'bad' if bad else 'good',
                        'kind': kind, 'expected': t['exp'][:14],
                        'heard': t['got'][:14]})
    return results
