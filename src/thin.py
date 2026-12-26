"""曲線の点を間引く。gap(None) の前後と各部分の端点は残す。提出ファイルのサイズ削減用。"""
def thin_curve(c, k=4):
    out, run = [], []
    def flush():
        if not run: return
        keep = [p for i, p in enumerate(run) if i % k == 0 or i == len(run) - 1]
        out.extend(([None] if out else []) + keep)
    for p in c:
        if p is None: flush(); run = []
        else: run.append(p)
    flush()
    return out

def thin(curves, k=4):
    return [t for t in (thin_curve(c, k) for c in curves) if len([p for p in t if p]) >= 2]


def _rdp_run(run, eps):
    """直線で結んでも x のずれが eps 以下に収まる点だけを落とす（前から貪欲に）。尖った部分の点は残る。"""
    n = len(run)
    if n <= 2: return list(run)
    keep, a = [run[0]], 0
    while a < n - 1:
        b = a + 1
        while b + 1 < n:
            x0, y0 = run[a]; x1, y1 = run[b + 1]; ok = True
            for j in range(a + 1, b + 1):
                xj, yj = run[j]
                xi = x0 + (x1 - x0) * (yj - y0) / (y1 - y0) if y1 != y0 else x0
                if abs(xi - xj) > eps: ok = False; break
            if not ok or b + 1 - a > 64: break
            b += 1
        keep.append(run[b]); a = b
    return keep


def thin_rdp(curves, eps=0.5):
    res = []
    for c in curves:
        out, run = [], []
        for p in list(c) + [None]:
            if p is None:
                if run: out.extend(([None] if out else []) + _rdp_run(run, eps))
                run = []
            else: run.append(p)
        if len([p for p in out if p]) >= 2: res.append(out)
    return res
