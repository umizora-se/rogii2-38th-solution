"""区間の特徴 (src/seg_dense.py) の追加分: 主力の系統のモデルが出す、画素ごとの「どの曲線か」の目印 (16 次元) を線に沿って集め、
今の線の確かな部分 (区間の外) の目印と、区間の A (今の線) / B (差し替え先) の目印の近さを特徴にする。区間の並びは seg_dense と同じ。
usage: (環境変数は seg_dense と同じ) python3 src/seg_tag.py <目印つきモデルの重み> <出力フォルダ>    -> <出力>/<id>.pkl = [(wi, k, 特徴)]"""
import sys, os, pickle, time
CK, OD = sys.argv[1], sys.argv[2]; sys.path[:0] = ['src', 'data', 'eda']; import seg_dense as SD; from seg_dense import *
Fn = torch.nn.functional; TF = ['g', 'l', 'o', 'sd']; TC = [a + s for a in ('tA_', 'tB_', 'tD_') for s in TF] + ['t_coh']


class TagNet(torch.nn.Module):
    def __init__(s, ext):
        super().__init__(); from model import CurveNet
        s.net = CurveNet('tu-convnext_tiny', None, n_queries=40, stride=2, proto=1, proto_ext=ext, proto_style=int(ext > 0)); s.net.fast()
    def forward(s, img):
        from model import sine_pos
        n = s.net; x = ((img.float() / 255. - .5) / .25).to(memory_format=torch.channels_last); f = n.unet.encoder(x); d = n.unet.decoder(f); a = n.in32(f[-1]); h, w = a.shape[-2:]; t = n.enc(a.flatten(2).transpose(1, 2) + sine_pos(h, w, a.shape[1], img.device) + n.lvl[0])
        return n.ehead(d, t.transpose(1, 2).reshape(len(img), -1, h, w), n.f4(f))


def tag_maps(m, im, dev, tile=1536, step=1024):
    H, W = im.shape[:2]
    def run(a):
        h, w = a.shape[:2]; x = np.full((1600, max(1536, (w + 31) // 32 * 32), 3), 255, np.uint8); x[:h, :w] = a
        with torch.autocast('cuda', dtype=torch.bfloat16): o = m(torch.from_numpy(x).permute(2, 0, 1)[None].to(dev))
        return Fn.normalize(o[0, ..., :w].float(), dim=0)
    if W <= 2048: return [run(im), torch.flip(run(im[:, ::-1]), [-1])] if FLIP_ else [run(im)]
    xs = sorted({min(a, W - tile) for a in range(0, W - tile + step, step)}); bd = [0] + [(xs[k] + tile + xs[k + 1]) // 2 for k in range(len(xs) - 1)] + [W]
    return [torch.cat([run(im[:, x:x + tile])[..., bd[k] - x:bd[k + 1] - x] for k, x in enumerate(xs)], -1)]


FLIP_ = int(os.environ.get('FLIP', 0)); nz = lambda v: Fn.normalize(v, dim=-1)


def tag_feats(E, main, O, loc=120):
    """E (16, 800, W) の目印から、区間ごとの近さ。g: 区間の外全体の平均との内積、l: 前後 loc 行だけの平均との内積、o: ほかの採用線で最も近いもの、sd: 区間の中のまとまり"""
    dev = E.device; r = torch.arange(800, device=dev); ks = list(main); out = []
    def pick(G): ok = torch.isfinite(G); x = torch.nan_to_num(G).round().long().clamp(0, E.shape[-1] - 1); return E[:, r[None].expand_as(x), x].permute(1, 2, 0) * ok[..., None], ok
    M_, mo = pick(torch.from_numpy(np.stack([main[k] for k in ks])).to(dev)); mref = nz(M_.sum(1)); cs = lambda v: torch.cat([torch.zeros_like(v[:, :1]), v.cumsum(1)], 1)
    for k, F, Q, X, b, u, Y, tot in O:
        V, ok = pick(torch.from_numpy(X).to(dev)); C = cs(V); N = cs(ok.float()); q = torch.from_numpy(Q).long().to(dev); r0, r1, a = q.T; s0 = (r0 - 2).clamp(min=0); s1 = (r1 + 2).clamp(max=800); l0 = (r0 - loc).clamp(min=0); l1 = (r1 + loc).clamp(max=800); Cb = C[b]; tw = Cb[800] - (Cb[s1] - Cb[s0]); lw = Cb[l1] - Cb[l0] - (Cb[s1] - Cb[s0]); gref, lref = nz(tw), nz(lw); oi = [j for j, p in enumerate(ks) if p != k]; R = []
        for l in (torch.full_like(a, b), a.clamp(min=0)):
            S = C[l, r1] - C[l, r0]; n = N[l, r1] - N[l, r0]; e = S / n.clamp(min=1)[:, None]; R.append(torch.stack([(e * gref).sum(1), (e * lref).sum(1), (e @ mref[oi].T).amax(1) if oi else torch.zeros_like(n), e.norm(dim=1)], 1)); R[-1][n == 0] = float('nan')
        R[1][a < 0] = float('nan'); coh = (Cb[800].norm() / N[b, 800].clamp(min=1)).expand(len(a), 1); out.append(torch.cat([R[0], R[1], R[1] - R[0], coh], 1).cpu().numpy().astype(np.float32))
    return out


@torch.no_grad()
def main():
    dev = torch.device('cuda'); torch.cuda.set_per_process_memory_fraction(float(os.environ.get('MF', .5))); from bnimg import set_img_bn; from submit_trace_paths import paths
    z = torch.load(CK, map_location='cpu', weights_only=False)['model']; m = TagNet(len({k.split('.')[2] for k in z if k.startswith('ehead.ext')})); r = m.net.load_state_dict(z, strict=False); print('足りない', r.missing_keys[:4], '余る', r.unexpected_keys[:4]); m.to(dev).eval(); set_img_bn(m, True); os.makedirs(OD, exist_ok=True)
    SD.target = lambda R, T, n: {k: None for k in R}; sel = pd.read_pickle(os.environ['SELPKL']); P = paths(PART); ids = sorted(sel.id.unique()); N = int(os.environ.get('N', 0)); ids = [ids[k] for k in np.random.RandomState(0).permutation(len(ids))[:N or None]]; g = dict(list(sel.groupby('id'))); jobs = [(i, P[i], None, {wi: e.k.tolist() for wi, e in g[i].groupby('wi')}) for i in ids if not os.path.exists(f'{OD}/{i}.pkl')]; print('坑井', len(ids), '残り', len(jobs), flush=True); buf = {}; t0 = time.time(); n = 0
    for i, last, wi, im, mn, O in torch.utils.data.DataLoader(DS(jobs), batch_size=None, collate_fn=lambda x: x, num_workers=int(os.environ.get('NW', 9)), prefetch_factor=4):
        D = [np.mean(q, 0) for q in zip(*[tag_feats(E, mn, O) for E in tag_maps(m, im.numpy(), dev)])] if O else []
        for o, d in zip(O, D): buf.setdefault(i, []).append((wi, o[0], d))
        if last: pickle.dump(buf.pop(i, []), open(f'{OD}/{i}.tmp', 'wb'), protocol=4); os.replace(f'{OD}/{i}.tmp', f'{OD}/{i}.pkl'); n += 1; n % 20 == 0 and print(n, f'{time.time() - t0:.0f}s', flush=True)
    print('TAG DONE', n, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__': main()
