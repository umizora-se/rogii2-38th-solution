"""学習スクリプト。
例: python3 src/train.py --out runs/r34_base --steps 40000
スモークテスト: python3 src/train.py --out runs/smoke --cpu --H 256 --W 256 --steps 3 --enc resnet18 --weights none --val_wells 2"""
import os, sys, time, json, argparse, random, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
from data import well_list, WindowDataset, load_target, ROOT
from model import CurveNet
from loss import compute_loss, fast_loss, layer_loss, make_dn, dn_loss
import loss as LS
from infer import predict_well, to_json
from embed_pilot import loss_fn as emb_loss
from bnimg import set_img_bn

sys.path.insert(0, ROOT)
import metric  # noqa: E402


def get_args():
    a = argparse.ArgumentParser()
    a.add_argument('--out', required=True)
    a.add_argument('--enc', default='resnet34')
    a.add_argument('--weights', default='imagenet')
    a.add_argument('--H', type=int, default=1600)
    a.add_argument('--W', type=int, default=1024)
    a.add_argument('--bs', type=int, default=2)
    a.add_argument('--accum', type=int, default=1)
    a.add_argument('--steps', type=int, default=40000)
    a.add_argument('--lr', type=float, default=2e-4)
    a.add_argument('--wd', type=float, default=0.05)
    a.add_argument('--queries', type=int, default=40)
    a.add_argument('--stride', type=int, default=2)
    a.add_argument('--crowd', type=float, default=0.0, help='密集した窓を多めに採る強さ（0 で無効、0.6 なら孤立した窓を 60% 捨てる）')
    a.add_argument('--max_w', type=int, default=2048)
    a.add_argument('--train_max_w', type=int, default=2560, help='W=0（全幅）のとき、これより広い画像は学習から外す')
    a.add_argument('--workers', type=int, default=6)
    a.add_argument('--train_parts', default='b01,b02,b03,b04,b05,b06,b07,b08,b09,b10,b11')
    a.add_argument('--val_part', default='b12')
    a.add_argument('--pseudo', default='', help='擬似ラベルのフォルダ (prep_pseudo.py の出力)。テスト坑井を学習に加える')
    a.add_argument('--pseudo_rep', type=int, default=1, help='擬似ラベルの坑井を何回分数えるか')
    a.add_argument('--val_wells', type=int, default=60)
    a.add_argument('--val_every', type=int, default=4000)
    a.add_argument('--log_every', type=int, default=50)
    a.add_argument('--seed', type=int, default=42)
    a.add_argument('--cpu', action='store_true')
    a.add_argument('--resume', default='')
    a.add_argument('--gc', action='store_true', help='エンコーダの途中結果を保持しない省メモリ設定（勾配チェックポイント）')
    a.add_argument('--rep', default='', help='バッチごとに坑井を何倍に数えるか。例 b12=4 (全データ学習で、後から足すバッチを多めに引く)'); a.add_argument('--val_in_train', type=int, default=0, help='1: 検証坑井も学習に使う (全データ学習用。検証の数字は学習済みの坑井のものになる)')
    a.add_argument('--exclude', default='', help='学習から外す坑井 id の CSV (正解が画像と合っていない坑井)')
    a.add_argument('--refine', type=int, default=0, help='1: 途中の層にも正解を教える + 崩した正解からの復元 + 曲線の周辺への注意')
    a.add_argument('--hard', type=float, default=0.0, help='この割合で、今のモデルの失点が大きい坑井・窓を優先して選ぶ')
    a.add_argument('--w_arc', type=float, default=0.0, help='x の損失の行の重みを線の長さに合わせる (頭打ちの値、0 で無効)')
    a.add_argument('--w_aux', type=float, default=0.5); a.add_argument('--w_dn', type=float, default=0.5)
    a.add_argument('--proto', type=int, default=0, help='1: 曲線ごとの目印を作り、同じ目印の画素を優先して予測し直す'); a.add_argument('--freeze_base', type=int, default=0, help='1: 目印の部品だけを学習する'); a.add_argument('--w_emb', type=float, default=0.25); a.add_argument('--init_head', default='', help='embed_pilot.py の head.pt')
    a.add_argument('--mix', default='', help='画像形式ごとに坑井を何倍に数えるか。例 bilevel=5,palette=6 (テストの割合に合わせる)'); a.add_argument('--binar', type=float, default=0.0, help='カラー画像を白黒 2 値にする確率'); a.add_argument('--faint', type=float, default=0.0, help='2 値の画像の線をかすれさせる確率'); a.add_argument('--edge', type=float, default=0.0, help='採点範囲の上端・下端を窓の中のどこにでも置く確率 (推論の窓の位置に合わせる)'); a.add_argument('--narrow', type=float, default=0.0, help='幅 1200px 以下の坑井を横に拡大する確率')
    a.add_argument('--fine', type=int, default=0, help='1: 高解像度トークンをデコーダに追加')
    a.add_argument('--fast', type=int, default=1, help='1: メモリの並びを NHWC にして速くする (結果は同じ)。2: さらに目印の部品の途中結果を保存する (メモリが約 3GB 増える)')
    a.add_argument('--compile', type=int, default=0, help='1: torch.compile でまとめて速くする (幅固定の学習のみ)。検証では使わない')
    a.add_argument('--clip', type=float, default=1.0, help='勾配の大きさの上限。勾配の中央値は約 4 なので、1.0 では毎回縮められる')
    a.add_argument('--proto_it', type=int, default=1, help='目印による予測し直しの回数'); a.add_argument('--proto_beta', type=float, default=0.0, help='>0: 目印を多数派の行から作る (5 が目安)'); a.add_argument('--proto_ext', type=int, default=0, help='目印の部品で縦に見る範囲を広げる追加の層の数 (最大 3)')
    a.add_argument('--proto_style', type=int, default=0, help='1: 目印の部品にエンコーダの初段の特徴も見せる')
    a.add_argument('--lr_tag', type=float, default=0.0, help='>0: 目印の部品だけの学習率。新しく足した層を、本体を低い学習率で動かしながら育てるため')
    a.add_argument('--proto_mask', type=int, default=0, help='>0: 縦に広く見る部品の特徴も、この次元数で線の位置の予測に使う')
    a.add_argument('--gc0', type=int, default=0, help='1: エンコーダの最初の段だけ途中結果を保存しない (メモリの節約、時間は約 5%% 増)')
    a.add_argument('--light', type=int, default=0, help='1: 弱い画像加工')
    a.add_argument('--ema', type=float, default=0.0, help='重みの移動平均 (例 0.9995)。検証と ema.pt は平均後の重み')
    a.add_argument('--init', default='', help='重みだけを読み込んで新しいスケジュールで追加学習する')
    a.add_argument('--stop_at', type=int, default=0, help='学習率の計画を変えずに検証ステップで停止する')
    args = a.parse_args()
    if args.stop_at and not (0 < args.stop_at <= args.steps and args.stop_at % args.val_every == 0):
        a.error('--stop_at は総ステップ数以下の検証ステップを指定してください')
    return args


def validate(model, wells, device, sol, max_w=2048, **kw):
    cf, model._compiled_call_impl = model._compiled_call_impl, None       # 検証は窓の幅がばらばらなので、まとめない通常の計算で行う
    model.eval(); set_img_bn(model, True)                    # 学習時 (bs=1) と同じ画像ごとの統計で検証する
    preds = {}
    for wid, part, ipath, tpath in wells:
        _, zone = load_target(tpath)
        rr = [(float(z[1]), float(z[3])) for z in zone]
        try:
            preds[wid] = predict_well(model, ipath, device, row_ranges=rr, max_w=max_w, **kw)
        except Exception as e:
            print('predict failed', wid, e, flush=True); preds[wid] = []
    set_img_bn(model, False); model.train(); model._compiled_call_impl = cf; torch.cuda.empty_cache()
    s = sol[sol.id.isin(preds)].copy()
    sub = pd.DataFrame({'id': s.id, 'curves': [to_json(preds[i]) for i in s.id]})
    pw = metric.score_per_well(s[['id', 'curves', 'zone', 'Usage']], sub, 'id')
    v = [x for x in pw.values() if x is not None]
    return float(np.mean(v)) if v else float('nan'), sub


def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, 'args.json'), 'w'), indent=1)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    LS.W_ARC = args.w_arc
    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')

    train_wells = well_list(args.train_parts.split(','))
    if args.exclude:
        ex = set(pd.read_csv(args.exclude, dtype=str).id); n0 = len(train_wells); train_wells = [w for w in train_wells if w[0] not in ex]; print('excluded', n0 - len(train_wells), flush=True)
    if args.pseudo:
        pw = [(r.id, 'test', r.path, os.path.join(args.pseudo, f'{r.id}.npz')) for r in pd.read_csv(os.path.join(args.pseudo, 'wells.csv'), dtype=str).itertuples()]
        print('train wells', len(train_wells), '+ pseudo', len(pw), 'x', args.pseudo_rep, flush=True); train_wells = train_wells + pw * args.pseudo_rep
    val_all = well_list([args.val_part])
    rng = np.random.default_rng(0)
    val_wells = [val_all[i] for i in sorted(rng.choice(len(val_all), min(args.val_wells, len(val_all)), replace=False))] if val_all else []
    if args.W == 0:
        import tifffile
        keep = []
        for w in train_wells:
            try:
                if tifffile.TiffFile(w[2]).pages[0].shape[1] <= args.train_max_w: keep.append(w)
            except Exception:
                pass
        print(f'full-width training: {len(keep)}/{len(train_wells)} wells with width <= {args.train_max_w}', flush=True)
        train_wells = keep
        assert args.bs == 1, 'W=0（全幅）は画像ごとに幅が違うので bs=1 にする'
    vids = {w[0] for w in val_wells}
    if not args.val_in_train: train_wells = [w for w in train_wells if w[0] not in vids]       # 検証坑井は学習から除く
    if args.rep:
        rp = {k: int(v) for k, v in (x.split('=') for x in args.rep.split(','))}; train_wells = [t for t in train_wells for _ in range(rp.get(t[1], 1))]; print('rep', rp, 'share', {k: round(sum(t[1] == k for t in train_wells) / len(train_wells), 3) for k in rp}, flush=True)
    if args.mix:
        import tifffile
        from collections import Counter
        kind = lambda p: {'PALETTE': 'palette', 'MINISBLACK': 'bilevel', 'MINISWHITE': 'bilevel'}.get(tifffile.TiffFile(p).pages[0].photometric.name, 'rgb')
        w = {k: int(v) for k, v in (x.split('=') for x in args.mix.split(','))}; ks = [kind(t[2]) for t in train_wells]
        rep = lambda t, k: 1 if t[1] == 'test' else w.get(k, 1)                  # 擬似ラベルの坑井は --pseudo_rep だけで数える
        train_wells, ks = [t for t, k in zip(train_wells, ks) for _ in range(rep(t, k))], [k for t, k in zip(train_wells, ks) for _ in range(rep(t, k))]
        c = Counter(ks); print('mix', {k: round(v / len(train_wells), 3) for k, v in c.items()}, 'pseudo', round(sum(t[1] == 'test' for t in train_wells) / len(train_wells), 3), flush=True)
    print(f'train wells {len(train_wells)}  val wells {len(val_wells)}  device {device}', flush=True)
    sol = pd.read_csv(os.path.join(ROOT, f'train_curves_{args.val_part}.csv'), dtype={'id': str},
                      usecols=['id', 'curves', 'zone']) if val_wells else None
    if sol is not None:
        sol = sol[sol.id.isin([w[0] for w in val_wells])].reset_index(drop=True); sol['Usage'] = 'Public'

    ds = WindowDataset(train_wells, H=args.H, Wc=args.W, n_max=args.queries, length=args.steps * args.bs * args.accum, seed=args.seed, crowd=args.crowd, narrow=args.narrow, hard=args.hard, light=bool(args.light), binar=args.binar, faint=args.faint, edge=args.edge)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, num_workers=args.workers, pin_memory=device.type == 'cuda',
                                     persistent_workers=args.workers > 0, drop_last=True)
    model = CurveNet(args.enc, None if args.weights == 'none' else args.weights, n_queries=args.queries, stride=args.stride, fine=args.fine, refine=args.refine, proto=args.proto, proto_it=args.proto_it, proto_beta=args.proto_beta, proto_ext=args.proto_ext, proto_style=args.proto_style, proto_mask=args.proto_mask).to(device)
    if args.fast: model.fast(ck=args.fast < 2); torch.backends.cudnn.benchmark = True
    if args.freeze_base: model.freeze_base()
    if args.gc0: model.unet.encoder.model.stages_0.grad_checkpointing = True
    if args.gc: model.unet.encoder.model.set_grad_checkpointing(True)
    enc_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith('unet.encoder.')]
    oth_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('unet.encoder.')]
    gr = [{'params': enc_p, 'lr': args.lr * 0.5}, {'params': oth_p, 'lr': args.lr}]
    if args.lr_tag:
        tag_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(CurveNet.NEW)]; ids = {id(p) for p in tag_p}; gr = [{'params': enc_p, 'lr': args.lr * 0.5}, {'params': [p for p in oth_p if id(p) not in ids], 'lr': args.lr}, {'params': tag_p, 'lr': args.lr_tag}]
    opt = torch.optim.AdamW(gr, weight_decay=args.wd)
    warm = min(1000, args.steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1, s / args.steps))))
    if device.type == 'cuda' and os.environ.get('MEMFRAC'):
        torch.cuda.set_per_process_memory_fraction(float(os.environ['MEMFRAC']))   # あふれて PC 全体を巻き込む前に、この学習だけを止める
    step = 0
    if args.init:
        print('init', model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)['model'], strict=False), flush=True)
    if args.init_head: print('init head', model.ehead.load_state_dict(torch.load(args.init_head, map_location=device)), flush=True)
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); step = ck['step']
    ema = None
    if args.ema:
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if args.resume and 'ema' in ck: ema = {k: v.to(device) for k, v in ck['ema'].items()}
    best = -1
    bp = os.path.join(args.out, 'best.pt')
    if args.resume and os.path.exists(bp):           # 再開時に、それまでの最高を引き継ぐ（悪い重みで best.pt を上書きしない）
        best = float(torch.load(bp, map_location='cpu', weights_only=False).get('score', -1))
    if args.compile: model.compile()
    t0 = time.time(); agg = {}; s0 = step
    model.train()
    it = iter(dl)
    while step < (args.stop_at or args.steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            batch = next(it)
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                dn = make_dn(batch, model.cenc.rows(device), stride=args.stride) if args.refine and args.w_dn > 0 else None
                out = model(batch['img'], dn) if args.refine else model(batch['img'])
            loss, logs = (fast_loss if args.refine or args.proto else compute_loss)(out, batch, stride=args.stride)
            if args.refine:
                la = sum(layer_loss(o, batch, args.stride) for o in out['aux']); loss = loss + args.w_aux * la; logs['aux'] = float(la.detach()) / len(out['aux'])
                if dn is not None:
                    ld = [dn_loss(o, dn, batch, args.stride) for o in out['dn']]; loss = loss + args.w_dn * sum(ld); logs['dn0'] = float(ld[0].detach()); logs['dn'] = float(ld[-1].detach())
            if args.proto:
                le = [l for l in (emb_loss(out['emb'][b], batch['tx'][b, :int(batch['ng'][b]), ::2]) for b in range(len(batch['img'])) if int(batch['ng'][b]) > 1) if l is not None]
                if le: le = sum(le) / len(le); loss = loss + args.w_emb * le; logs['emb'] = float(le.detach())
                logs['w'] = float(model.w_proto.detach())
            (loss / args.accum).backward()
            for k, v in logs.items(): agg[k] = agg.get(k, 0) + v / args.accum
            agg['loss'] = agg.get('loss', 0) + float(loss) / args.accum
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.clip)
        opt.step(); sched.step(); step += 1
        if ema is not None and step % 5 == 0:
            d = min(args.ema, (1 + step) / (100 + step)) ** 5
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point: ema[k].lerp_(v, 1 - d)
                    else: ema[k].copy_(v)
        if step % args.log_every == 0 or step == args.steps:
            n = args.log_every if step % args.log_every == 0 else step % args.log_every
            msg = ' '.join(f'{k}={v / n:.4f}' for k, v in agg.items())
            print(f'step {step} {msg} lr={sched.get_last_lr()[1]:.2e} {(time.time() - t0) / (step - s0):.3f}s/it', flush=True)
            agg = {}
        if val_wells and (step % args.val_every == 0 or step == args.steps):
            if ema is not None: raw = {k: v.detach().clone() for k, v in model.state_dict().items()}; model.load_state_dict(ema)
            sc, sub = validate(model, val_wells, device, sol, max_w=args.max_w, pad_to=args.W)
            print(f'VAL step {step} score {sc:.4f}', flush=True)
            if ema is not None: torch.save({'model': ema, 'step': step, 'score': float(sc)}, os.path.join(args.out, 'ema.pt')); model.load_state_dict(raw); del raw
            ck = {**({'ema': ema} if ema is not None else {}), 'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step, 'score': float(sc)}
            torch.save(ck, os.path.join(args.out, 'last.pt'))
            if sc > best:
                best = sc; torch.save(ck, os.path.join(args.out, 'best.pt')); sub.to_csv(os.path.join(args.out, 'val_pred.csv'), index=False)
    print('done best', best, flush=True)


if __name__ == '__main__':
    main()
