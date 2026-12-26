"""モデル C の出発点 (runs/dino_init/last.pt) を作る。cnxt_proto_arc のエンコーダだけを DINOv3 で事前学習した ConvNeXt-Tiny の重みに差し替え、
デコーダと目印の部品は引き継ぐ。重みは timm の convnext_tiny.dinov3_lvd1689m (DINOv3 ライセンス、ログインなしで取得できる)。
usage: python3 src/dino_init.py [runs/cnxt_proto_arc/best.pt] [runs/dino_init/last.pt]"""
import os, sys
import torch, timm

if __name__ == '__main__':
    src, out = (sys.argv[1:] + ['runs/cnxt_proto_arc/best.pt', 'runs/dino_init/last.pt'][len(sys.argv) - 1:])[:2]
    sd = torch.load(src, map_location='cpu', weights_only=False)['model']
    d = timm.create_model('convnext_tiny.dinov3_lvd1689m', pretrained=True, features_only=True).state_dict()
    pre = 'unet.encoder.model.'; ek = [k for k in sd if k.startswith('unet.encoder.')]; n, miss = 0, []
    for k in ek:
        q = k[len(pre):]
        if q in d and d[q].shape == sd[k].shape: sd[k] = d[q].clone(); n += 1
        else: miss.append(k)
    if miss or not n: raise SystemExit(f'エンコーダの重みが対応しません: 置換 {n}、不一致 {miss[:5]}')
    os.makedirs(os.path.dirname(out), exist_ok=True); torch.save({'model': sd}, out); print('DINO INIT', n, out, flush=True)
