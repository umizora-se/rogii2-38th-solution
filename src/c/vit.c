#include <stdlib.h>
#include <string.h>
#include <math.h>
/* 縦のつながりを考えた復号。行の間の動き |dx| <= D は pen[|dx|]、それより大きな動きは一律 J の減点。存在確率が低い行の根拠は弱める */
void vit(const float *restrict lp, const float *restrict ex, int h, int w, const float *restrict pen, float J, int D, int *out) {
    int W = w + 2 * D; float *s = malloc(W * 4), *n = malloc(w * 4); short *B = malloc((size_t)h * w * 2); float *b = malloc(w * 4); int *a = malloc(w * 4);
    for (int x = 0; x < W; x++) s[x] = -1e18f;
    float p = ex[0] > .05f ? ex[0] : .05f; for (int x = 0; x < w; x++) s[D + x] = lp[x] * p;
    for (int t = 1; t < h; t++) {
        float g = -1e18f; int ga = 0; for (int x = 0; x < w; x++) if (s[D + x] > g) { g = s[D + x]; ga = x; }
        g -= J; for (int x = 0; x < w; x++) { b[x] = g; a[x] = ga; }
        for (int d = -D; d <= D; d++) { float c = pen[abs(d)]; const float *q = s + D + d; for (int x = 0; x < w; x++) { float v = q[x] - c; int m = v > b[x]; b[x] = m ? v : b[x]; a[x] = m ? x + d : a[x]; } }
        p = ex[t] > .05f ? ex[t] : .05f; const float *l = lp + (size_t)t * w; short *bt = B + (size_t)t * w;
        for (int x = 0; x < w; x++) { s[D + x] = b[x] + l[x] * p; bt[x] = (short)a[x]; }
    }
    int x = 0; for (int k = 1; k < w; k++) if (s[D + k] > s[D + x]) x = k;
    out[h - 1] = x; for (int t = h - 1; t > 0; t--) { x = B[(size_t)t * w + x]; out[t - 1] = x; }
    free(s); free(n); free(B); free(b); free(a);
}
