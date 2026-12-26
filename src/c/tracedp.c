/* 帯の中の道筋: 各行の得 = 線の長さ * (当たりの確率 + 留まるおまけ)、横の移動は |ずれ| * lam の損。N=128 区間 */
#include <stdlib.h>
#include <math.h>
#define K 128
#define T 800
#pragma GCC optimize("O3")
void tracedp(int n, const float *Q, const int *C, const unsigned char *own, float lam, float stay, int *out) {
  #pragma omp parallel for schedule(dynamic, 4)
  for (int s = 0; s < n; s++) {
    const float *q = Q + (long)s * T * K; const int *c = C + (long)s * T; const unsigned char *o = own + (long)s * T;
    float v[K], u[K]; short *bk = malloc(sizeof(short) * T * K); int from[K];
    for (int j = 0; j < K; j++) v[j] = 0;
    for (int t = 0; t < T; t++) {
      /* 最大 (v[i] - lam*|i-j|)。左右 2 回の走査 */
      for (int j = 0; j < K; j++) { u[j] = v[j]; from[j] = j; }
      if (t) {
        for (int j = 1; j < K; j++) if (u[j-1] - lam > u[j]) { u[j] = u[j-1] - lam; from[j] = from[j-1]; }
        for (int j = K - 2; j >= 0; j--) if (u[j+1] - lam > u[j]) { u[j] = u[j+1] - lam; from[j] = from[j+1]; }
      }
      float w = 0;
      if (o[t]) { float a = t ? hypotf((float)(c[t] - c[t-1]), 2.f) : 2.f, b = t < T-1 ? hypotf((float)(c[t+1] - c[t]), 2.f) : 2.f; w = (a + b) / 2; if (w > 60) w = 60; }
      for (int j = 0; j < K; j++) { bk[(long)t * K + j] = from[j]; v[j] = u[j] + w * (q[t * K + j] + (j == K / 2 ? stay : 0)); }
    }
    int j = 0; for (int i = 1; i < K; i++) if (v[i] > v[j]) j = i;
    for (int t = T - 1; t >= 0; t--) { out[(long)s * T + t] = j; j = bk[(long)t * K + j]; }
    free(bk);
  }
}
