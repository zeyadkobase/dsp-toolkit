# Hand solutions

Working for the 21 cases in `tests/cases.py`. `w` stands for z^-1 to keep the lines short.

## System Engine

**S1.** y[n] = 0.5 y[n-1] + x[n], at rest. H(z) = 1/(1 - 0.5w), so h[n] = 0.5^n u[n].
For x[n] = (1/4)^n u[n], X = 1/(1 - 0.25w) and Y = 1/[(1 - 0.5w)(1 - 0.25w)].
Cover-up at w = 2: 1/(1 - 0.5) = 2. At w = 4: 1/(1 - 2) = -1.
**y[n] = [2(1/2)^n - (1/4)^n] u[n].** Check: y[0] = 1, y[1] = 1 - 1/4 = 3/4 and the recursion gives 1/2 + 1/4 = 3/4.

**S2.** y[n] = 3/4 y[n-1] - 1/8 y[n-2] + x[n]. Denominator 1 - 3/4 w + 1/8 w² = (1 - w/2)(1 - w/4).
This is Y of S1, so **h[n] = [2(1/2)^n - (1/4)^n] u[n].**

**S3.** Block diagram: w1[n] = x[n] + 0.5 w1[n-1], y[n] = w1[n] + 2 w1[n-1].
W1 = X/(1 - 0.5w) and Y = (1 + 2w) W1, so **H(z) = (1 + 2w)/(1 - 0.5w).**
h[n] = 0.5^n u[n] + 2(0.5)^(n-1) u[n-1]. The second term is 4(0.5)^n for n >= 1, so **h[n] = 5(0.5)^n u[n] - 4δ[n].**

**S4.** S1 with y[-1] = 4. The one-sided transform of y[n-1] is wY + y[-1], so
Y(1 - 0.5w) = X + 0.5·4 = X + 2. The extra part is 2/(1 - 0.5w), which is 2(1/2)^n.
**y[n] = 4(1/2)^n - (1/4)^n, n >= 0.** Check: y[0] = 0.5·4 + 1 = 3 = 4 - 1.

**S5.** S1 with x[n] = (1/2)^n u[n]. Y = 1/(1 - 0.5w)², a double pole.
**y[n] = (n + 1)(1/2)^n u[n].**

## Z-Transform Explorer

**Z1.** X = 1/(1 - 1.5w + 0.5w²) = 1/[(1 - w)(1 - 0.5w)]. Cover-up at w = 1: 2. At w = 2: -1.
X = 2/(1 - w) - 1/(1 - 0.5w). Poles at 1 and 0.5 give three ROCs.

| ROC | x[n] | causal | stable |
|---|---|---|---|
| \|z\| > 1 | [2 - (1/2)^n] u[n] | yes | no |
| 1/2 < \|z\| < 1 | -2u[-n-1] - (1/2)^n u[n] | no | no |
| \|z\| < 1/2 | [(1/2)^n - 2] u[-n-1] | no | no |

The unit circle holds the pole z = 1, so no choice is stable.

**Z2.** X = 1/[(1 - w/2)²(1 - 2w)] = A/(1 - w/2) + B/(1 - w/2)² + C/(1 - 2w).
C (w = 1/2): 1/(3/4)² = 16/9. B (w = 2): 1/(1 - 4) = -1/3. At w = 0: A + B + C = 1, so A = 1 + 1/3 - 16/9 = -4/9.
With d[n] = [-4/9 - (n+1)/3](1/2)^n and g[n] = (16/9)2^n:
**|z| > 2:** (d + g)u[n], causal, not stable.
**1/2 < |z| < 2:** d·u[n] - g·u[-n-1], not causal, **stable**.
**|z| < 1/2:** -(d + g)u[-n-1], neither.

**Z3.** X = 1/(1 - w + w²/2). Poles p = 1/2 ± j/2 = (1/√2)e^{±jπ/4}.
Residue at p: 1/(1 - p*/p) = p/(p - p*) = (1/2 + j/2)/j = 1/2 - j/2 = (1/√2)e^{-jπ/4}.
The conjugate pair adds to 2·(1/√2)(1/√2)^n cos(πn/4 - π/4).
**|z| > 1/√2:** √2 (1/√2)^n cos(πn/4 - π/4) u[n], causal and stable. **|z| < 1/√2:** the same with a minus sign and u[-n-1].

**Z4.** X = (1 + 3w + 11/6 w² + 1/3 w³)/(1 + 5/6 w + 1/6 w²). The numerator has the higher degree, so divide first:
(1 + 2w)(1 + 5/6 w + 1/6 w²) = 1 + 17/6 w + 11/6 w² + 1/3 w³, remainder (3 - 17/6)w = w/6.
Denominator = (1 + w/2)(1 + w/3). Cover-up for (w/6): at w = -2: (-1/3)/(1 - 2/3) = -1. At w = -3: (-1/2)/(1 - 3/2) = 1.
**x[n] = δ[n] + 2δ[n-1] + [(-1/3)^n - (-1/2)^n] u[n]** for |z| > 1/2.

## Spectral Module

**D1.** x = {0,1,2,3}, W = -j. X[0] = 6. X[1] = -j - 2 + 3j = -2 + 2j. X[2] = 0 - 1 + 2 - 3 = -2. X[3] = X[1]* = -2 - 2j.

**D2.** x = {2,1,2,1}, h = {1,2,3,4}, N = 4. y[n] = Σ x[k] h[(n-k) mod 4].
y[0] = 2·1 + 1·4 + 2·3 + 1·2 = 14. y[1] = 2·2 + 1·1 + 2·4 + 1·3 = 16. y[2] = 2·3 + 1·2 + 2·1 + 1·4 = 14. y[3] = 2·4 + 1·3 + 2·2 + 1·1 = 16.
**y = {14, 16, 14, 16}.**

**D3.** x = {1,2,3,4}, h = {1,1,1}. Linear: {1, 3, 6, 9, 7, 4}, 6 samples.
N = 4: samples 4 and 5 wrap onto 0 and 1, so {1+7, 3+4, 6, 9} = **{8, 7, 6, 9}**. N = 6 = 4 + 3 - 1: equal to the linear result.

**D4.** x[n] = cos(πn/2) = cos(2π·2n/8), N = 8. A whole number of periods (2), so X[2] = X[6] = N/2 = **4** and all other bins are 0.

## FIR Designer

Used for all: h[n] = (1/M)[Hr(0) + 2 Σ Hr(k) cos(2πk(n - (M-1)/2)/M)].

**F1.** M = 15, Hr = {1,1,1,1,0.4,0,0,0}. The centre is easiest by hand: every cosine is 1, so
h[7] = (1/15)[1 + 2(1 + 1 + 1 + 0.4)] = 7.8/15 = **0.52**. At n = 2 (n - 7 = -5) the cosines are cos(2πk/3) = -1/2, -1/2, 1, -1/2 for k = 1..4, so
h[2] = (1/15)[1 + 2(-1/2 - 1/2 + 1 - 0.2)] = 0.6/15 = **0.04**. The other six values follow from the same sum with a calculator. This is a standard textbook design (Proakis & Manolakis, frequency-sampling section).

**F2.** M = 3, Hr = {1, 0}: only the k = 0 term is left, so h[n] = **1/3 for n = 0, 1, 2**, the moving average, with its zero at 2π/3.

**F3.** M = 4, Hr = {1, 1/√2, 0}. h[n] = (1/4)[1 + √2 cos(π(n - 1.5)/2)].
n = 0: cos(3π/4) = -1/√2, h = 0. n = 1: cos(π/4) = 1/√2, h = 1/2. **h = {0, 1/2, 1/2, 0}.**

**F4.** Amplitudes: {½,½} → cos(ω/2), low-pass, edge at π/2. {-¼,½,-¼} → (1 - cos ω)/2, high-pass, edge where cos ω = 1 - √2, ω = 0.6360π.
{½,0,-½} → |sin ω|, band-pass, edges π/4 and 3π/4. {½,0,½} → |cos ω|, band-stop, same edges. Types II, I, III, I from length and symmetry.

## IIR Designer

**I1.** ωp = 0.2π, ωs = 0.3π, 1 dB, 15 dB.
Selectivity: tan(0.15π)/tan(0.1π) = 0.509525/0.324920 = 1.56816.
Discrimination: √[(10^1.5 - 1)/(10^0.1 - 1)] = √(30.6228/0.258925) = 10.8752.
Butterworth: ln 10.8752 / ln 1.56816 = 2.38648/0.449902 = 5.3045 → **N = 6**.
Chebyshev: acosh 10.8752 / acosh 1.56816 = 3.07750/1.02105 = 3.0141 → **N = 4**.

**I2.** 3 dB at π/2. With T = 2, Ω = tan(π/4) = 1. Stop edge 0.8π: Ωs = tan(0.4π) = 3.0777, 10 dB.
N = ½ log10(10 - 1)/log10(3.0777) = 0.977 → 1. H(s) = 1/(s + 1), s = (1 - w)/(1 + w):
**H(z) = (1 + w)/2.**

**I3.** Same with 15 dB: N = ½ log10(30.62)/log10(3.0777) = 1.522 → 2. H(s) = 1/(s² + √2 s + 1). Substituting and multiplying by (1 + w)²:
**H(z) = (1 + w)²/[(2 + √2) + (2 - √2)w²]**, so b0 = 1/(2 + √2) = 0.29289 and a2 = 0.17157. The w term in the denominator cancels.

**I4.** High-pass, passband edge π/2, stopband edge 0.2π, 15 dB. 1/tan(0.1π) = 3.0777, so N = 2 again. With s → 1/s, the bilinear map becomes (1 + w)/(1 - w), which replaces w by -w:
**H(z) = (1 - w)²/[(2 + √2) + (2 - √2)w²].**
