# Validation table

| ID | Module | Case | Compared with | Largest difference | Limit | Result |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | System Engine | y[n] = 0.5y[n-1] + x[n], input (1/4)^n u[n] | hand solution | 0 | 1e-09 | pass |
| S2 | System Engine | y[n] = 3/4 y[n-1] - 1/8 y[n-2] + x[n], impulse response | hand solution | 0 | 1e-09 | pass |
| S3 | System Engine | Direct form II block diagram, H(z) and h[n] | hand solution | 2.2e-16 | 1e-09 | pass |
| S4 | System Engine | S1 with the initial condition y[-1] = 4 | hand solution | 0 | 1e-09 | pass |
| S5 | System Engine | S1 driven at its own pole, input (1/2)^n u[n] | hand solution | 0 | 1e-09 | pass |
| Z1 | Z-Transform Explorer | 1 / (1 - 1.5z^-1 + 0.5z^-2), all three ROCs | hand solution | 0 | 1e-09 | pass |
| Z2 | Z-Transform Explorer | Double pole at 1/2 and a pole at 2, all three ROCs | hand solution | 4.5e-13 | 1e-09 | pass |
| Z3 | Z-Transform Explorer | Complex poles 1/2 ± j/2, both ROCs | hand solution | 1.4e-14 | 1e-09 | pass |
| Z4 | Z-Transform Explorer | Improper fraction, long division first | hand solution | 1.2e-16 | 1e-09 | pass |
| D1 | Spectral Module | 4-point DFT of {0, 1, 2, 3} | hand solution | 5.0e-16 | 1e-09 | pass |
| D2 | Spectral Module | {2,1,2,1} circularly convolved with {1,2,3,4} | hand solution | 0 | 1e-09 | pass |
| D3 | Spectral Module | {1,2,3,4} with {1,1,1}: linear, N = 4 and N = 6 | hand solution | 0 | 1e-09 | pass |
| D4 | Spectral Module | 8-point DFT of cos(pi n / 2) | hand solution | 1.2e-15 | 1e-09 | pass |
| F1 | FIR Designer | Low-pass, M = 15, Hr = {1,1,1,1,0.4,0,0,0} (printed to 7 figures) | hand solution | 4.4e-08 | 1e-06 | pass |
| F2 | FIR Designer | M = 3, Hr = {1, 0}: the 3-point moving average | hand solution | 0 | 1e-09 | pass |
| F3 | FIR Designer | M = 4, Hr = {1, 1/sqrt 2, 0} | hand solution | 5.6e-17 | 1e-09 | pass |
| F4 | FIR Designer | Type and 3 dB edges of four short filters | hand solution | 7.6e-05 | 0.0005 | pass |
| I1 | IIR Designer | wp = 0.2pi, ws = 0.3pi, 1 dB, 15 dB: both orders | hand solution | 5.4e-05 | 0.0005 | pass |
| I2 | IIR Designer | First-order Butterworth, 3 dB at pi/2 | hand solution | 5.6e-17 | 1e-09 | pass |
| I3 | IIR Designer | Second-order Butterworth, 3 dB at pi/2 | hand solution | 1.9e-16 | 1e-09 | pass |
| I4 | IIR Designer | High-pass version of I3 | hand solution | 1.1e-16 | 1e-09 | pass |
| R1 | System Engine | 50 random systems, 80 samples | scipy.signal.lfilter | 5.3e-15 | 1e-09 | pass |
| R2 | Z-Transform Explorer | 50 random third-order systems | scipy.signal.residuez | 2.7e-14 | 1e-07 | pass |
| R3 | System Engine | 50 random systems, 256 frequencies | scipy.signal.freqz | 1.9e-13 | 1e-09 | pass |
| R4 | Spectral Module | every N from 1 to 129 | numpy.fft.fft | 3.0e-14 | 1e-09 | pass |
| R5 | Spectral Module | 50 random pairs | numpy.convolve | 3.6e-15 | 1e-09 | pass |
| R6 | FIR Designer | M = 3 to 59, both sample grids | scipy.signal.freqz | 3.8e-14 | 1e-09 | pass |
| R7 | IIR Designer | 400 orders: number that differ | buttord, cheb1ord | 0 | 0.5 | pass |
| R8 | IIR Designer | 400 designs, complex response | butter, cheby1 | 6.5e-14 | 1e-06 | pass |
| R9 | IIR Designer | 20 filters, 300 samples | scipy.signal.sosfilt | 0 | 1e-09 | pass |
