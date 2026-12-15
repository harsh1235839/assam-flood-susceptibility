# References

The PDFs are not stored in this repo because of copyright. Get them through IEEE Xplore or from the project owner.

1. **S. Gandhi, A. Rana, *EarthSense AI*.** The research paper on Assam flood hazard mapping.
   - It built a hazard index from VV change, elevation, slope and distance to river.
   - Cachar experiment: CNN, GCN, CNN+GCN and CNN+GCN+Transformer. Best F1 was 0.131, IoU 0.070 and AP 0.069 at a 226 m grid.
   - This project addresses its stated limitations: proxy labels, a single event, and no leave-one-layer-out test.
2. ***Cross-Frequency Adaptive Synergistic Mamba* (CFAS-Mamba)**, IEEE TGRS 2026. Wavelet (Haar SWT) low/high-frequency branches with Mamba, for hyperspectral classification.
3. ***Domain-Adaptive Mamba* (DAMamba)**, IEEE TIP 2026. Prototype-based domain adaptation for cross-scene classification. Code: github.com/PuhongDuan/DAMamba
4. ***HyPyraMamba***, IEEE TGRS 2026. Pyramid spectral attention, spectral/spatial Mamba and adaptive expert depthwise convolutions.
5. ***Wavelet Spectral-Spatial Mamba Network* (WSSMamba)**, IEEE TCSVT 2026. Adaptive wavelet fusion with frequency-specific attention.

Ideas taken from papers 2–5 (optional upgrades, PLAN.md task 9):
- linear-cost Mamba in place of the Transformer;
- wavelet features for flood boundaries;
- domain adaptation for transferring to other districts.
