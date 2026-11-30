// Magma-like colour ramp, 256 entries of [r, g, b].
const STOPS: [number, number, number, number][] = [
  [0.0, 0, 0, 4],
  [0.13, 28, 16, 68],
  [0.25, 79, 18, 123],
  [0.38, 129, 37, 129],
  [0.5, 181, 54, 122],
  [0.63, 229, 89, 100],
  [0.75, 251, 135, 97],
  [0.88, 254, 194, 135],
  [1.0, 252, 253, 191],
];

export function buildLut(gamma = 1.0, floor = 0): Uint8ClampedArray {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    let x = Math.max(0, (i / 255 - floor) / (1 - floor));
    x = Math.pow(x, gamma);
    let k = 0;
    while (k < STOPS.length - 2 && x > STOPS[k + 1][0]) k++;
    const [p0, r0, g0, b0] = STOPS[k];
    const [p1, r1, g1, b1] = STOPS[k + 1];
    const f = Math.min(1, Math.max(0, (x - p0) / (p1 - p0)));
    lut[3 * i] = r0 + (r1 - r0) * f;
    lut[3 * i + 1] = g0 + (g1 - g0) * f;
    lut[3 * i + 2] = b0 + (b1 - b0) * f;
  }
  return lut;
}
