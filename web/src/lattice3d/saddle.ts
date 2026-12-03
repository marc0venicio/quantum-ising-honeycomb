// Two-sublattice saddle point evaluated in the browser, used only to animate
// the 3D scene frame by frame (sweeps and transitions between scenes).  The
// settled values shown in the app still come from the API.
//
// Energy per site of the spin-coherent product state with spins
// (sin θ_s, 0, cos θ_s) on sub-redes s = A, B of the honeycomb lattice:
//   E/N = (zJ/2) cos θ_A cos θ_B − (h/2)(cos θ_A + cos θ_B) − (Ω/2)(sin θ_A + sin θ_B).
// For fixed θ_B it is a cos θ_A − b sin θ_A + const, minimised exactly at
// θ_A = atan2(b, −a); alternating these updates (block coordinate descent)
// from a Néel and a uniform start and keeping the lower energy gives the
// global minimum.

export interface Angles { A: number; B: number }

export function energy(t: Angles, h: number, Omega: number, J = 1, z = 3): number {
  const cA = Math.cos(t.A), cB = Math.cos(t.B);
  return 0.5 * z * J * cA * cB - 0.5 * h * (cA + cB) - 0.5 * Omega * (Math.sin(t.A) + Math.sin(t.B));
}

function relax(start: Angles, h: number, Omega: number, J: number, z: number): Angles {
  let { A, B } = start;
  const best = (other: number) => Math.atan2(0.5 * Omega, -(0.5 * z * J * Math.cos(other) - 0.5 * h));
  for (let i = 0; i < 20000; i++) {
    const A1 = best(B);
    const B1 = best(A1);
    const done = Math.abs(A1 - A) + Math.abs(B1 - B) < 1e-13;
    A = A1; B = B1;
    if (done) break;
  }
  return { A, B };
}

export function saddleAngles(h: number, Omega: number, J = 1, z = 3): Angles {
  const starts: Angles[] = [{ A: 0, B: Math.PI }, { A: Math.PI / 2, B: Math.PI / 2 }];
  let out = relax(starts[0], h, Omega, J, z), e = energy(out, h, Omega, J, z);
  for (const s of starts.slice(1)) {
    const t = relax(s, h, Omega, J, z), et = energy(t, h, Omega, J, z);
    if (et < e - 1e-12) { out = t; e = et; }
  }
  // Keep sub-rede A the one closer to +z (the API's convention).
  return Math.cos(out.A) >= Math.cos(out.B) ? out : { A: out.B, B: out.A };
}
