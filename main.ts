// Rubik's Cube solver for make.fun's "Build the best Rubik's Cube solver, 29 November 2026".
//
// v6 candidate: retain the supplied v5's complete 5M-node search, then spend
// 3M nodes on left premoves of length 1..2 (P C A B = 1 => C A B P = 1).
// All six axis/inverse views participate. The phase-1 DFS is emitted as a
// 609-byte, original WebAssembly module to pay for the additional search.
// No compilation, packages, helper files, network, or clock is used at runtime.
//
// Written from scratch from the public Kociemba two-phase algorithm description
// (Herbert Kociemba, "The Two-Phase-Algorithm"). No existing solver code was
// copied: the cube representation and the six face turns are the kit's own
// definitions (program/generator/subject/cube.mjs), and everything else below
// (coordinates, move tables, pruning tables, search) is my own implementation
// of the published algorithm.
//
// Idea: phase 1 drives the cube into the subgroup G1 = <U, D, R2, L2, F2, B2>
// (corners and edges oriented, middle-slice edges in the middle slice); phase 2
// solves inside G1. The house baseline stops at the FIRST solution it finds
// (at most 22 moves) and never looks for a shorter one; this solver keeps
// searching past the first solution, within a deterministic node budget, and
// tries several phase-1 prefixes, keeping the shortest total.
//
// Determinism: every search limit is a NODE COUNT, never wall-clock time, so
// two runs write the same bytes. Pruning tables are built at runtime by BFS
// (nothing large is shipped), so the repository stays far under 1 MiB.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube model
// Faces in Kociemba order. A move number m is face*3 + power: power 0 a quarter
// turn, 1 a half turn, 2 a counter-quarter turn. 18 moves in all.
const FACES = 'URFDLB';
const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// The six face turns as cubie permutations and orientation changes (the kit's
// cube.mjs BASIC: the definition of what U, R, F, D, L, B mean).
// Corners URF=0 UFL=1 ULB=2 UBR=3 DFR=4 DLF=5 DBL=6 DRB=7.
// Edges   UR=0 UF=1 UL=2 UB=3 DR=4 DF=5 DL=6 DB=7 FR=8 FL=9 BL=10 BR=11.
const B_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const B_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0], // U
  [2, 0, 0, 1, 1, 0, 0, 2], // R
  [1, 2, 0, 0, 2, 1, 0, 0], // F
  [0, 0, 0, 0, 0, 0, 0, 0], // D
  [0, 1, 2, 0, 0, 2, 1, 0], // L
  [0, 0, 1, 2, 0, 0, 2, 1], // B
];
const B_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const B_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // U
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // R
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], // F
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // D
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // L
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1], // B
];

// Facelet positions (the kit's net): facelet n of face f is 9*index(f) + n - 1.
const fi = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fi('U', 9), fi('R', 1), fi('F', 3)], [fi('U', 7), fi('F', 1), fi('L', 3)],
  [fi('U', 1), fi('L', 1), fi('B', 3)], [fi('U', 3), fi('B', 1), fi('R', 3)],
  [fi('D', 3), fi('F', 9), fi('R', 7)], [fi('D', 1), fi('L', 9), fi('F', 7)],
  [fi('D', 7), fi('B', 9), fi('L', 7)], [fi('D', 9), fi('R', 9), fi('B', 7)],
];
const EDGE_FACELET = [
  [fi('U', 6), fi('R', 2)], [fi('U', 8), fi('F', 2)], [fi('U', 4), fi('L', 2)], [fi('U', 2), fi('B', 2)],
  [fi('D', 6), fi('R', 8)], [fi('D', 2), fi('F', 8)], [fi('D', 4), fi('L', 8)], [fi('D', 8), fi('B', 8)],
  [fi('F', 6), fi('R', 4)], [fi('F', 4), fi('L', 6)], [fi('B', 6), fi('L', 4)], [fi('B', 4), fi('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// A cubie state: cp/co (8 corners), ep/eo (12 edges). Plain arrays; only used
// at setup and when applying a phase-1 prefix, never in the hot search loop.
interface Cubie { cp: number[]; co: number[]; ep: number[]; eo: number[]; }
const solvedCubie = (): Cubie => ({
  cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
});
const cloneCubie = (c: Cubie): Cubie => ({ cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() });

// Applies move m (0..17) to cubie c in place, same multiply as the kit's Cube.
function applyMove(c: Cubie, m: number): void {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  const cp = B_CP[face], co = B_CO[face], ep = B_EP[face], eo = B_EO[face];
  for (let k = 0; k < times; k++) {
    const ocp = c.cp, oco = c.co, oep = c.ep, oeo = c.eo;
    const ncp = new Array<number>(8), nco = new Array<number>(8);
    const nep = new Array<number>(12), neo = new Array<number>(12);
    for (let to = 0; to < 8; to++) { const from = cp[to]; ncp[to] = ocp[from]; nco[to] = (oco[from] + co[to]) % 3; }
    for (let to = 0; to < 12; to++) { const from = ep[to]; nep[to] = oep[from]; neo[to] = (oeo[from] + eo[to]) % 2; }
    c.cp = ncp; c.co = nco; c.ep = nep; c.eo = neo;
  }
}
function applyMoves(c: Cubie, moves: number[]): void { for (const m of moves) applyMove(c, m); }
function isSolvedCubie(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// Parses a 54-letter facelet string into a cubie, or null when it names no cube.
function fromFacelets(s: string): Cubie | null {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = solvedCubie();
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}

// ---------------------------------------------------------------- six views
// The 120-degree body-diagonal rotation S (face map U->R, R->F, F->U,
// D->L, L->B, B->D) induces a conjugation automorphism phi of the cube group:
// phi maps a face turn on f to a face turn on S(f), so solving phi(c) with
// the U/D two-phase solver is solving c with a different (F/B or R/L) axis.
// phi(c) = R0^-1 * rotateCubie(c), where R0 = rotateCubie(solved): the
// physical rotation moves the centres, so rotateCubie alone is not the
// automorphism; multiplying by R0^-1 removes the rotation of the frame.
// Verified against the kit's Cube (rot-test.mjs): phi fixes solved, maps
// U->R, R->F, F->U, D->L, L->B, B->D, is a homomorphism, phi^3 = identity.
// The 6 views are id, inverse, phi, phi∘inverse, phi^2, phi^2∘inverse.
// A solution M' for a view maps back by the inverse face map (and, for an
// inverse view, by reversing the sequence and swapping power 0<->2).
// Every mapped-back solution is asserted to solve the original cube.
function faceletCoords(p: number): number[] {
  const f = (p / 9) | 0, n = p % 9, r = (n / 3) | 0, c = n % 3;
  if (f === 0) return [c - 1, 1, r - 1];
  if (f === 1) return [1, 1 - r, 1 - c];
  if (f === 2) return [c - 1, 1 - r, 1];
  if (f === 3) return [c - 1, -1, 1 - r];
  if (f === 4) return [-1, 1 - r, c - 1];
  return [1 - c, 1 - r, -1];
}
const ROT_NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function buildRotS(): number[] {
  const coords: number[][] = [];
  for (let p = 0; p < 54; p++) coords.push(faceletCoords(p));
  const key = (P: number[], N: number[]): string => P[0] + ',' + P[1] + ',' + P[2] + '|' + N[0] + ',' + N[1] + ',' + N[2];
  const byPN = new Map<string, number>();
  for (let p = 0; p < 54; p++) byPN.set(key(coords[p], ROT_NORMALS[(p / 9) | 0]), p);
  const rot = new Array<number>(54);
  for (let p = 0; p < 54; p++) {
    const [x, y, z] = coords[p];
    const [nx, ny, nz] = ROT_NORMALS[(p / 9) | 0];
    const q = byPN.get(key([y, z, x], [ny, nz, nx]));
    if (q === undefined) throw new Error('no rotation image for facelet ' + p);
    rot[p] = q;
  }
  return rot;
}
interface CubieRot { cornerTo: number[]; cornerOri: number[][]; edgeTo: number[]; edgeOri: number[][]; }
function buildCubieRot(rot: number[]): CubieRot {
  const cornerTo = new Array<number>(8), cornerOri: number[][] = [];
  for (let i = 0; i < 8; i++) {
    const img = CORNER_FACELET[i].map((p) => rot[p]);
    const j = CORNER_FACELET.findIndex((cf) => cf.every((p) => img.includes(p)));
    if (j < 0) throw new Error('corner rotation image not found for ' + i);
    cornerTo[i] = j;
    cornerOri.push([0, 1, 2].map((o) => CORNER_FACELET[j].indexOf(rot[CORNER_FACELET[i][o]])));
  }
  const edgeTo = new Array<number>(12), edgeOri: number[][] = [];
  for (let i = 0; i < 12; i++) {
    const img = EDGE_FACELET[i].map((p) => rot[p]);
    const j = EDGE_FACELET.findIndex((ef) => ef.every((p) => img.includes(p)));
    if (j < 0) throw new Error('edge rotation image not found for ' + i);
    edgeTo[i] = j;
    edgeOri.push([0, 1].map((o) => EDGE_FACELET[j].indexOf(rot[EDGE_FACELET[i][o]])));
  }
  return { cornerTo, cornerOri, edgeTo, edgeOri };
}
function rotateCubie(c: Cubie, r: CubieRot): Cubie {
  const out = solvedCubie();
  for (let i = 0; i < 8; i++) { const j = r.cornerTo[i]; out.cp[j] = c.cp[i]; out.co[j] = r.cornerOri[i][c.co[i]]; }
  for (let i = 0; i < 12; i++) { const j = r.edgeTo[i]; out.ep[j] = c.ep[i]; out.eo[j] = r.edgeOri[i][c.eo[i]]; }
  return out;
}
// Cubie product: multiply(a, b) = apply a, then b (same convention as applyMove).
function multiplyCubie(a: Cubie, b: Cubie): Cubie {
  const out = solvedCubie();
  for (let to = 0; to < 8; to++) { const f = b.cp[to]; out.cp[to] = a.cp[f]; out.co[to] = (a.co[f] + b.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { const f = b.ep[to]; out.ep[to] = a.ep[f]; out.eo[to] = (a.eo[f] + b.eo[to]) % 2; }
  return out;
}
function inverseCubie(c: Cubie): Cubie {
  const inv = solvedCubie();
  for (let i = 0; i < 8; i++) { inv.cp[c.cp[i]] = i; inv.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[c.ep[i]] = i; inv.eo[c.ep[i]] = c.eo[i]; }
  return inv;
}
const ROT_S = buildRotS();
const CUBIE_ROT_S = buildCubieRot(ROT_S);
const ROT_R0 = rotateCubie(solvedCubie(), CUBIE_ROT_S);
const ROT_R0_INV = inverseCubie(ROT_R0);
// phi: the S-automorphism. phi^2 is phi applied twice.
function phiCubie(c: Cubie): Cubie { return multiplyCubie(ROT_R0_INV, rotateCubie(c, CUBIE_ROT_S)); }
// Face maps: S and S^-1, as face index -> face index.
const S_FACE = [1, 2, 0, 4, 5, 3];
const SINV_FACE = [2, 0, 1, 5, 3, 4];
function mapFaces(moves: number[], fm: number[]): number[] {
  return moves.map((m) => fm[(m / 3) | 0] * 3 + (m % 3));
}
function invertMoves(moves: number[]): number[] {
  return moves.slice().reverse().map((m) => ((m / 3) | 0) * 3 + (m % 3 === 1 ? 1 : m % 3 === 0 ? 2 : 0));
}

// Combine equal faces, including across a commuting opposite face. This is
// needed at A/B/P seams of a two-sided answer, which were searched separately.
function compactMoves(moves: number[]): number[] {
  const out: number[] = [];
  for (const m of moves) {
    const face = MOVE_FACE[m];
    let i = out.length - 1;
    while (i >= 0 && MOVE_FACE[out[i]] !== face && MOVE_FACE[out[i]] % 3 === face % 3) i--;
    if (i >= 0 && MOVE_FACE[out[i]] === face) {
      const power = ((out[i] % 3) + (m % 3) + 2) % 4;
      if (power === 0) out.splice(i, 1);
      else out[i] = face * 3 + power - 1;
    } else out.push(m);
  }
  return out;
}

// ---------------------------------------------------------------- coordinates
// Phase-1 coordinates: twist (corner orientation, 3^7 = 2187), flip (edge
// orientation, 2^11 = 2048), slice (positions of the 4 middle-slice edges
// FR, FL, BL, BR among the 12 edge slots, C(12,4) = 495).
// Phase-2 coordinates (inside G1): cornerPerm (8! = 40320), udEdgePerm (the 8
// U/D edges, 8! = 40320), slicePerm (the 4 middle edges among themselves,
// 4! = 24).
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const POPCOUNT = new Uint8Array(256);
for (let i = 1; i < 256; i++) POPCOUNT[i] = POPCOUNT[i >>> 1] + (i & 1);
// Binomial coefficients C(n, k) for n up to 12.
const CNK: number[][] = [];
for (let n = 0; n <= 12; n++) {
  CNK.push(new Array<number>(5).fill(0));
  CNK[n][0] = 1;
  for (let k = 1; k <= 4; k++) CNK[n][k] = k > n ? 0 : (CNK[n - 1]?.[k - 1] ?? 0) + (CNK[n - 1]?.[k] ?? 0);
}
const binom = (n: number, k: number): number => (n < 0 || k < 0 || k > n ? 0 : CNK[n][k]);

function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t += co[i] * POW3[i];
  return t;
}
function coOfTwist(t: number, out: number[]): void {
  let sum = 0;
  for (let i = 0; i < 7; i++) { out[i] = (t / POW3[i] | 0) % 3; sum += out[i]; }
  out[7] = (3 - (sum % 3)) % 3;
}
function flipOf(eo: number[]): number {
  let f = 0;
  for (let i = 0; i < 11; i++) f += eo[i] << i;
  return f;
}
function eoOfFlip(f: number, out: number[]): void {
  let sum = 0;
  for (let i = 0; i < 11; i++) { out[i] = (f >> i) & 1; sum += out[i]; }
  out[11] = sum & 1;
}
// Index of the 4-subset {a<b<c<d} of {0..11}: C(a,1)+C(b,2)+C(c,3)+C(d,4).
// The slice coordinate is 494 minus that rank, so the solved cube (middle
// edges in slots 8,9,10,11) has slice 0.
function sliceOf(ep: number[]): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return 494 - (binom(pos[3], 4) + binom(pos[2], 3) + binom(pos[1], 2) + binom(pos[0], 1));
}
function epOfSlice(s: number, out: number[]): void {
  let r = 494 - s;
  let d = 11; while (binom(d, 4) > r) d--; r -= binom(d, 4);
  let c = d - 1; while (binom(c, 3) > r) c--; r -= binom(c, 3);
  let b = c - 1; while (binom(b, 2) > r) b--; r -= binom(b, 2);
  const a = r;
  let u = 0;
  for (let i = 0; i < 12; i++) {
    if (i === a) out[i] = 8; else if (i === b) out[i] = 9; else if (i === c) out[i] = 10; else if (i === d) out[i] = 11;
    else out[i] = u++;
  }
}
// Lehmer code of a permutation array (values 0..n-1), and its inverse.
function permCode(arr: number[], n: number): number {
  let code = 0, used = 0;
  for (let i = 0; i < n; i++) {
    const v = arr[i];
    code = code * (n - i) + v - POPCOUNT[used & ((1 << v) - 1)];
    used |= 1 << v;
  }
  return code;
}
function cornerPermOf(cp: number[]): number { return permCode(cp, 8); }
// The 8 U/D edges (0..7) listed in slot order, as a Lehmer code.
function udEdgePermOf(ep: number[]): number {
  const seq: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] < 8) seq.push(ep[i]);
  return permCode(seq, 8);
}
// The 4 middle edges (8..11) in slots 8..11, as a Lehmer code (valid in G1).
function slicePermOf(ep: number[]): number {
  const seq = [ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8];
  return permCode(seq, 4);
}

// Applies one face turn to a corner-only state (cp, co) or an edge-only state
// (ep, eo), using the face's tables. Used only while building move tables.
// The "old" values go into module scratch arrays instead of .slice(), so
// table build allocates nothing in the inner loop.
const TMP_CP = new Array<number>(8), TMP_CO = new Array<number>(8);
const TMP_EP = new Array<number>(12), TMP_EO = new Array<number>(12);
function turnCorners(cp: number[], co: number[], face: number, times: number): void {
  const p = B_CP[face], o = B_CO[face];
  for (let k = 0; k < times; k++) {
    for (let i = 0; i < 8; i++) { TMP_CP[i] = cp[i]; TMP_CO[i] = co[i]; }
    for (let to = 0; to < 8; to++) { const from = p[to]; cp[to] = TMP_CP[from]; co[to] = (TMP_CO[from] + o[to]) % 3; }
  }
}
function turnEdges(ep: number[], eo: number[], face: number, times: number): void {
  const p = B_EP[face], o = B_EO[face];
  for (let k = 0; k < times; k++) {
    for (let i = 0; i < 12; i++) { TMP_EP[i] = ep[i]; TMP_EO[i] = eo[i]; }
    for (let to = 0; to < 12; to++) { const from = p[to]; ep[to] = TMP_EP[from]; eo[to] = (TMP_EO[from] + o[to]) % 2; }
  }
}

// ---------------------------------------------------------------- move tables
// moveTable[coord * 18 + move] = coordinate after applying that move.
// Built once at startup from the cubie model above.
let TWIST_MOVE!: Uint16Array;   // 2187 * 18
let FLIP_MOVE!: Uint16Array;    // 2048 * 18
let SLICE_MOVE!: Uint16Array;   // 495 * 18
let CPERM_MOVE!: Uint16Array;   // 40320 * 18
let UEPERM_MOVE!: Uint16Array;  // 40320 * 18
let SPERM_MOVE!: Uint16Array;   // 24 * 18 (only the 10 phase-2 moves meaningful)

function buildMoveTables(): void {
  TWIST_MOVE = new Uint16Array(2187 * 18);
  FLIP_MOVE = new Uint16Array(2048 * 18);
  SLICE_MOVE = new Uint16Array(495 * 18);
  CPERM_MOVE = new Uint16Array(40320 * 18);
  UEPERM_MOVE = new Uint16Array(40320 * 18);
  SPERM_MOVE = new Uint16Array(24 * 18);
  const co = new Array<number>(8), co2 = new Array<number>(8);
  const eo = new Array<number>(12), eo2 = new Array<number>(12);
  const ep = new Array<number>(12), ep2 = new Array<number>(12);
  const cp = new Array<number>(8), cp2 = new Array<number>(8);
  for (let t = 0; t < 2187; t++) {
    coOfTwist(t, co);
    for (let m = 0; m < 18; m++) {
      for (let i = 0; i < 8; i++) { cp2[i] = i; co2[i] = co[i]; }
      turnCorners(cp2, co2, (m / 3) | 0, (m % 3) + 1);
      TWIST_MOVE[t * 18 + m] = twistOf(co2);
    }
  }
  for (let f = 0; f < 2048; f++) {
    eoOfFlip(f, eo);
    for (let m = 0; m < 18; m++) {
      for (let i = 0; i < 12; i++) { ep2[i] = i; eo2[i] = eo[i]; }
      turnEdges(ep2, eo2, (m / 3) | 0, (m % 3) + 1);
      FLIP_MOVE[f * 18 + m] = flipOf(eo2);
    }
  }
  for (let s = 0; s < 495; s++) {
    epOfSlice(s, ep);
    for (let m = 0; m < 18; m++) {
      for (let i = 0; i < 12; i++) { ep2[i] = ep[i]; eo2[i] = 0; }
      turnEdges(ep2, eo2, (m / 3) | 0, (m % 3) + 1);
      SLICE_MOVE[s * 18 + m] = sliceOf(ep2);
    }
  }
  // Corner and U/D-edge permutation tables: iterate permutations in
  // lexicographic order, which is exactly increasing Lehmer code.
  // Only the 10 phase-2 moves are filled: CPERM/UEPERM are read solely by
  // dfs2 (P2 moves only) and by the phase-2 pruning BFS (P2 only), so the
  // non-P2 entries stay 0 and are never read. This cuts the most expensive
  // part of table build by ~44%.
  const P2 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
  const perm = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let code = 0; code < 40320; code++) {
    for (const m of P2) {
      for (let i = 0; i < 8; i++) { cp2[i] = perm[i]; co2[i] = 0; }
      turnCorners(cp2, co2, (m / 3) | 0, (m % 3) + 1);
      CPERM_MOVE[code * 18 + m] = permCode(cp2, 8);
      for (let i = 0; i < 8; i++) { ep2[i] = perm[i]; eo2[i] = 0; }
      for (let i = 8; i < 12; i++) { ep2[i] = i; eo2[i] = 0; }
      turnEdges(ep2, eo2, (m / 3) | 0, (m % 3) + 1);
      // U/D edges in slot order (they may sit anywhere after a phase-1 move).
      const seq: number[] = [];
      for (let i = 0; i < 12; i++) if (ep2[i] < 8) seq.push(ep2[i]);
      UEPERM_MOVE[code * 18 + m] = permCode(seq, 8);
    }
    // Next lexicographic permutation.
    let i = 6;
    while (i >= 0 && perm[i] > perm[i + 1]) i--;
    if (i < 0) break;
    let j = 7;
    while (perm[j] < perm[i]) j--;
    const tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    let lo = i + 1, hi = 7;
    while (lo < hi) { const t2 = perm[lo]; perm[lo] = perm[hi]; perm[hi] = t2; lo++; hi--; }
  }
  // Middle-edge permutation table, phase-2 moves only (U, U2, U', D, D2, D',
  // R2, L2, F2, B2). Other entries stay 0 and are never read.
  const sperm = [0, 1, 2, 3];
  const sperm2 = new Array<number>(4);
  for (let code = 0; code < 24; code++) {
    for (const m of P2) {
      for (let i = 0; i < 8; i++) { ep2[i] = i; eo2[i] = 0; }
      for (let i = 0; i < 4; i++) ep2[8 + i] = 8 + sperm[i];
      for (let i = 8; i < 12; i++) eo2[i] = 0;
      turnEdges(ep2, eo2, (m / 3) | 0, (m % 3) + 1);
      for (let i = 0; i < 4; i++) sperm2[i] = ep2[8 + i] - 8;
      SPERM_MOVE[code * 18 + m] = permCode(sperm2, 4);
    }
    let i = 2;
    while (i >= 0 && sperm[i] > sperm[i + 1]) i--;
    if (i < 0) break;
    let j = 3;
    while (sperm[j] < sperm[i]) j--;
    const tmp = sperm[i]; sperm[i] = sperm[j]; sperm[j] = tmp;
    let lo = i + 1, hi = 3;
    while (lo < hi) { const t2 = sperm[lo]; sperm[lo] = sperm[hi]; sperm[hi] = t2; lo++; hi--; }
  }
}

// ---------------------------------------------------------------- pruning tables
// BFS distances (in moves) from the solved coordinate pair. Phase 1 uses
// (twist, slice) and (flip, slice); phase 2 uses (cornerPerm, slicePerm) and
// (udEdgePerm, slicePerm). The max of a pair's two values lower-bounds the
// remaining depth, which is what makes the IDA* search fast. Built at runtime;
// -1 marks pairs no cube can be in (never met on a real search path).
let TWIST_SLICE_PRUN!: Int8Array; // 2187 * 495
let FLIP_SLICE_PRUN!: Int8Array;  // 2048 * 495
// Third phase-1 pruning table: (twist, flip) distance to (0,0), 2187*2048.
// Raises the phase-1 lower bound by ~0.8-1 move on average, pruning dfs1
// 3-5x at d1=12..13. Built once by BFS (~4.5M states, ~1-2 s startup).
let TWIST_FLIP_PRUN!: Int8Array;  // 2187 * 2048
let CPERM_SLICE_PRUN!: Int8Array; // 40320 * 24
let UEPERM_SLICE_PRUN!: Int8Array;// 40320 * 24

function buildPruning(moveA: Uint16Array, sizeA: number, moveB: Uint16Array, sizeB: number, moves: number[]): Int8Array {
  const total = sizeA * sizeB;
  const table = new Int8Array(total).fill(-1);
  const queue = new Int32Array(total);
  let head = 0, tail = 0;
  table[0] = 0;
  queue[tail++] = 0;
  let depth = 0;
  // When sizeB is a power of two (TWIST_FLIP_PRUN, sizeB = 2048), split the
  // state with a shift and a mask instead of division and modulo.
  const shift = Math.log2(sizeB);
  const useShift = Number.isInteger(shift);
  const mask = sizeB - 1;
  const nMoves = moves.length;
  while (head < tail) {
    const levelEnd = tail;
    depth++;
    for (; head < levelEnd; head++) {
      const state = queue[head];
      const a = useShift ? (state >> shift) : ((state / sizeB) | 0);
      const b = useShift ? (state & mask) : (state % sizeB);
      const baseA = a * 18, baseB = b * 18;
      for (let k = 0; k < nMoves; k++) {
        const m = moves[k];
        const idx = moveA[baseA + m] * sizeB + moveB[baseB + m];
        if (table[idx] === -1) { table[idx] = depth; queue[tail++] = idx; }
      }
    }
  }
  return table;
}

function buildPruningTables(): void {
  const ALL18 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
  const P2 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
  TWIST_SLICE_PRUN = buildPruning(TWIST_MOVE, 2187, SLICE_MOVE, 495, ALL18);
  FLIP_SLICE_PRUN = buildPruning(FLIP_MOVE, 2048, SLICE_MOVE, 495, ALL18);
  TWIST_FLIP_PRUN = buildPruning(TWIST_MOVE, 2187, FLIP_MOVE, 2048, ALL18);
  CPERM_SLICE_PRUN = buildPruning(CPERM_MOVE, 40320, SPERM_MOVE, 24, P2);
  UEPERM_SLICE_PRUN = buildPruning(UEPERM_MOVE, 40320, SPERM_MOVE, 24, P2);
  buildSearchKernel();
}

// Generated by build-wasm.mjs from our own phase-1 DFS. Tables and paths
// are copied into private linear memory; JS handles the much rarer G1 leaves.
const USE_WASM = true;
const PHASE1_WASM = 'AGFzbQEAAAABDwJgAX8AYAZ/f39/f38BfwIaAgNlbnYEbGVhZgAAA2VudgZtZW1vcnkCAGcDAgEBBwcBA2RmcwABCpwEAZkEAQ1/QQxBAEEEbGooAAAEQEEBDwtBAEEAQQRsaigAAEEBaiEGQQBBAEEEbGogBjYAACAGQQRBAEEEbGooAABLBEBBAg8LIAZBCEEAQQRsaigAAEsEQEEDDwsgAyAERgRAIAAgAXIgAnJBAEYEQCADEAALQQxBAEEEbGooAAAPCyAEIANrQQFrIQcgAEESbCEIIAFBEmwhCSACQRJsIQogB0EARgRAQfLemwMgBUETbGohCwVB7d2bAyAFQRNsaiELC0EAIAtqLQAAIQxBACENAkADQCANIAxGBEAMAgtBACALQQFqIA1qai0AACEOIA1BAWohDQJAIAdBAEYEQEGAAiAIIA5qQQJsai8AAEEARgRAQYypCSAKIA5qQQJsai8AAEEARgRAQYzpBCAJIA5qQQJsai8AAEEARgRAQcAAIANBBGxqIA42AAAgBBAAQQxBAEEEbGooAAAEQEEBDwsLCwsFQYACIAggDmpBAmxqLwAAIQ9BjKkJIAogDmpBAmxqLwAAIRBBqLQKIA9B7wNsIBBqai0AACAHSwRADAILQYzpBCAJIA5qQQJsai8AACERQe29zAAgEUHvA2wgEGpqLQAAIAdLBEAMAgtB7a2KASAPQYAQbCARamotAAAgB0sEQAwCC0HAACADQQRsaiAONgAAIA8gESAQIANBAWogBCAOQQNuEAEhEiASBEAgEg8LCwsMAAsLQQAL';
let KERNEL_CONTROL: Int32Array;
let KERNEL_PATH: Int32Array;
let KERNEL_DFS: (tw: number, fl: number, sl: number, depth: number, target: number, prev: number) => number;
let KERNEL_VISIT: (depth: number) => void;
function buildSearchKernel(): void {
  if (!USE_WASM) return;
  const memory = new WebAssembly.Memory({initial:103, maximum:103});
  const bytes = new Uint8Array(memory.buffer);
  for (const [table, offset] of [[TWIST_MOVE,256],[FLIP_MOVE,78988],[SLICE_MOVE,152716],[TWIST_SLICE_PRUN,170536],[FLIP_SLICE_PRUN,1253101],[TWIST_FLIP_PRUN,2266861]] as const) {
    bytes.set(new Uint8Array(table.buffer, table.byteOffset, table.byteLength), offset);
  }
  for (let i = 0; i < 7; i++) {
    bytes[6745837 + i*19] = MOVES_BY_PREV[i].length;
    bytes.set(MOVES_BY_PREV[i], 6745838 + i*19);
    bytes[6745970 + i*19] = NON_G1_BY_PREV[i].length;
    bytes.set(NON_G1_BY_PREV[i], 6745971 + i*19);
  }
  KERNEL_CONTROL = new Int32Array(memory.buffer,0,4);
  KERNEL_PATH = new Int32Array(memory.buffer,64,16);
  const module = new WebAssembly.Module(Buffer.from(PHASE1_WASM,'base64'));
  const instance = new WebAssembly.Instance(module, {env:{memory,leaf:(depth: number)=>KERNEL_VISIT(depth)}});
  KERNEL_DFS = instance.exports.dfs as typeof KERNEL_DFS;
}

// Lower bounds on the remaining phase-1 / phase-2 depth from a coordinate set.
// phase1Bound short-circuits: when a table value already exceeds `limit` it is
// returned at once (the caller only tests `> rem`), so the 4.5 MB
// TWIST_FLIP_PRUN is read only when the two small tables cannot prune.
// Called without a limit (limit=100, above any real distance) it returns the
// true max, as before.
function phase1Bound(twist: number, flip: number, slice: number, limit = 100): number {
  const a = TWIST_SLICE_PRUN[twist * 495 + slice];
  if (a > limit) return a;
  const b = FLIP_SLICE_PRUN[flip * 495 + slice];
  if (b > limit) return b;
  const c = TWIST_FLIP_PRUN[twist * 2048 + flip];
  if (c > limit) return c;
  const x = a < 0 ? 0 : a, y = b < 0 ? 0 : b, z = c < 0 ? 0 : c;
  return x > y ? (x > z ? x : z) : (y > z ? y : z);
}
function phase2Bound(cperm: number, ueperm: number, sperm: number): number {
  const a = CPERM_SLICE_PRUN[cperm * 24 + sperm];
  const b = UEPERM_SLICE_PRUN[ueperm * 24 + sperm];
  const x = a < 0 ? 0 : a, y = b < 0 ? 0 : b;
  return x > y ? x : y;
}

// ---------------------------------------------------------------- search
// Phase-2 moves only: U, U2, U', D, D2, D', R2, L2, F2, B2.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// Move-dedup: no two moves on the same face in a row (they would combine),
// and of two moves on opposite faces only the lower-face-first order is tried
// (the other order commutes to it). Any sequence can be put in this form
// without changing the cube it makes or its length, so nothing is lost.
function moveAllowed(m: number, prev: number): boolean {
  if (prev < 0) return true;
  const fm = (m / 3) | 0, fp = (prev / 3) | 0;
  if (fm === fp) return false;
  if ((fp === 3 && fm === 0) || (fp === 4 && fm === 1) || (fp === 5 && fm === 2)) return false;
  return true;
}

class BudgetExhausted extends Error {}
// Thrown when the current (d1, view) pair hits its anti-starvation quota.
// Caught at the pair's call site; the search moves on to the next view
// instead of aborting the whole loop (unlike BudgetExhausted).
class ViewQuotaExhausted extends Error {}

// Deterministic work limits (node counts, never wall time). Tuned so the whole
// set fits the 60 s wall with margin on a slower machine.
// v3: floor 14 (min par), d1 up to 13, no per-depth prefix cap (node budget
// is the only guard), 6 views share one per-cube node budget.
// Calibrated 2026-11-29 (v4): 5M nodes/cube. Stage 1's speedup (~2.1M
// nodes/s vs v3's ~1.3M/s) makes 5M affordable: ~27 s per 10 cubes locally
// (~54 s on a 2x-slower grading server, still inside the 60 s wall), and it
// scores practice 745,064 / fresh-A 830,105 / fresh-B 783,596 (all above v3's
// 727,974 / 809,354 / 778,009). 3M ties v3 on practice and fresh-B; 4M beats
// v3 but by less (fresh-A 819,223, fresh-B 780,340).
const NODE_BUDGET_PER_CUBE = 5000000;
const SANDWICH_NODE_BUDGET = 3000000;
const MAX_PREMOVES = 2;
// View order at d1>=12: false = identity-first (v4's order; lb1-descending
// was tried and reverted after it regressed t004 15->17 on the regression
// set). Flip to true only to re-test the lb1-descending variant.
const LB1_DESC_ORDER = false;
const ORDER_ASC = [0, 1, 2, 3, 4, 5];
const GUARANTEE_MAX_LEN = 23;
const IMPROVE_FLOOR = 14;
const PHASE1_MAX_DEPTH = 13;
// Hard cap on phase-2 depth in the main search. Early small d1 with a loose
// bestLen used to allow limit up to 15, letting one solvePhase2 burn hundreds
// of thousands of nodes. Total 17-18 solutions are covered by d1=9..13,
// d2=4..9, so 10 loses (almost) nothing. The emergency fallback raises the
// cap so it can still guarantee an answer.
const MAX_P2_DEPTH = 10;

// The 8 non-G1 moves (quarter turns of R/F/L/B): the only moves allowed as
// the last phase-1 step. A phase-1 prefix ending in a G1 move is redundant
// (the cube was already in G1 one move earlier, and the shorter prefix
// reaches the same total through phase 2).
const NON_G1_LAST = [3, 5, 6, 8, 12, 14, 15, 17];

// Precomputed allowed-move lists, indexed by previous face (0..5) or 6 = none.
// Avoids the moveAllowed division/comparison on every child node.
// MOVES_BY_PREV[f]: all 18 moves allowed after face f.
// NON_G1_BY_PREV[f]: the 8 non-G1 moves allowed after face f (last phase-1 step).
const MOVE_FACE = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5];
// Uint8Array (not number[][]): the hot loops iterate them by index, and a
// typed array avoids the for-of iterator and bounds-check overhead.
const MOVES_BY_PREV: Uint8Array[] = [];
const NON_G1_BY_PREV: Uint8Array[] = [];
const P2_BY_PREV: Uint8Array[] = [];
for (let pf = 0; pf <= 6; pf++) {
  const prev = pf === 6 ? -1 : pf * 3;
  const all: number[] = [];
  const ng: number[] = [];
  const p2: number[] = [];
  for (let m = 0; m < 18; m++) if (moveAllowed(m, prev)) all.push(m);
  for (const m of NON_G1_LAST) if (moveAllowed(m, prev)) ng.push(m);
  for (const m of P2_MOVES) if (moveAllowed(m, prev)) p2.push(m);
  MOVES_BY_PREV[pf] = Uint8Array.from(all);
  NON_G1_BY_PREV[pf] = Uint8Array.from(ng);
  P2_BY_PREV[pf] = Uint8Array.from(p2);
}

// ---------------------------------------------------------------- leaf coordinates
// Zero-allocation leaf computation. At a phase-1 leaf the solver needs the
// G1 coordinates (cp, ue, sp) of the view cube after the phase-1 prefix.
// The old code cloned the view cubie and applied the prefix with applyMove
// (4 array allocations per quarter turn, ~5 us per leaf, ~19% of solve time;
// measured: ~96k leaves/cube, dfs2 nodes negligible). Instead, the leaf
// applies the prefix to scratch permutation arrays with perm-only 4-cycle
// rotations (no orientation work, no allocation), then takes Lehmer codes.
//
// Why not track (cp, ue) incrementally through dfs1 (Neon's sketch)?
// CPERM_MOVE is a valid coordinate update, but UEPERM_MOVE is NOT: the
// U/D-edge relative order is not a function of (ue, move) outside G1 —
// e.g. ep=[0..7,8..11] and ep=[8..11,0..7] both have ue=0, but after a U
// move they give ue=15120 and ue=0 (verified in /tmp/exp/ue-counter.mjs).
// So ue cannot be tracked by table; the exact leaf computation below is
// both correct and cheaper (zero per-node cost).
// The 4-cycle of cubies moved by one quarter turn of face f, ordered so a
// forward rotation sends [a,b,c,d] to [d,a,b,c] (newX[a]=oldX[d], ...).
function buildCycle(B: number[][], n: number): number[][] {
  const cycles: number[][] = [];
  for (let f = 0; f < 6; f++) {
    const p = B[f];
    let a = -1;
    for (let i = 0; i < n; i++) if (p[i] !== i) { a = i; break; }
    const d = p[a];
    let b = -1, c = -1;
    for (let i = 0; i < n; i++) if (p[i] === a) b = i;
    for (let i = 0; i < n; i++) if (p[i] === b) c = i;
    cycles.push([a, b, c, d]);
  }
  return cycles;
}
const CORNER_CYCLE = buildCycle(B_CP, 8);
const EDGE_CYCLE = buildCycle(B_EP, 12);
// Rotate the 4-cycle `cy` of array X by `times` quarter turns (1 = the face
// turn itself, 2 = half, 3 = counter-quarter).
function rotateCycle(X: number[], cy: number[], times: number): void {
  const a = cy[0], b = cy[1], c = cy[2], d = cy[3];
  if (times === 1) {
    const t = X[d]; X[d] = X[c]; X[c] = X[b]; X[b] = X[a]; X[a] = t;
  } else if (times === 2) {
    const t = X[a]; X[a] = X[c]; X[c] = t;
    const u = X[b]; X[b] = X[d]; X[d] = u;
  } else {
    const t = X[a]; X[a] = X[b]; X[b] = X[c]; X[c] = X[d]; X[d] = t;
  }
}
// Scratch permutation arrays for the leaf computation (single-threaded).
const LEAF_CP = new Array<number>(8);
const LEAF_EP = new Array<number>(12);
// (cp, ue, sp) of `cubie` after `path[0..d1)`, computed without allocation.
function leafCoords(cubie: Cubie, path: number[], d1: number): [number, number, number] {
  for (let i = 0; i < 8; i++) LEAF_CP[i] = cubie.cp[i];
  for (let i = 0; i < 12; i++) LEAF_EP[i] = cubie.ep[i];
  for (let i = 0; i < d1; i++) {
    const m = path[i];
    const face = (m / 3) | 0;
    const times = (m % 3) + 1;
    rotateCycle(LEAF_CP, CORNER_CYCLE[face], times);
    rotateCycle(LEAF_EP, EDGE_CYCLE[face], times);
  }
  // This is a G1 leaf, so U/D edges occupy exactly the first eight slots.
  // Rank them directly instead of allocating a filtered edge permutation.
  const a = LEAF_EP[8] - 8, b = LEAF_EP[9], c = LEAF_EP[10], d = LEAF_EP[11];
  const sp = a * 6 + ((b > c ? 1 : 0) + (b > d ? 1 : 0)) * 2 + (c > d ? 1 : 0);
  return [permCode(LEAF_CP, 8), permCode(LEAF_EP, 8), sp];
}

interface View {
  cubie: Cubie;
  mapBack: (m: number[]) => number[];
  tw0: number; fl0: number; sl0: number; lb1: number;
}

// A per-cube solver. The search state (best solution, node count) lives in
// the instance, so solveCube can retry with a fresh budget if the first run
// is cut off before any solution is found. Each run() restarts the (d1, view)
// loop from the beginning, but with the bestLen found so far (tighter pruning
// makes the re-traversal cheap) and the extra budget funding genuinely new
// exploration. All budgets are node counts, never wall time, so the result is
// deterministic.
class CubeSolver {
  private initial: Cubie;
  private views: View[];
  private minLb: number;
  private nodes = 0;
  private nodeLimit = 0;
  private viewLimit = Infinity;
  private p2Cap = MAX_P2_DEPTH;
  private best: number[] | null = null;
  private bestLen = GUARANTEE_MAX_LEN + 1;
  private stopAll = false;
  private p1path: number[];
  private p2path: number[];
  private curView: View;
  private preCost = 0;
  // Resumable cursor: cursor[d1][vi] = number of root moves of the (d1, view)
  // pair already completely searched (-1 = pair not started yet, rootCount =
  // pair complete). Lets a later run() resume Pass 1's work instead of
  // re-traversing it; only the single partial root subtree at the cutoff is
  // re-searched (under a tighter bestLen). Index d1 = 0..PHASE1_MAX_DEPTH.
  private cursor: number[][];
  private viewOrderDesc: number[];

  constructor(initial: Cubie) {
    this.initial = initial;
    const tw0 = twistOf(initial.co), fl0 = flipOf(initial.eo), sl0 = sliceOf(initial.ep);
    const inv = inverseCubie(initial);
    const phi1 = phiCubie(initial);
    const phi1inv = phiCubie(inv);
    const phi2 = phiCubie(phi1);
    const phi2inv = phiCubie(phi1inv);
    this.views = [
      { cubie: initial, mapBack: (m) => m, tw0: 0, fl0: 0, sl0: 0, lb1: 0 },
      { cubie: inv, mapBack: invertMoves, tw0: 0, fl0: 0, sl0: 0, lb1: 0 },
      { cubie: phi1, mapBack: (m) => mapFaces(m, SINV_FACE), tw0: 0, fl0: 0, sl0: 0, lb1: 0 },
      { cubie: phi1inv, mapBack: (m) => invertMoves(mapFaces(m, SINV_FACE)), tw0: 0, fl0: 0, sl0: 0, lb1: 0 },
      { cubie: phi2, mapBack: (m) => mapFaces(m, S_FACE), tw0: 0, fl0: 0, sl0: 0, lb1: 0 },
      { cubie: phi2inv, mapBack: (m) => invertMoves(mapFaces(m, S_FACE)), tw0: 0, fl0: 0, sl0: 0, lb1: 0 },
    ];
    for (const v of this.views) {
      v.tw0 = twistOf(v.cubie.co);
      v.fl0 = flipOf(v.cubie.eo);
      v.sl0 = sliceOf(v.cubie.ep);
      v.lb1 = phase1Bound(v.tw0, v.fl0, v.sl0);
    }
    this.minLb = Math.min(...this.views.map((v) => v.lb1));
    this.cursor = [];
    for (let d1 = 0; d1 <= PHASE1_MAX_DEPTH; d1++) this.cursor.push([-1, -1, -1, -1, -1, -1]);
    this.viewOrderDesc = [0, 1, 2, 3, 4, 5].sort((a, b) => this.views[b].lb1 - this.views[a].lb1);
    this.p1path = new Array<number>(PHASE1_MAX_DEPTH);
    this.p2path = new Array<number>(30);
    this.curView = this.views[0];
    // Solved cube: nothing to search.
    if (tw0 === 0 && fl0 === 0 && sl0 === 0 &&
        cornerPermOf(initial.cp) === 0 && udEdgePermOf(initial.ep) === 0 && slicePermOf(initial.ep) === 0) {
      this.best = [];
      this.bestLen = 0;
      this.stopAll = true;
    }
  }

  get bestMoves(): number[] { return this.best ?? []; }
  get bestLength(): number { return this.bestLen; }
  get nodesUsed(): number { return this.nodes; }
  get isDone(): boolean { return this.stopAll; }

  // Phase-2 depth-first search for a solution of exactly `target` moves.
  // prevFace is the previous move's face (0..5) or 6 = none.
  private dfs2(cp: number, ue: number, sp: number, depth: number, target: number, prevFace: number): boolean {
    if (++this.nodes > this.nodeLimit) throw new BudgetExhausted();
    if (this.nodes > this.viewLimit) throw new ViewQuotaExhausted();
    if (depth === target) return cp === 0 && ue === 0 && sp === 0;
    const cp18 = cp * 18, ue18 = ue * 18, sp18 = sp * 18;
    const rem = target - depth - 1;
    const moves = P2_BY_PREV[prevFace];
    for (let k = 0, len = moves.length; k < len; k++) {
      const m = moves[k];
      const nc = CPERM_MOVE[cp18 + m];
      const nu = UEPERM_MOVE[ue18 + m];
      const ns = SPERM_MOVE[sp18 + m];
      if (phase2Bound(nc, nu, ns) > rem) continue;
      this.p2path[depth] = m;
      if (this.dfs2(nc, nu, ns, depth + 1, target, MOVE_FACE[m])) return true;
    }
    return false;
  }

  // Shortest phase-2 completion for this G1 state, up to `limit` moves.
  // `prevFace` is the last phase-1 move's face, so phase 2 never repeats it.
  private solvePhase2(cp: number, ue: number, sp: number, limit: number, prevFace: number): number[] | null {
    const lb = phase2Bound(cp, ue, sp);
    for (let d = lb; d <= limit; d++) {
      if (this.dfs2(cp, ue, sp, 0, d, prevFace)) return this.p2path.slice(0, d);
    }
    return null;
  }

  // Called for each phase-1 prefix that reaches G1. The G1 coordinates come
  // from leafCoords (zero-allocation; see above). No path is copied unless a
  // solution improves best.
  private onPhase1Solution(d1: number): void {
    // MAX_P2_DEPTH caps the phase-2 depth in the main search (see above).
    // The emergency fallback raises p2Cap so it can still guarantee an answer.
    const limit = Math.min(this.bestLen - 1 - d1 - this.preCost, this.p2Cap);
    if (limit < 0) return;
    const [cp, ue, sp] = leafCoords(this.curView.cubie, this.p1path, d1);
    const prevFace = d1 > 0 ? MOVE_FACE[this.p1path[d1 - 1]] : 6;
    const p2 = this.solvePhase2(cp, ue, sp, limit, prevFace);
    if (!p2) return;
    const mapped = this.curView.mapBack(this.p1path.slice(0, d1).concat(p2));
    const cand = this.preCost > 0 ? compactMoves(mapped) : mapped;
    if (cand.length >= this.bestLen) return;
    // Safety: a mapped-back solution must solve the original cube. If a view
    // mapping were ever wrong, discard the candidate rather than emit a bad
    // solution (the fallback below still guarantees an answer).
    const check = cloneCubie(this.initial);
    applyMoves(check, cand);
    if (!isSolvedCubie(check)) {
      console.error('solver: view solution does not solve the original cube; discarding');
      return;
    }
    this.best = cand;
    this.bestLen = cand.length;
    if (this.bestLen <= IMPROVE_FLOOR) this.stopAll = true;
  }

  // Enumerates phase-1 prefixes of exactly `target` moves that reach G1 for
  // the current view. (tw, fl, sl) are maintained incrementally by table
  // lookup; nothing is allocated. prevFace is the previous move's face
  // (0..5) or 6 = none.
  private dfs1(tw: number, fl: number, sl: number, depth: number, target: number, prevFace: number): void {
    if (!USE_WASM) return this.dfs1Reference(tw, fl, sl, depth, target, prevFace);
    const control = KERNEL_CONTROL, path = KERNEL_PATH;
    for (let i = 0; i < depth; i++) path[i] = this.p1path[i];
    control[0] = this.nodes; control[1] = this.nodeLimit;
    control[2] = Number.isFinite(this.viewLimit) ? this.viewLimit : 2147483647;
    control[3] = this.stopAll ? 1 : 0;
    KERNEL_VISIT = (d1: number) => {
      for (let i = 0; i < d1; i++) this.p1path[i] = path[i];
      this.nodes = control[0];
      try { this.onPhase1Solution(d1); }
      finally { control[0] = this.nodes; control[3] = this.stopAll ? 1 : 0; }
    };
    let result = 0;
    try { result = KERNEL_DFS(tw, fl, sl, depth, target, prevFace); }
    finally { this.nodes = control[0]; }
    if (result === 2) throw new BudgetExhausted();
    if (result === 3) throw new ViewQuotaExhausted();
  }

  private dfs1Reference(tw: number, fl: number, sl: number, depth: number, target: number, prevFace: number): void {
    if (this.stopAll) return;
    if (++this.nodes > this.nodeLimit) throw new BudgetExhausted();
    if (this.nodes > this.viewLimit) throw new ViewQuotaExhausted();
    if (depth === target) {
      if (tw === 0 && fl === 0 && sl === 0) {
        this.onPhase1Solution(depth);
      }
      return;
    }
    const rem = target - depth - 1;
    const tw18 = tw * 18, fl18 = fl * 18, sl18 = sl * 18;
    if (rem === 0) {
      // Last step: only the 8 non-G1 moves, and the child must be exactly in
      // G1 — compare coordinates to 0 instead of reading pruning tables.
      const last = NON_G1_BY_PREV[prevFace];
      for (let k = 0, len = last.length; k < len; k++) {
        const m = last[k];
        if (this.stopAll) return;
        if (TWIST_MOVE[tw18 + m] !== 0) continue;
        if (SLICE_MOVE[sl18 + m] !== 0) continue;
        if (FLIP_MOVE[fl18 + m] !== 0) continue;
        this.p1path[depth] = m;
        this.onPhase1Solution(target);
      }
      return;
    }
    // Inlined phase1Bound, lazy flip: the twist/slice table is checked first
    // (it prunes most children), the flip move table is read only for
    // survivors, and the 4.5 MB TWIST_FLIP_PRUN only when the two small
    // tables cannot prune. Equivalent to phase1Bound(nt, nf, ns, rem) > rem:
    // a table value of -1 (unreachable) never exceeds rem >= 0.
    const moves = MOVES_BY_PREV[prevFace];
    for (let k = 0, len = moves.length; k < len; k++) {
      const m = moves[k];
      if (this.stopAll) return;
      const nt = TWIST_MOVE[tw18 + m];
      const ns = SLICE_MOVE[sl18 + m];
      if (TWIST_SLICE_PRUN[nt * 495 + ns] > rem) continue;
      const nf = FLIP_MOVE[fl18 + m];
      if (FLIP_SLICE_PRUN[nf * 495 + ns] > rem) continue;
      if (TWIST_FLIP_PRUN[nt * 2048 + nf] > rem) continue;
      this.p1path[depth] = m;
      this.dfs1Reference(nt, nf, ns, depth + 1, target, MOVE_FACE[m]);
    }
  }

  // Number of root (first) moves for a phase-1 prefix of length d1.
  // d1==0 is a single pseudo-root (empty prefix); d1==1 uses only the 8
  // non-G1 moves; longer prefixes use all 18.
  private rootCount(d1: number): number {
    return d1 === 0 ? 1 : d1 === 1 ? NON_G1_BY_PREV[6].length : MOVES_BY_PREV[6].length;
  }

  // Search the (d1, view vi) pair, resuming from cursor[d1][vi].
  // Counts the root node once, the first time the pair is started
  // (cursor -1, as dfs1 at depth 0 did). Advances the cursor past each
  // completed root move; on budget/quota exhaustion the cursor stays at the
  // incomplete root move, so a later run() resumes it (re-searching that
  // one root subtree from scratch — the only repeated work, bounded by one
  // root subtree and pruned harder by the tighter bestLen). Throws
  // BudgetExhausted/ViewQuotaExhausted exactly as dfs1 does.
  private searchPair(d1: number, vi: number): void {
    const v = this.views[vi];
    if (d1 === 0) {
      // Empty prefix: the view is already in G1 (lb1==0); solve phase 2.
      if (this.cursor[0][vi] === -1) {
        if (this.stopAll) return;
        if (++this.nodes > this.nodeLimit) throw new BudgetExhausted();
        if (this.nodes > this.viewLimit) throw new ViewQuotaExhausted();
        this.cursor[0][vi] = 0;
      }
      this.curView = v;
      this.onPhase1Solution(0);
      this.cursor[0][vi] = 1;
      return;
    }
    if (this.cursor[d1][vi] === -1) {
      if (this.stopAll) return;
      if (++this.nodes > this.nodeLimit) throw new BudgetExhausted();
      if (this.nodes > this.viewLimit) throw new ViewQuotaExhausted();
      this.cursor[d1][vi] = 0;
    }
    this.curView = v;
    const roots = d1 === 1 ? NON_G1_BY_PREV[6] : MOVES_BY_PREV[6];
    const rem = d1 - 1;
    const tw18 = v.tw0 * 18, fl18 = v.fl0 * 18, sl18 = v.sl0 * 18;
    for (let ri = this.cursor[d1][vi]; ri < roots.length; ri++) {
      if (this.stopAll) return;
      const m = roots[ri];
      if (d1 === 1) {
        if (TWIST_MOVE[tw18 + m] !== 0 || SLICE_MOVE[sl18 + m] !== 0 || FLIP_MOVE[fl18 + m] !== 0) {
          this.cursor[d1][vi] = ri + 1;
          continue;
        }
        this.p1path[0] = m;
        this.onPhase1Solution(1);
        this.cursor[d1][vi] = ri + 1;
        continue;
      }
      const nt = TWIST_MOVE[tw18 + m];
      const ns = SLICE_MOVE[sl18 + m];
      if (TWIST_SLICE_PRUN[nt * 495 + ns] > rem) { this.cursor[d1][vi] = ri + 1; continue; }
      const nf = FLIP_MOVE[fl18 + m];
      if (FLIP_SLICE_PRUN[nf * 495 + ns] > rem) { this.cursor[d1][vi] = ri + 1; continue; }
      if (TWIST_FLIP_PRUN[nt * 2048 + nf] > rem) { this.cursor[d1][vi] = ri + 1; continue; }
      this.p1path[0] = m;
      this.dfs1(nt, nf, ns, 1, d1, MOVE_FACE[m]);
      this.cursor[d1][vi] = ri + 1;
    }
  }

  // Run the search until the absolute node count `nodeLimit` is reached, or
  // the (d1, view) loop completes, or a <=14-move solution stops it early.
  // Resumable: each call continues from the cursor left by the previous
  // call (completed (d1, view) pairs are skipped, a partial pair resumes
  // at its next root move), so a later call's budget funds genuinely new
  // exploration. Deterministic: everything depends only on node counts and
  // the fixed loop order.
  run(nodeLimit: number): void {
    if (this.stopAll) return;
    this.nodeLimit = nodeLimit;
    // Single pass: d1 ascending, views identity-first, bestLen tightened in
    // place. Each (d1, view) pair runs in its own try/catch and resumes from
    // its cursor. At d1>=12 each view gets a geometric node quota (at most
    // half the remaining budget); the last view at the maximum depth gets no
    // quota, so the leftover budget is used, not wasted. (Round-robin chunk
    // quota was tried and REVERTED: on the 60-cube regression it regressed
    // t004 15->17 and t009 15->19, net -7,595 — spreading the d1=13 budget
    // in 300k slices starves the views that hold the good solutions.)
    const order = LB1_DESC_ORDER ? this.viewOrderDesc : ORDER_ASC;
    outer: for (let d1 = this.minLb; d1 <= PHASE1_MAX_DEPTH; d1++) {
      if (d1 >= this.bestLen || this.stopAll) break;
      for (let oi = 0; oi < order.length; oi++) {
        if (this.stopAll) break;
        const vi = order[oi];
        const v = this.views[vi];
        if (d1 < v.lb1 || d1 >= this.bestLen) continue;
        if (this.cursor[d1][vi] >= this.rootCount(d1)) continue;
        this.curView = v;
        this.viewLimit = Infinity;
        if (d1 >= 12 && !(d1 === PHASE1_MAX_DEPTH && oi === order.length - 1)) {
          // Anti-starvation quota (geometric): each view may spend at most
          // half the remaining cube budget. The first view can still search
          // deep, but it cannot eat the whole budget before the other views
          // run at d1=12/13.
          const quota = Math.floor((this.nodeLimit - this.nodes) / 2);
          this.viewLimit = this.nodes + Math.max(quota, 0);
        }
        try {
          this.searchPair(d1, vi);
        } catch (e) {
          if (e instanceof ViewQuotaExhausted) {
            continue;
          }
          if (e instanceof BudgetExhausted) {
            break outer;
          }
          throw e;
        }
      }
    }
    this.viewLimit = Infinity;
  }

  // P C A B = identity implies C A B P = identity. P is applied on the
  // LEFT of a view cube, then moved to the end of its mapped-back answer.
  // P begins with a non-G1 move; an initial G1 move could be absorbed by B.
  // A second premove may be any canonical continuation. Enumerate by the
  // combined length |P|+|A|, rather than favoring long prefixes on one side.
  runSandwich(extraNodes: number): void {
    if (this.stopAll) return;
    const variants: (View & {cost: number})[] = [];
    for (const view of this.views) {
      for (const m of NON_G1_LAST) {
        const pre = solvedCubie();
        applyMove(pre, m);
        const append = (p: Cubie, moves: number[]) => {
          const cubie = multiplyCubie(p, view.cubie);
          const tw0 = twistOf(cubie.co), fl0 = flipOf(cubie.eo), sl0 = sliceOf(cubie.ep);
          variants.push({ cubie, tw0, fl0, sl0, cost:moves.length, lb1: phase1Bound(tw0, fl0, sl0), mapBack: (path) => view.mapBack(path.concat(moves)) });
        };
        append(pre, [m]);
        if (MAX_PREMOVES >= 2) for (let n = 0; n < 18; n++) {
          if (!moveAllowed(n, m)) continue;
          const pre2 = cloneCubie(pre); applyMove(pre2, n);
          append(pre2, [m, n]);
        }
      }
    }
    this.nodeLimit = this.nodes + extraNodes;
    outer: for (let total = Math.min(...variants.map(v => v.lb1 + v.cost)); total <= 14; total++) {
      for (let vi = 0; vi < variants.length; vi++) {
        if (this.stopAll) break outer;
        const v = variants[vi];
        const d1 = total - v.cost;
        if (v.lb1 > d1 || total >= this.bestLen) continue;
        this.curView = v;
        this.preCost = v.cost;
        this.viewLimit = total < 12 ? Infinity : this.nodes + Math.max(0, Math.floor((this.nodeLimit - this.nodes) / Math.max(2, variants.length - vi)));
        if (total === 14 && vi === variants.length - 1) this.viewLimit = Infinity;
        try { this.dfs1(v.tw0, v.fl0, v.sl0, 0, d1, 6); }
        catch (e) {
          if (e instanceof ViewQuotaExhausted) continue;
          if (e instanceof BudgetExhausted) break outer;
          throw e;
        }
      }
    }
    this.preCost = 0;
    this.viewLimit = Infinity;
  }

  // Emergency fallback: identity view, d1<=12, with bestLen relaxed to 30
  // and the phase-2 depth cap lifted to find a completion. It has a fresh
  // deterministic work budget. This is a SEPARATE method from run(): it runs only
  // after solveCube confirms no solution was found, with a FRESH budget, and
  // never mutates the main search state (v4's bug: the fallback inside
  // run() set bestLen=30/p2Cap=18 under an exhausted nodeLimit, then the
  // solveCube retry ran the main search with those polluted values).
  runEmergency(extraNodes: number): void {
    if (this.best) return;
    this.nodeLimit = this.nodes + extraNodes;
    this.bestLen = 30;
    this.p2Cap = 18;
    this.viewLimit = Infinity;
    const v = this.views[0];
    this.curView = v;
    try {
      for (let d1 = v.lb1; d1 <= 12; d1++) {
        if (this.best) break;
        this.dfs1(v.tw0, v.fl0, v.sl0, 0, d1, 6);
      }
    } catch (e) {
      if (!(e instanceof BudgetExhausted)) throw e;
    }
    this.viewLimit = Infinity;
  }
}

// Single-cube entry. Keep all of v5's standard search, then add two-sided
// improvements. If no answer was found, resume and then try the deeper G1
// fallback. No work allocation or stopping decision depends on elapsed time.
function solveCube(initial: Cubie): number[] {
  const solver = new CubeSolver(initial);
  solver.run(NODE_BUDGET_PER_CUBE);
  solver.runSandwich(SANDWICH_NODE_BUDGET);
  if (solver.bestMoves.length === 0 && solver.bestLength > 0 && !solver.isDone) {
    solver.run(solver.nodesUsed + NODE_BUDGET_PER_CUBE);
  }
  if (solver.bestMoves.length === 0 && solver.bestLength > 0 && !solver.isDone) {
    solver.runEmergency(NODE_BUDGET_PER_CUBE);
  }
  return solver.bestMoves;
}

// ---------------------------------------------------------------- entry point
// Dropped levers (kept as a record so nobody re-tries them blind):
// - RESTART-style cross-cube two-stage budget (v4 Stage 2): restarting Pass 2
//   from d1=minLb wastes the Pass 2 budget re-traversing Pass 1's search, so
//   it gave no improvement (75% Pass 1 tied v3 exactly; 40% Pass 1 regressed
//   practice by 2,493).
// - CURSOR-RESUMABLE two-stage budget (v5 Item 1, with floor+bonus): the
//   resume mechanism itself works (equivalence check: resume-to-5M ==
//   continuous-5M on all tested cubes), but the ALLOCATION does not beat
//   uniform 5M. Pass-1 bestLen does not predict improvability: i003 looks
//   like an 18-cube but needs ~5M to find its 16, while i004 at 20 never
//   improves even with 8M. Plain weighted Pass 2 scored practice 737,740
//   (-7,324); floor+bonus tied practice (745,064) but regressed fresh-A
//   821,153 vs 830,103 (-8,950) because 17-cubes (t004, t029) fell below
//   the >=18 floor yet needed 5M to reach their 15. The uniform 5M/cube
//   allocation is already near-optimal: most cubes need ~5M to reach their
//   best, and the few that do not stop early on their own (<=14 sets
//   stopAll). Reverted to the uniform solve.
// - Stage 3 three-axis cross-pruning (round-2 version, compared against
//   `rem`): invalid. The other axes' UD-coordinate phase1Bound bounds
//   reaching G1(UD), but the mapped prefix must reach phi(G1) (a different
//   subgroup), so it prunes valid solutions. Regression on 60 cubes: avg
//   20.77 moves (v3: 17.17), many fallback solutions. (Round 3 re-proved it
//   with the comparison against `totalRem` instead — see Item 3, untested.)
// main() is the plain per-cube solve.
function main(): void {
  buildMoveTables();
  buildPruningTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name).sort();
  for (const id of ids) {
    const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = fromFacelets(facelets);
    if (!cube) throw new Error('Invalid cube facelets for ' + id);
    const moves = solveCube(cube);
    const check = cloneCubie(cube);
    applyMoves(check, moves);
    if (!isSolvedCubie(check)) throw new Error('No verified solution for ' + id);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  }
}

main();
