// Rubik's Cube solver for make.fun's "Build the best Rubik's Cube solver, 29 November 2026".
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

// ---------------------------------------------------------------- coordinates
// Phase-1 coordinates: twist (corner orientation, 3^7 = 2187), flip (edge
// orientation, 2^11 = 2048), slice (positions of the 4 middle-slice edges
// FR, FL, BL, BR among the 12 edge slots, C(12,4) = 495).
// Phase-2 coordinates (inside G1): cornerPerm (8! = 40320), udEdgePerm (the 8
// U/D edges, 8! = 40320), slicePerm (the 4 middle edges among themselves,
// 4! = 24).
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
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
  let code = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (arr[j] < arr[i]) smaller++;
    code += smaller * FACT[n - 1 - i];
  }
  return code;
}
function permOfCode(code: number, n: number, out: number[]): void {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (code / f) | 0;
    out[i] = avail.splice(q, 1)[0];
    code -= q * f;
  }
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
function turnCorners(cp: number[], co: number[], face: number, times: number): void {
  const p = B_CP[face], o = B_CO[face];
  for (let k = 0; k < times; k++) {
    const ocp = cp.slice(), oco = co.slice();
    for (let to = 0; to < 8; to++) { const from = p[to]; cp[to] = ocp[from]; co[to] = (oco[from] + o[to]) % 3; }
  }
}
function turnEdges(ep: number[], eo: number[], face: number, times: number): void {
  const p = B_EP[face], o = B_EO[face];
  for (let k = 0; k < times; k++) {
    const oep = ep.slice(), oeo = eo.slice();
    for (let to = 0; to < 12; to++) { const from = p[to]; ep[to] = oep[from]; eo[to] = (oeo[from] + o[to]) % 2; }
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
  const perm = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let code = 0; code < 40320; code++) {
    for (let m = 0; m < 18; m++) {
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
  const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
  const sperm = [0, 1, 2, 3];
  const sperm2 = new Array<number>(4);
  for (let code = 0; code < 24; code++) {
    for (const m of P2_MOVES) {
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
  while (head < tail) {
    const levelEnd = tail;
    depth++;
    for (; head < levelEnd; head++) {
      const state = queue[head];
      const a = (state / sizeB) | 0;
      const b = state % sizeB;
      const baseA = a * 18, baseB = b * 18;
      for (const m of moves) {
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
  CPERM_SLICE_PRUN = buildPruning(CPERM_MOVE, 40320, SPERM_MOVE, 24, P2);
  UEPERM_SLICE_PRUN = buildPruning(UEPERM_MOVE, 40320, SPERM_MOVE, 24, P2);
}

// Lower bounds on the remaining phase-1 / phase-2 depth from a coordinate set.
function phase1Bound(twist: number, flip: number, slice: number): number {
  const a = TWIST_SLICE_PRUN[twist * 495 + slice];
  const b = FLIP_SLICE_PRUN[flip * 495 + slice];
  const x = a < 0 ? 0 : a, y = b < 0 ? 0 : b;
  return x > y ? x : y;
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

// Deterministic work limits (node counts, never wall time). Tuned so the whole
// set fits the 60 s wall with margin on a slower machine.
const NODE_BUDGET_PER_CUBE = 5000000;
const MAX_PHASE1_PER_DEPTH = 20000;
const GUARANTEE_MAX_LEN = 23;
const IMPROVE_FLOOR = 18;

function solveCube(initial: Cubie): number[] {
  const tw0 = twistOf(initial.co), fl0 = flipOf(initial.eo), sl0 = sliceOf(initial.ep);
  if (tw0 === 0 && fl0 === 0 && sl0 === 0 &&
      cornerPermOf(initial.cp) === 0 && udEdgePermOf(initial.ep) === 0 && slicePermOf(initial.ep) === 0) {
    return [];
  }
  let nodes = 0;
  let nodeLimit = NODE_BUDGET_PER_CUBE;
  let best: number[] | null = null;
  let bestLen = 99;
  const p1path = new Array<number>(13);
  const p2path = new Array<number>(24);
  let foundFull: number[] | null = null;
  let stopEnum = false;
  let p1Count = 0;

  // Phase-2 depth-first search for a solution of exactly `target` moves.
  function dfs2(cp: number, ue: number, sp: number, depth: number, target: number, prev: number): boolean {
    if (++nodes > nodeLimit) throw new BudgetExhausted();
    if (depth === target) return cp === 0 && ue === 0 && sp === 0;
    for (const m of P2_MOVES) {
      if (!moveAllowed(m, prev)) continue;
      const nc = CPERM_MOVE[cp * 18 + m];
      const nu = UEPERM_MOVE[ue * 18 + m];
      const ns = SPERM_MOVE[sp * 18 + m];
      if (phase2Bound(nc, nu, ns) > target - depth - 1) continue;
      p2path[depth] = m;
      if (dfs2(nc, nu, ns, depth + 1, target, m)) return true;
    }
    return false;
  }

  // Shortest phase-2 completion for this G1 state, up to `limit` moves.
  function solvePhase2(cp: number, ue: number, sp: number, limit: number): number[] | null {
    const lb = phase2Bound(cp, ue, sp);
    for (let d = lb; d <= limit; d++) {
      if (dfs2(cp, ue, sp, 0, d, -1)) return p2path.slice(0, d);
    }
    return null;
  }

  // Called for each phase-1 prefix found. Returns true to stop enumerating.
  function onPhase1Solution(prefix: number[], d1: number, maxLen: number): boolean {
    const g1 = cloneCubie(initial);
    applyMoves(g1, prefix);
    const cp = cornerPermOf(g1.cp), ue = udEdgePermOf(g1.ep), sp = slicePermOf(g1.ep);
    const p2 = solvePhase2(cp, ue, sp, maxLen - d1);
    if (p2) { foundFull = prefix.concat(p2); return true; }
    return false;
  }

  // Enumerates phase-1 prefixes of exactly `target` moves that reach G1.
  function dfs1(tw: number, fl: number, sl: number, depth: number, target: number, prev: number, maxLen: number): void {
    if (stopEnum) return;
    if (++nodes > nodeLimit) throw new BudgetExhausted();
    if (depth === target) {
      if (tw === 0 && fl === 0 && sl === 0) {
        p1Count++;
        if (onPhase1Solution(p1path.slice(0, depth), depth, maxLen)) { stopEnum = true; return; }
        if (p1Count >= MAX_PHASE1_PER_DEPTH) { stopEnum = true; return; }
      }
      return;
    }
    for (let m = 0; m < 18; m++) {
      if (stopEnum) return;
      if (!moveAllowed(m, prev)) continue;
      const nt = TWIST_MOVE[tw * 18 + m];
      const nf = FLIP_MOVE[fl * 18 + m];
      const ns = SLICE_MOVE[sl * 18 + m];
      if (phase1Bound(nt, nf, ns) > target - depth - 1) continue;
      p1path[depth] = m;
      dfs1(nt, nf, ns, depth + 1, target, m, maxLen);
    }
  }

  // Finds a full solution of total length at most maxLen, or null.
  function find(maxLen: number): number[] | null {
    foundFull = null;
    const lb1 = phase1Bound(tw0, fl0, sl0);
    const d1max = Math.min(12, maxLen);
    for (let d1 = lb1; d1 <= d1max; d1++) {
      p1Count = 0;
      stopEnum = false;
      dfs1(tw0, fl0, sl0, 0, d1, -1, maxLen);
      if (foundFull) return foundFull;
    }
    return null;
  }

  try {
    const g = find(GUARANTEE_MAX_LEN);
    if (g) { best = g; bestLen = g.length; }
    while (best && bestLen > IMPROVE_FLOOR) {
      const s = find(bestLen - 1);
      if (s) { best = s; bestLen = s.length; } else break;
    }
  } catch (e) {
    if (!(e instanceof BudgetExhausted)) throw e;
    // Budget spent: keep the best solution found so far.
  }
  if (!best) {
    // Emergency: the guarantee pass should always succeed, but never leave
    // an instance unanswered over a spent budget.
    try {
      nodeLimit = NODE_BUDGET_PER_CUBE * 4;
      const s = find(GUARANTEE_MAX_LEN + 1);
      if (s) best = s;
    } catch (e) {
      if (!(e instanceof BudgetExhausted)) throw e;
    }
  }
  return best ?? [];
}

// ---------------------------------------------------------------- entry point
function main(): void {
  buildMoveTables();
  buildPruningTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = fromFacelets(facelets);
    const moves = cube ? solveCube(cube) : [];
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  }
}

main();
