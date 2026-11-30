// Rubik's Cube solver for make.fun's "Build the best Rubik's Cube solver, 29 November 2026".
//
// v7.2: Exact D4h Symmetry-Reduced Phase-1 + FST-Filtered P=3..4 Two-Sided G1 (FlipSlice x Twist) + Corner PDB + Unified WASM.
//   (A) Exact Phase-1 Pruning Table (FST_PRUNE): 16-fold D4h symmetry reduction maps
//       2,048 * 495 = 1,013,760 FlipSlice coordinates to 64,430 equivalence classes.
//       Combined with 2,187 Twist values (140,908,410 states, 4-bit packed = 70.45 MB),
//       BFS depths 0..9 + >=10 yield exact Phase-1 distances on 97.3% of G/G1 (mean ~9.57
//       vs ~6.9 for pairwise tables), built in ~1.7s via JS queue (d=0..7) + WASM fstFwd(7..8).
//   (B) L3-Cache Pre-Filter + Corner PDB Pruning: dfs1 checks L3-resident TWIST_SLICE (1.08 MB),
//       FLIP_SLICE (1.01 MB), and DBL-fixed 2x2x2 Corner PDB (3.67 MB, 5040 * 729, mean 8.76)
//       before touching 70.45 MB DRAM FST_PRUNE, skipping FST lookup when rem >= 10.
//   (C) Unified inline WebAssembly kernel (3,766 bytes, 100% original) in a single 86.25 MB
//       linear memory (1,380 pages, peak RSS ~178 MiB << 512 MiB limit) running:
//       - In-WASM BFS for Phase-2 tables, L3 pre-filter tables, Corner PDB, and FST_PRUNE,
//       - Exact-Phase-1 + Corner-PDB dfs1 + in-WASM leafCoords + phase2Bound + dfs2,
//       - 4-bound single-phase Optimal IDA* (max(CornerPDB, FST_UD, FST_RL, FST_FB)) up to d<=13.
//
// Written from scratch from Herbert Kociemba's public Two-Phase Algorithm and Richard Korf's
// Corner Pattern Database (1997). Cube representation and six face turns are the kit's own
// definitions (program/generator/subject/cube.mjs).
//
// Determinism: every search limit is a NODE COUNT, never wall-clock time.
// No clock, no randomness, no network, no external dependencies.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube model
const FACES = 'URFDLB';
const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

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

interface Cubie { cp: number[]; co: number[]; ep: number[]; eo: number[]; }
const solvedCubie = (): Cubie => ({
  cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
});
const cloneCubie = (c: Cubie): Cubie => ({ cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() });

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
function phiCubie(c: Cubie): Cubie { return multiplyCubie(ROT_R0_INV, rotateCubie(c, CUBIE_ROT_S)); }
const S_FACE = [1, 2, 0, 4, 5, 3];
const SINV_FACE = [2, 0, 1, 5, 3, 4];
const S_MOVE = new Uint8Array(18);
const S2_MOVE = new Uint8Array(18);
for (let m = 0; m < 18; m++) {
  S_MOVE[m] = S_FACE[(m / 3) | 0] * 3 + (m % 3);
  S2_MOVE[m] = SINV_FACE[(m / 3) | 0] * 3 + (m % 3);
}
function mapFaces(moves: number[], fm: number[]): number[] {
  return moves.map((m) => fm[(m / 3) | 0] * 3 + (m % 3));
}
function invertMoves(moves: number[]): number[] {
  return moves.slice().reverse().map((m) => ((m / 3) | 0) * 3 + (m % 3 === 1 ? 1 : m % 3 === 0 ? 2 : 0));
}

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

// ---------------------------------------------------------------- 2x2x2 Corner PDB symmetry group (|O| = 24)
interface CornerOnly { cp: number[]; co: number[]; }
function mulCorner(a: CornerOnly, b: CornerOnly): CornerOnly {
  const cp = new Array<number>(8), co = new Array<number>(8);
  for (let to = 0; to < 8; to++) { const f = b.cp[to]; cp[to] = a.cp[f]; co[to] = (a.co[f] + b.co[to]) % 3; }
  return { cp, co };
}
function invCorner(a: CornerOnly): CornerOnly {
  const cp = new Array<number>(8), co = new Array<number>(8);
  for (let i = 0; i < 8; i++) { cp[a.cp[i]] = i; co[a.cp[i]] = (3 - a.co[i]) % 3; }
  return { cp, co };
}
const ID_CORNER: CornerOnly = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0] };
const MOVE_CORNER: CornerOnly[] = [];
for (let m = 0; m < 18; m++) {
  let c = ID_CORNER;
  const f = (m / 3) | 0, t = (m % 3) + 1;
  const base: CornerOnly = { cp: B_CP[f], co: B_CO[f] };
  for (let k = 0; k < t; k++) c = mulCorner(c, base);
  MOVE_CORNER.push(c);
}
const W_U = mulCorner(MOVE_CORNER[0], MOVE_CORNER[11]);
const W_R = mulCorner(MOVE_CORNER[3], MOVE_CORNER[14]);
const W_F = mulCorner(MOVE_CORNER[6], MOVE_CORNER[17]);
const keyCorner = (c: CornerOnly): string => c.cp.join(',') + '|' + c.co.join(',');
const CUBE_ROTS: CornerOnly[] = [ID_CORNER];
const CUBE_ROT_INV: CornerOnly[] = [];
const rotKeyMap = new Map<string, number>([[keyCorner(ID_CORNER), 0]]);
for (let i = 0; i < CUBE_ROTS.length; i++) {
  for (const g of [W_U, W_R, W_F]) {
    const n = mulCorner(CUBE_ROTS[i], g);
    const k = keyCorner(n);
    if (!rotKeyMap.has(k)) { rotKeyMap.set(k, CUBE_ROTS.length); CUBE_ROTS.push(n); }
  }
}
for (let r = 0; r < 24; r++) CUBE_ROT_INV.push(invCorner(CUBE_ROTS[r]));
const ROT_BY_DBL = new Int8Array(24).fill(-1);
for (let r = 0; r < 24; r++) {
  const c = CUBE_ROTS[r];
  let s6 = -1;
  for (let i = 0; i < 8; i++) if (c.cp[i] === 6) s6 = i;
  ROT_BY_DBL[s6 * 3 + c.co[s6]] = r;
}
const ROT_M9 = new Uint8Array(24 * 18);
const ROT_NEXT = new Uint8Array(24 * 18);
for (let r = 0; r < 24; r++) {
  for (let m = 0; m < 18; m++) {
    const prod = mulCorner(CUBE_ROTS[r], MOVE_CORNER[m]);
    for (let m9 = 0; m9 < 9; m9++) {
      const rem = mulCorner(invCorner(MOVE_CORNER[m9]), prod);
      const nr = rotKeyMap.get(keyCorner(rem));
      if (nr !== undefined) {
        ROT_M9[r * 18 + m] = m9;
        ROT_NEXT[r * 18 + m] = nr;
        break;
      }
    }
  }
}
const SLOTS7 = [0, 1, 2, 3, 4, 5, 7];
const SLOT_TO_7 = [0, 1, 2, 3, 4, 5, -1, 6];

// ---------------------------------------------------------------- coordinates
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const POPCOUNT = new Uint8Array(256);
for (let i = 1; i < 256; i++) POPCOUNT[i] = POPCOUNT[i >>> 1] + (i & 1);
const CNK: number[][] = [];
for (let n = 0; n <= 12; n++) {
  CNK.push(new Array<number>(5).fill(0));
  CNK[n][0] = 1;
  for (let k = 1; k <= 4; k++) CNK[n][k] = k > n ? 0 : (CNK[n - 1]?.[k - 1] ?? 0) + (CNK[n - 1]?.[k] ?? 0);
}
const binom = (n: number, k: number): number => (n < 0 || k < 0 || k > n ? 0 : CNK[n][k]);

function cp7Of(cp: number[]): number {
  let code = 0, used = 0;
  for (let i = 0; i < 7; i++) {
    const v = SLOT_TO_7[cp[SLOTS7[i]]];
    code = code * (7 - i) + v - POPCOUNT[used & ((1 << v) - 1)];
    used |= 1 << v;
  }
  return code;
}
function co6Of(co: number[]): number {
  let t = 0;
  for (let i = 0; i < 6; i++) t += co[SLOTS7[i]] * POW3[i];
  return t;
}
function cornerNormOf(c: Cubie): [number, number, number] {
  let s6 = -1;
  for (let i = 0; i < 8; i++) if (c.cp[i] === 6) { s6 = i; break; }
  const rot = ROT_BY_DBL[s6 * 3 + c.co[s6]];
  const norm = mulCorner({ cp: c.cp, co: c.co }, CUBE_ROT_INV[rot]);
  return [cp7Of(norm.cp), co6Of(norm.co), rot];
}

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
function udEdgePermOf(ep: number[]): number {
  const seq: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] < 8) seq.push(ep[i]);
  return permCode(seq, 8);
}
function slicePermOf(ep: number[]): number {
  const seq = [ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8];
  return permCode(seq, 4);
}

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

// ---------------------------------------------------------------- move lists & cycles
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const NON_G1_LAST = [3, 5, 6, 8, 12, 14, 15, 17];
const MOVE_FACE = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5];

function moveAllowed(m: number, prev: number): boolean {
  if (prev < 0) return true;
  const fm = (m / 3) | 0, fp = (prev / 3) | 0;
  if (fm === fp) return false;
  if ((fp === 3 && fm === 0) || (fp === 4 && fm === 1) || (fp === 5 && fm === 2)) return false;
  return true;
}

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

const LEAF_CP = new Array<number>(8);
const LEAF_EP = new Array<number>(12);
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
  const a = LEAF_EP[8] - 8, b = LEAF_EP[9], c = LEAF_EP[10], d = LEAF_EP[11];
  const sp = a * 6 + ((b > c ? 1 : 0) + (b > d ? 1 : 0)) * 2 + (c > d ? 1 : 0);
  return [permCode(LEAF_CP, 8), permCode(LEAF_EP, 8), sp];
}

// ---------------------------------------------------------------- unified WASM memory & tables
const USE_WASM = true;
const MEM_PAGES = 1380;
const OFF_CONTROL = 0;
const OFF_P1_PATH = 64;
const OFF_P2_PATH = 192;
const OFF_CUR_CP = 320;
const OFF_CUR_EP = 328;
const OFF_CORNER_CYCLE = 360;
const OFF_EDGE_CYCLE = 384;
const OFF_MOVES_BY_PREV = 416;
const OFF_NON_G1_BY_PREV = 560;
const OFF_P2_BY_PREV = 704;
const OFF_S_MOVE = 848;
const OFF_S2_MOVE = 868;
const OFF_MOVE_FACE = 888;
const OFF_ALL18 = 908;
const OFF_P2_LIST = 928;
const OFF_ALL9 = 940;
const OFF_ROT_M9 = 960;
const OFF_ROT_NEXT = 1408;
const OFF_TWIST_MOVE = 2048;
const OFF_TWIST_SYM = 80784;
const OFF_FLIP_MOVE = 150768;
const OFF_SLICE_MOVE = 224496;
const OFF_CP7_MOVE = 242320;
const OFF_CO6_MOVE = 423760;
const OFF_CPERM_MOVE = 450008;
const OFF_UEPERM_MOVE = 1901528;
const OFF_SPERM_MOVE = 3353048;
const OFF_FS_MOVE = 3353920;
const OFF_FS_RAW_TO_SYM = 7992880;
const OFF_FS_SELF_SYM = 12047920;
const OFF_CPERM_SLICE_PRUN = 12176784;
const OFF_UEPERM_SLICE_PRUN = 13144464;
const OFF_CORNER_PDB = 14112144;
const OFF_TWIST_SLICE_PRUN = 17786320;
const OFF_FLIP_SLICE_PRUN = 18868896;
const OFF_BFS_QUEUE = 19882656;
const OFF_FST_PRUNE = 19882656;
const FST_PRUNE_BYTES = Math.ceil((64430 * 2187) / 2);

const V7_WASM = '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';

let WASM_MEM!: WebAssembly.Memory;
let WASM_BYTES!: Uint8Array;
let KERNEL_CONTROL!: Int32Array;
let KERNEL_P1_PATH!: Int32Array;
let KERNEL_P2_PATH!: Int32Array;
let KERNEL_CUR_CP!: Uint8Array;
let KERNEL_CUR_EP!: Uint8Array;
let KERNEL_BFS!: (mA: number, sA: number, mB: number, sB: number, mv: number, nMv: number, tbl: number, q: number) => void;
let KERNEL_FST_FWD!: (d: number) => number;
let KERNEL_FST_BWD!: (d: number) => number;
let KERNEL_DFS1!: (tw: number, fl: number, sl: number, cp7: number, co6: number, rot: number, depth: number, target: number, prev: number) => number;
let KERNEL_OPT_DFS!: (cp7: number, co6: number, rot: number, t0: number, f0: number, s0: number, t1: number, f1: number, s1: number, t2: number, f2: number, s2: number, depth: number, target: number, prev: number) => number;
let KERNEL_ON_FOUND: (d1: number, d2: number) => void = () => {};
let KERNEL_ON_OPT_LEAF: (target: number) => number = () => 0;

let TWIST_MOVE!: Uint16Array;
let TWIST_SYM!: Uint16Array;
let FLIP_MOVE!: Uint16Array;
let SLICE_MOVE!: Uint16Array;
let CP7_MOVE!: Uint16Array;
let CO6_MOVE!: Uint16Array;
let CPERM_MOVE!: Uint16Array;
let UEPERM_MOVE!: Uint16Array;
let SPERM_MOVE!: Uint16Array;
let FS_MOVE!: Uint32Array;
let FS_RAW_TO_SYM!: Int32Array;
let FS_SELF_SYM!: Uint16Array;
let CPERM_SLICE_PRUN!: Int8Array;
let UEPERM_SLICE_PRUN!: Int8Array;
let CORNER_PDB!: Int8Array;
let FST_PRUNE!: Uint8Array;
let FST_CAP = 10;

function initMemoryAndWasm(): void {
  WASM_MEM = new WebAssembly.Memory({ initial: MEM_PAGES, maximum: MEM_PAGES });
  const buf = WASM_MEM.buffer;
  WASM_BYTES = new Uint8Array(buf);
  KERNEL_CONTROL = new Int32Array(buf, OFF_CONTROL, 16);
  KERNEL_P1_PATH = new Int32Array(buf, OFF_P1_PATH, 32);
  KERNEL_P2_PATH = new Int32Array(buf, OFF_P2_PATH, 32);
  KERNEL_CUR_CP = new Uint8Array(buf, OFF_CUR_CP, 8);
  KERNEL_CUR_EP = new Uint8Array(buf, OFF_CUR_EP, 12);

  TWIST_MOVE = new Uint16Array(buf, OFF_TWIST_MOVE, 2187 * 18);
  TWIST_SYM = new Uint16Array(buf, OFF_TWIST_SYM, 2187 * 16);
  FLIP_MOVE = new Uint16Array(buf, OFF_FLIP_MOVE, 2048 * 18);
  SLICE_MOVE = new Uint16Array(buf, OFF_SLICE_MOVE, 495 * 18);
  CP7_MOVE = new Uint16Array(buf, OFF_CP7_MOVE, 5040 * 18);
  CO6_MOVE = new Uint16Array(buf, OFF_CO6_MOVE, 729 * 18);
  CPERM_MOVE = new Uint16Array(buf, OFF_CPERM_MOVE, 40320 * 18);
  UEPERM_MOVE = new Uint16Array(buf, OFF_UEPERM_MOVE, 40320 * 18);
  SPERM_MOVE = new Uint16Array(buf, OFF_SPERM_MOVE, 24 * 18);
  FS_MOVE = new Uint32Array(buf, OFF_FS_MOVE, 64430 * 18);
  FS_RAW_TO_SYM = new Int32Array(buf, OFF_FS_RAW_TO_SYM, 2048 * 495);
  FS_SELF_SYM = new Uint16Array(buf, OFF_FS_SELF_SYM, 64430);

  CPERM_SLICE_PRUN = new Int8Array(buf, OFF_CPERM_SLICE_PRUN, 40320 * 24);
  UEPERM_SLICE_PRUN = new Int8Array(buf, OFF_UEPERM_SLICE_PRUN, 40320 * 24);
  CORNER_PDB = new Int8Array(buf, OFF_CORNER_PDB, 5040 * 729);
  FST_PRUNE = new Uint8Array(buf, OFF_FST_PRUNE, FST_PRUNE_BYTES);

  for (let f = 0; f < 6; f++) {
    WASM_BYTES.set(CORNER_CYCLE[f], OFF_CORNER_CYCLE + f * 4);
    WASM_BYTES.set(EDGE_CYCLE[f], OFF_EDGE_CYCLE + f * 4);
  }
  for (let i = 0; i < 7; i++) {
    WASM_BYTES[OFF_MOVES_BY_PREV + i * 19] = MOVES_BY_PREV[i].length;
    WASM_BYTES.set(MOVES_BY_PREV[i], OFF_MOVES_BY_PREV + i * 19 + 1);
    WASM_BYTES[OFF_NON_G1_BY_PREV + i * 19] = NON_G1_BY_PREV[i].length;
    WASM_BYTES.set(NON_G1_BY_PREV[i], OFF_NON_G1_BY_PREV + i * 19 + 1);
    WASM_BYTES[OFF_P2_BY_PREV + i * 19] = P2_BY_PREV[i].length;
    WASM_BYTES.set(P2_BY_PREV[i], OFF_P2_BY_PREV + i * 19 + 1);
  }
  WASM_BYTES.set(S_MOVE, OFF_S_MOVE);
  WASM_BYTES.set(S2_MOVE, OFF_S2_MOVE);
  WASM_BYTES.set(MOVE_FACE, OFF_MOVE_FACE);
  for (let m = 0; m < 18; m++) WASM_BYTES[OFF_ALL18 + m] = m;
  WASM_BYTES.set(P2_MOVES, OFF_P2_LIST);
  for (let m = 0; m < 9; m++) WASM_BYTES[OFF_ALL9 + m] = m;
  WASM_BYTES.set(ROT_M9, OFF_ROT_M9);
  WASM_BYTES.set(ROT_NEXT, OFF_ROT_NEXT);

  const mod = new WebAssembly.Module(Buffer.from(V7_WASM, 'base64'));
  const inst = new WebAssembly.Instance(mod, {
    env: {
      memory: WASM_MEM,
      found: (d1: number, d2: number) => KERNEL_ON_FOUND(d1, d2),
      optLeaf: (target: number) => KERNEL_ON_OPT_LEAF(target),
    },
  });
  KERNEL_BFS = inst.exports.bfs as typeof KERNEL_BFS;
  KERNEL_FST_FWD = inst.exports.fstFwd as typeof KERNEL_FST_FWD;
  KERNEL_FST_BWD = inst.exports.fstBwd as typeof KERNEL_FST_BWD;
  KERNEL_DFS1 = inst.exports.dfs1 as typeof KERNEL_DFS1;
  KERNEL_OPT_DFS = inst.exports.optDfs as typeof KERNEL_OPT_DFS;
}

function buildD4hSymTables(): void {
  const S_U4: Cubie = {
    cp: [3, 0, 1, 2, 7, 4, 5, 6], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10], eo: [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
  };
  const S_F2: Cubie = {
    cp: [5, 4, 7, 6, 1, 0, 3, 2], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [6, 5, 4, 7, 2, 1, 0, 3, 9, 8, 11, 10], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
  const S_LR2_CP = [1, 0, 3, 2, 5, 4, 7, 6];
  const S_LR2_EP = [2, 1, 0, 3, 6, 5, 4, 7, 9, 8, 11, 10];
  const mirrorLR = (c: Cubie): Cubie => {
    const cp = new Array<number>(8), co = new Array<number>(8), ep = new Array<number>(12), eo = new Array<number>(12);
    for (let i = 0; i < 8; i++) { cp[i] = S_LR2_CP[c.cp[S_LR2_CP[i]]]; co[i] = (3 - c.co[S_LR2_CP[i]]) % 3; }
    for (let i = 0; i < 12; i++) { ep[i] = S_LR2_EP[c.ep[S_LR2_EP[i]]]; eo[i] = c.eo[S_LR2_EP[i]]; }
    return { cp, co, ep, eo };
  };
  const symRot: Cubie[] = [], symRotInv: Cubie[] = [], symMir: number[] = [];
  const id = solvedCubie();
  for (let a = 0; a < 4; a++) {
    let ra = id;
    for (let k = 0; k < a; k++) ra = multiplyCubie(ra, S_U4);
    for (let b = 0; b < 2; b++) {
      const rab = b ? multiplyCubie(ra, S_F2) : ra;
      for (let c = 0; c < 2; c++) { symRot.push(rab); symRotInv.push(inverseCubie(rab)); symMir.push(c); }
    }
  }
  const conj = (cube: Cubie, s: number): Cubie => {
    let r = multiplyCubie(symRotInv[s], multiplyCubie(cube, symRot[s]));
    if (symMir[s]) r = mirrorLR(r);
    return r;
  };
  const cubieKey = (c: Cubie): string => c.cp.join(',') + '|' + c.co.join(',') + '|' + c.ep.join(',') + '|' + c.eo.join(',');
  const probe = solvedCubie();
  applyMoves(probe, [0, 3, 6, 9, 12, 15, 1, 4, 7]);
  const keyToSym = new Map<string, number>();
  for (let s = 0; s < 16; s++) keyToSym.set(cubieKey(conj(probe, s)), s);
  const symInv = new Uint8Array(16);
  for (let s1 = 0; s1 < 16; s1++) {
    const c1 = conj(probe, s1);
    for (let s2 = 0; s2 < 16; s2++) if (keyToSym.get(cubieKey(conj(c1, s2))) === 0) symInv[s1] = s2;
  }

  const FLIP_SYM = new Uint16Array(2048 * 16);
  const SLICE_SYM = new Uint16Array(495 * 16);
  const FLIP_SLICE_XOR = new Uint16Array(495 * 16);
  for (let tw = 0; tw < 2187; tw++) {
    const c = solvedCubie();
    coOfTwist(tw, c.co);
    for (let s = 0; s < 16; s++) TWIST_SYM[tw * 16 + s] = twistOf(conj(c, s).co);
  }
  for (let fl = 0; fl < 2048; fl++) {
    const c = solvedCubie();
    eoOfFlip(fl, c.eo);
    for (let s = 0; s < 16; s++) FLIP_SYM[fl * 16 + s] = flipOf(conj(c, s).eo);
  }
  for (let sl = 0; sl < 495; sl++) {
    const c = solvedCubie();
    epOfSlice(sl, c.ep);
    for (let s = 0; s < 16; s++) {
      const cs = conj(c, s);
      SLICE_SYM[sl * 16 + s] = sliceOf(cs.ep);
      FLIP_SLICE_XOR[sl * 16 + s] = flipOf(cs.eo);
    }
  }
  const solvedSl = sliceOf(solvedCubie().ep);
  for (let s = 0; s < 16; s++) {
    const base = FLIP_SLICE_XOR[solvedSl * 16 + s];
    for (let fl = 0; fl < 2048; fl++) FLIP_SYM[fl * 16 + s] ^= base;
  }

  FS_RAW_TO_SYM.fill(-1);
  const classToRaw = new Int32Array(64430);
  let numClasses = 0;
  for (let sl = 0; sl < 495; sl++) {
    for (let fl = 0; fl < 2048; fl++) {
      const raw = (sl << 11) | fl;
      if (FS_RAW_TO_SYM[raw] !== -1) continue;
      const cls = numClasses++;
      classToRaw[cls] = raw;
      let selfMask = 0;
      for (let s = 0; s < 16; s++) {
        const sl2 = SLICE_SYM[sl * 16 + s];
        const fl2 = FLIP_SYM[fl * 16 + s] ^ FLIP_SLICE_XOR[sl * 16 + s];
        const raw2 = (sl2 << 11) | fl2;
        if (raw2 === raw) selfMask |= (1 << s);
        if (FS_RAW_TO_SYM[raw2] === -1) FS_RAW_TO_SYM[raw2] = (cls << 4) | symInv[s];
      }
      FS_SELF_SYM[cls] = selfMask;
    }
  }
  for (let cls = 0; cls < 64430; cls++) {
    const raw = classToRaw[cls];
    const sl = raw >>> 11, fl = raw & 2047;
    for (let m = 0; m < 18; m++) {
      FS_MOVE[cls * 18 + m] = FS_RAW_TO_SYM[(SLICE_MOVE[sl * 18 + m] << 11) | FLIP_MOVE[fl * 18 + m]];
    }
  }
}

function buildMoveTables(): void {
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
  const perm7 = [0, 1, 2, 3, 4, 5, 6];
  for (let code = 0; code < 5040; code++) {
    for (let i = 0; i < 7; i++) cp[SLOTS7[i]] = SLOTS7[perm7[i]];
    cp[6] = 6;
    for (let m = 0; m < 9; m++) {
      for (let i = 0; i < 8; i++) { cp2[i] = cp[i]; co2[i] = 0; }
      turnCorners(cp2, co2, (m / 3) | 0, (m % 3) + 1);
      CP7_MOVE[code * 18 + m] = cp7Of(cp2);
    }
    let i = 5; while (i >= 0 && perm7[i] > perm7[i + 1]) i--;
    if (i < 0) break;
    let j = 6; while (perm7[j] < perm7[i]) j--;
    const tmp = perm7[i]; perm7[i] = perm7[j]; perm7[j] = tmp;
    let lo = i + 1, hi = 6; while (lo < hi) { const t2 = perm7[lo]; perm7[lo] = perm7[hi]; perm7[hi] = t2; lo++; hi--; }
  }
  for (let t = 0; t < 729; t++) {
    let sum = 0;
    for (let i = 0; i < 6; i++) { co[SLOTS7[i]] = ((t / POW3[i]) | 0) % 3; sum += co[SLOTS7[i]]; }
    co[7] = (3 - (sum % 3)) % 3;
    co[6] = 0;
    for (let m = 0; m < 9; m++) {
      for (let i = 0; i < 8; i++) { cp2[i] = i; co2[i] = co[i]; }
      turnCorners(cp2, co2, (m / 3) | 0, (m % 3) + 1);
      CO6_MOVE[t * 18 + m] = co6Of(co2);
    }
  }
  const perm = [0, 1, 2, 3, 4, 5, 6, 7];
  const seq = new Array<number>(8);
  for (let code = 0; code < 40320; code++) {
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0, times = (m % 3) + 1;
      for (let i = 0; i < 8; i++) { cp2[i] = perm[i]; co2[i] = 0; }
      turnCorners(cp2, co2, face, times);
      CPERM_MOVE[code * 18 + m] = permCode(cp2, 8);
    }
    for (let k = 0; k < 10; k++) {
      const m = P2_MOVES[k];
      const face = (m / 3) | 0, times = (m % 3) + 1;
      for (let i = 0; i < 8; i++) { ep2[i] = perm[i]; eo2[i] = 0; }
      for (let i = 8; i < 12; i++) { ep2[i] = i; eo2[i] = 0; }
      turnEdges(ep2, eo2, face, times);
      for (let i = 0; i < 8; i++) seq[i] = ep2[i];
      UEPERM_MOVE[code * 18 + m] = permCode(seq, 8);
    }
    let i = 6;
    while (i >= 0 && perm[i] > perm[i + 1]) i--;
    if (i < 0) break;
    let j = 7;
    while (perm[j] < perm[i]) j--;
    const tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    let lo = i + 1, hi = 7;
    while (lo < hi) { const t2 = perm[lo]; perm[lo] = perm[hi]; perm[hi] = t2; lo++; hi--; }
  }
  const sperm = [0, 1, 2, 3];
  const sperm2 = new Array<number>(4);
  for (let code = 0; code < 24; code++) {
    for (let k = 0; k < 10; k++) {
      const m = P2_MOVES[k];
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
  buildD4hSymTables();
}

function buildPruningTables(): void {
  // Build Phase-2 tables & Corner PDB first (using shared BFS_QUEUE region)
  KERNEL_BFS(OFF_TWIST_MOVE, 2187, OFF_SLICE_MOVE, 495, OFF_ALL18, 18, OFF_TWIST_SLICE_PRUN, OFF_BFS_QUEUE);
  KERNEL_BFS(OFF_FLIP_MOVE, 2048, OFF_SLICE_MOVE, 495, OFF_ALL18, 18, OFF_FLIP_SLICE_PRUN, OFF_BFS_QUEUE);
  KERNEL_BFS(OFF_CPERM_MOVE, 40320, OFF_SPERM_MOVE, 24, OFF_P2_LIST, 10, OFF_CPERM_SLICE_PRUN, OFF_BFS_QUEUE);
  KERNEL_BFS(OFF_UEPERM_MOVE, 40320, OFF_SPERM_MOVE, 24, OFF_P2_LIST, 10, OFF_UEPERM_SLICE_PRUN, OFF_BFS_QUEUE);
  KERNEL_BFS(OFF_CP7_MOVE, 5040, OFF_CO6_MOVE, 729, OFF_ALL9, 9, OFF_CORNER_PDB, OFF_BFS_QUEUE);

  // Build Exact Phase-1 table (64,430 x 2,187, 4-bit = 70.45 MB):
  // Queue BFS d=0..7 in JS (~135ms) + WASM fstFwd(7) & fstFwd(8) (~1.55s) => exact 0..9 + >=10 (97.3% exact!)
  FST_PRUNE.fill(0xFF);
  const set4 = (idx: number, v: number): void => {
    const b = idx >>> 1, sh = (idx & 1) << 2;
    FST_PRUNE[b] = (FST_PRUNE[b] & ~(15 << sh)) | (v << sh);
  };
  const get4 = (idx: number): number => (FST_PRUNE[idx >>> 1] >>> ((idx & 1) << 2)) & 15;
  const solvedCls = FS_RAW_TO_SYM[0] >>> 4;
  set4(solvedCls * 2187, 0);
  let cur = [solvedCls * 2187];
  for (let d = 0; d <= 6; d++) {
    const next: number[] = [];
    const d1 = d + 1;
    for (let i = 0; i < cur.length; i++) {
      const idx = cur[i];
      const cls = (idx / 2187) | 0;
      const tw = idx - cls * 2187;
      const fsBase = cls * 18;
      const twBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const fsm = FS_MOVE[fsBase + m];
        const nCls = fsm >>> 4, sym = fsm & 15;
        const nTw = TWIST_SYM[(TWIST_MOVE[twBase + m] << 4) | sym];
        const nIdx = nCls * 2187 + nTw;
        if (get4(nIdx) === 15) {
          set4(nIdx, d1);
          next.push(nIdx);
          const mask = FS_SELF_SYM[nCls];
          if (mask !== 1) {
            for (let s = 1; s < 16; s++) {
              if ((mask >>> s) & 1) {
                const sIdx = nCls * 2187 + TWIST_SYM[(nTw << 4) | s];
                if (get4(sIdx) === 15) { set4(sIdx, d1); next.push(sIdx); }
              }
            }
          }
        }
      }
    }
    cur = next;
  }
  KERNEL_FST_FWD(7);
  KERNEL_FST_FWD(8);
  FST_CAP = 10;
  KERNEL_CONTROL[9] = FST_CAP;
}

function phase1Bound(twist: number, flip: number, slice: number): number {
  const fs = FS_RAW_TO_SYM[(slice << 11) | flip];
  const idx = (fs >>> 4) * 2187 + TWIST_SYM[(twist << 4) | (fs & 15)];
  const v = (FST_PRUNE[idx >>> 1] >>> ((idx & 1) << 2)) & 15;
  return v === 15 ? FST_CAP : v;
}
function phase2Bound(cperm: number, ueperm: number, sperm: number): number {
  const a = CPERM_SLICE_PRUN[cperm * 24 + sperm];
  const b = UEPERM_SLICE_PRUN[ueperm * 24 + sperm];
  const x = a < 0 ? 0 : a, y = b < 0 ? 0 : b;
  return x > y ? x : y;
}

// ---------------------------------------------------------------- search

// Reusable zero-alloc tables & buffers for FST_PRUNE-filtered P=3..4 search
const P34_MC: Cubie[] = Array.from({ length: 18 }, (_, m) => { const c = solvedCubie(); applyMove(c, m); return c; });
const P34_M_SLICE: Uint8Array[] = P34_MC.map((c) => { const sl = new Uint8Array(12); for (let i = 0; i < 12; i++) sl[i] = c.ep[i] >= 8 ? 1 : 0; return sl; });
const P34_PREV_ANY: number[][] = Array.from({ length: 6 }, (_, f2) => {
  const pa: number[] = [];
  for (let m1 = 0; m1 < 18; m1++) { const f1 = MOVE_FACE[m1]; if (f1 !== f2 && !(f2 < f1 && f1 - f2 === 3)) pa.push(m1); }
  return pa;
});
const P34_PREV_NONG1_IDX: number[][] = Array.from({ length: 6 }, (_, f2) => {
  const pn: number[] = [];
  for (let i = 0; i < NON_G1_LAST.length; i++) { const f1 = MOVE_FACE[NON_G1_LAST[i]]; if (f1 !== f2 && !(f2 < f1 && f1 - f2 === 3)) pn.push(i); }
  return pn;
});
const P34_SL_B: Int32Array[] = Array.from({ length: 12 }, (_, n) => { const r = new Int32Array(5); for (let k = 1; k <= 4; k++) r[k] = binom(n, k); return r; });
const P34_CANDS = new Uint32Array(32768);
const P34_ACTIVE = new Int32Array(32768);
const P34_C1 = solvedCubie();
const P34_C2 = solvedCubie();
const P34_C3 = solvedCubie();
const P34_PRE = solvedCubie();
const P34_TMP = solvedCubie();

class BudgetExhausted extends Error {}
class ViewQuotaExhausted extends Error {}

const NODE_BUDGET_PER_CUBE = 1600000;
const SANDWICH_NODE_BUDGET = 1000000;
const RESUME_NODE_BUDGET = 300000;
const SANDWICH_P34_BUDGET = 600000;
const OPT_PRE_BUDGET = 30000;
const GUARANTEE_MAX_LEN = 23;
const IMPROVE_FLOOR = 14;
const PHASE1_MAX_DEPTH = 14;
const SANDWICH_MAX_TOTAL = 15;
const MAX_P2_DEPTH = 10;
const ORDER_ASC = [0, 1, 2, 3, 4, 5];

interface View {
  cubie: Cubie;
  mapBack: (m: number[]) => number[];
  tw0: number; fl0: number; sl0: number; lb1: number;
  cp7: number; co6: number; rot: number;
}
interface SandwichVariant extends View {
  cost: number;
  score: number;
}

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
  private provenOptimal = false;
  private optProvedDepth = 0;
  private p1path: number[];
  private p2path: number[];
  private curView: View;
  private preCost = 0;
  private cursor: number[][];

  constructor(initial: Cubie) {
    this.initial = initial;
    const tw0 = twistOf(initial.co), fl0 = flipOf(initial.eo), sl0 = sliceOf(initial.ep);
    const inv = inverseCubie(initial);
    const phi1 = phiCubie(initial);
    const phi1inv = phiCubie(inv);
    const phi2 = phiCubie(phi1);
    const phi2inv = phiCubie(phi1inv);
    this.views = [
      { cubie: initial, mapBack: (m) => m, tw0: 0, fl0: 0, sl0: 0, lb1: 0, cp7: 0, co6: 0, rot: 0 },
      { cubie: inv, mapBack: invertMoves, tw0: 0, fl0: 0, sl0: 0, lb1: 0, cp7: 0, co6: 0, rot: 0 },
      { cubie: phi1, mapBack: (m) => mapFaces(m, SINV_FACE), tw0: 0, fl0: 0, sl0: 0, lb1: 0, cp7: 0, co6: 0, rot: 0 },
      { cubie: phi1inv, mapBack: (m) => invertMoves(mapFaces(m, SINV_FACE)), tw0: 0, fl0: 0, sl0: 0, lb1: 0, cp7: 0, co6: 0, rot: 0 },
      { cubie: phi2, mapBack: (m) => mapFaces(m, S_FACE), tw0: 0, fl0: 0, sl0: 0, lb1: 0, cp7: 0, co6: 0, rot: 0 },
      { cubie: phi2inv, mapBack: (m) => invertMoves(mapFaces(m, S_FACE)), tw0: 0, fl0: 0, sl0: 0, lb1: 0, cp7: 0, co6: 0, rot: 0 },
    ];
    for (const v of this.views) {
      v.tw0 = twistOf(v.cubie.co);
      v.fl0 = flipOf(v.cubie.eo);
      v.sl0 = sliceOf(v.cubie.ep);
      v.lb1 = phase1Bound(v.tw0, v.fl0, v.sl0);
      const [cp7, co6, rot] = cornerNormOf(v.cubie);
      v.cp7 = cp7; v.co6 = co6; v.rot = rot;
    }
    this.minLb = Math.min(...this.views.map((v) => v.lb1));
    this.cursor = [];
    for (let d1 = 0; d1 <= PHASE1_MAX_DEPTH; d1++) this.cursor.push([-1, -1, -1, -1, -1, -1]);
    this.p1path = new Array<number>(16);
    this.p2path = new Array<number>(30);
    this.curView = this.views[0];
    if (tw0 === 0 && fl0 === 0 && sl0 === 0 &&
        cornerPermOf(initial.cp) === 0 && udEdgePermOf(initial.ep) === 0 && slicePermOf(initial.ep) === 0) {
      this.best = [];
      this.bestLen = 0;
      this.stopAll = true;
      this.provenOptimal = true;
    }
  }

  get bestMoves(): number[] { return this.best ?? []; }
  get bestLength(): number { return this.bestLen; }
  get nodesUsed(): number { return this.nodes; }
  get isDone(): boolean { return this.stopAll; }

  private acceptCandidate(candRaw: number[], useCompact: boolean): boolean {
    const cand = useCompact ? compactMoves(candRaw) : candRaw;
    if (cand.length >= this.bestLen) return false;
    const check = cloneCubie(this.initial);
    applyMoves(check, cand);
    if (!isSolvedCubie(check)) {
      console.error('v7: candidate does not solve original cube; discarding');
      return false;
    }
    this.best = cand;
    this.bestLen = cand.length;
    if (this.bestLen <= IMPROVE_FLOOR || this.bestLen <= this.optProvedDepth + 1) this.stopAll = true;
    return true;
  }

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

  private solvePhase2(cp: number, ue: number, sp: number, limit: number, prevFace: number): number[] | null {
    const lb = phase2Bound(cp, ue, sp);
    for (let d = lb; d <= limit; d++) {
      if (this.dfs2(cp, ue, sp, 0, d, prevFace)) return this.p2path.slice(0, d);
    }
    return null;
  }

  private onPhase1Solution(d1: number): void {
    const limit = Math.min(this.bestLen - 1 - d1 - this.preCost, this.p2Cap);
    if (limit < 0) return;
    const [cp, ue, sp] = leafCoords(this.curView.cubie, this.p1path, d1);
    const prevFace = d1 > 0 ? MOVE_FACE[this.p1path[d1 - 1]] : 6;
    const p2 = this.solvePhase2(cp, ue, sp, limit, prevFace);
    if (!p2) return;
    const mapped = this.curView.mapBack(this.p1path.slice(0, d1).concat(p2));
    this.acceptCandidate(mapped, this.preCost > 0);
  }

  private loadViewIntoWasm(v: View): void {
    for (let i = 0; i < 8; i++) KERNEL_CUR_CP[i] = v.cubie.cp[i];
    for (let i = 0; i < 12; i++) KERNEL_CUR_EP[i] = v.cubie.ep[i];
    KERNEL_CONTROL[10] = permCode(v.cubie.cp, 8);
  }

  private dfs1(tw: number, fl: number, sl: number, cp7: number, co6: number, rot: number, depth: number, target: number, prevFace: number): void {
    const control = KERNEL_CONTROL;
    const p1 = KERNEL_P1_PATH;
    const p2 = KERNEL_P2_PATH;
    for (let i = 0; i < depth; i++) p1[i] = this.p1path[i];
    control[0] = this.nodes;
    control[1] = this.nodeLimit;
    control[2] = Number.isFinite(this.viewLimit) ? this.viewLimit : 2147483647;
    control[3] = this.stopAll ? 1 : 0;
    control[4] = this.bestLen;
    control[5] = this.preCost;
    control[6] = this.p2Cap;
    KERNEL_ON_FOUND = (d1: number, d2: number) => {
      const seq = new Array<number>(d1 + d2);
      for (let i = 0; i < d1; i++) seq[i] = p1[i];
      for (let i = 0; i < d2; i++) seq[d1 + i] = p2[i];
      const mapped = this.curView.mapBack(seq);
      if (this.acceptCandidate(mapped, this.preCost > 0)) {
        control[4] = this.bestLen;
        control[3] = this.stopAll ? 1 : 0;
      }
    };
    const result = KERNEL_DFS1(tw, fl, sl, cp7, co6, rot, depth, target, prevFace);
    this.nodes = control[0];
    if (result === 2) throw new BudgetExhausted();
    if (result === 3) throw new ViewQuotaExhausted();
  }

  private rootCount(d1: number): number {
    return d1 === 0 ? 1 : d1 === 1 ? NON_G1_BY_PREV[6].length : MOVES_BY_PREV[6].length;
  }

  private searchPair(d1: number, vi: number): void {
    const v = this.views[vi];
    if (d1 === 0) {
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
    this.loadViewIntoWasm(v);
    const roots = d1 === 1 ? NON_G1_BY_PREV[6] : MOVES_BY_PREV[6];
    const rem = d1 - 1;
    const tw18 = v.tw0 * 18, fl18 = v.fl0 * 18, sl18 = v.sl0 * 18;
    const cp7_18 = v.cp7 * 18, co6_18 = v.co6 * 18, rot18 = v.rot * 18;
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
      const nf = FLIP_MOVE[fl18 + m];
      const ns = SLICE_MOVE[sl18 + m];
      if (phase1Bound(nt, nf, ns) > rem) { this.cursor[d1][vi] = ri + 1; continue; }
      const m9 = ROT_M9[rot18 + m];
      const ncp7 = CP7_MOVE[cp7_18 + m9];
      const nco6 = CO6_MOVE[co6_18 + m9];
      const nrot = ROT_NEXT[rot18 + m];
      if (CORNER_PDB[ncp7 * 729 + nco6] > this.bestLen - 2) { this.cursor[d1][vi] = ri + 1; continue; }
      this.p1path[0] = m;
      this.dfs1(nt, nf, ns, ncp7, nco6, nrot, 1, d1, MOVE_FACE[m]);
      this.cursor[d1][vi] = ri + 1;
    }
  }

  run(nodeLimit: number): void {
    if (this.stopAll) return;
    this.nodeLimit = nodeLimit;
    outer: for (let d1 = this.minLb; d1 <= PHASE1_MAX_DEPTH; d1++) {
      if (d1 >= this.bestLen || this.stopAll) break;
      for (let oi = 0; oi < ORDER_ASC.length; oi++) {
        if (this.stopAll) break;
        const vi = ORDER_ASC[oi];
        const v = this.views[vi];
        if (d1 < v.lb1 || d1 >= this.bestLen) continue;
        if (this.cursor[d1][vi] >= this.rootCount(d1)) continue;
        this.curView = v;
        this.viewLimit = Infinity;
        if (d1 >= 12 && !(d1 === PHASE1_MAX_DEPTH && oi === ORDER_ASC.length - 1)) {
          const quota = Math.floor((this.nodeLimit - this.nodes) / 2);
          this.viewLimit = this.nodes + Math.max(quota, 0);
        }
        try {
          this.searchPair(d1, vi);
        } catch (e) {
          if (e instanceof ViewQuotaExhausted) continue;
          if (e instanceof BudgetExhausted) break outer;
          throw e;
        }
      }
    }
    this.viewLimit = Infinity;
  }

  runSandwich(extraNodes: number): void {
    if (this.stopAll) return;
    const variants: SandwichVariant[] = [];
    for (const view of this.views) {
      for (let mi = 0; mi < NON_G1_LAST.length; mi++) {
        const m = NON_G1_LAST[mi];
        const pre1 = solvedCubie();
        applyMove(pre1, m);
        const c1 = multiplyCubie(pre1, view.cubie);
        const tw1 = twistOf(c1.co), fl1 = flipOf(c1.eo), sl1 = sliceOf(c1.ep);
        const lb1 = phase1Bound(tw1, fl1, sl1);
        const [cp7_1, co6_1, rot_1] = cornerNormOf(c1);
        variants.push({
          cubie: c1, tw0: tw1, fl0: fl1, sl0: sl1, lb1, cp7: cp7_1, co6: co6_1, rot: rot_1,
          cost: 1, score: lb1 + 1,
          mapBack: (path) => view.mapBack(path.concat([m])),
        });
        const next2 = MOVES_BY_PREV[MOVE_FACE[m]];
        for (let ni = 0; ni < next2.length; ni++) {
          const n = next2[ni];
          const pre2 = cloneCubie(pre1);
          applyMove(pre2, n);
          const c2 = multiplyCubie(pre2, view.cubie);
          const tw2 = twistOf(c2.co), fl2 = flipOf(c2.eo), sl2 = sliceOf(c2.ep);
          const lb2 = phase1Bound(tw2, fl2, sl2);
          const [cp7_2, co6_2, rot_2] = cornerNormOf(c2);
          variants.push({
            cubie: c2, tw0: tw2, fl0: fl2, sl0: sl2, lb1: lb2, cp7: cp7_2, co6: co6_2, rot: rot_2,
            cost: 2, score: lb2 + 2,
            mapBack: (path) => view.mapBack(path.concat([m, n])),
          });
        }
      }
    }
    this.nodeLimit = this.nodes + extraNodes;
    let minTotal = 99;
    for (let i = 0; i < variants.length; i++) if (variants[i].score < minTotal) minTotal = variants[i].score;
    outer: for (let total = minTotal; total <= SANDWICH_MAX_TOTAL; total++) {
      if (total >= this.bestLen || this.stopAll) break;
      const active: SandwichVariant[] = [];
      for (let i = 0; i < variants.length; i++) {
        if (variants[i].score <= total) active.push(variants[i]);
      }
      if (active.length === 0) continue;
      for (let ai = 0; ai < active.length; ai++) {
        if (this.stopAll || total >= this.bestLen) break outer;
        const v = active[ai];
        const d1 = total - v.cost;
        this.curView = v;
        this.preCost = v.cost;
        this.loadViewIntoWasm(v);
        if (total < 12) this.viewLimit = Infinity;
        else if (total === SANDWICH_MAX_TOTAL && ai === active.length - 1) this.viewLimit = Infinity;
        else this.viewLimit = this.nodes + Math.max(0, Math.floor((this.nodeLimit - this.nodes) / Math.max(2, active.length - ai)));
        try { this.dfs1(v.tw0, v.fl0, v.sl0, v.cp7, v.co6, v.rot, 0, d1, 6); }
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



  // Zero-alloc FST_PRUNE-filtered P=3 (lb1<=9) and P=4 (lb1<=8) shallow-G1 pass!
  // Packs each candidate into a single uint32:
  //   bits 26..29: total (cost + lb1) [4b]
  //   bits 22..25: lb1 (0..9)         [4b]
  //   bit  21:     cost - 3 (0=P3,1=P4) [1b]
  //   bits 18..20: vi (0..5)          [3b]
  //   bits 15..17: m1Idx in NON_G1_LAST (0..7) [3b]
  //   bits 10..14: m2 (0..17)         [5b]
  //   bits  5..9:  m3 (0..17)         [5b]
  //   bits  0..4:  m4 (0..17, 0 for P3) [5b]
  runSandwichP34(extraNodes: number): void {
    if (this.stopAll || this.provenOptimal) return;
    const mulInto = (a: Cubie, b: Cubie, out: Cubie): void => {
      const acp = a.cp, aco = a.co, aep = a.ep, aeo = a.eo;
      const bcp = b.cp, bco = b.co, bep = b.ep, beo = b.eo;
      const ocp = out.cp, oco = out.co, oep = out.ep, oeo = out.eo;
      for (let i = 0; i < 8; i++) {
        const c = bcp[i]; ocp[i] = acp[c]; let o = aco[c] + bco[i]; if (o >= 3) o -= 3; oco[i] = o;
      }
      for (let i = 0; i < 12; i++) {
        const e = bep[i]; oep[i] = aep[e]; oeo[i] = aeo[e] ^ beo[i];
      }
    };
    const lb1Left = (m1: number, b: Cubie): number => {
      const mc = P34_MC[m1];
      const mco = mc.co, meo = mc.eo, msl = P34_M_SLICE[m1];
      const bcp = b.cp, bco = b.co, bep = b.ep, beo = b.eo;
      let tw = 0;
      for (let i = 0; i < 7; i++) {
        let o = mco[bcp[i]] + bco[i];
        if (o >= 3) o -= 3;
        tw += o * POW3[i];
      }
      let fl = 0;
      for (let i = 0; i < 11; i++) fl |= (meo[bep[i]] ^ beo[i]) << i;
      let sl = 494, k = 0;
      for (let i = 0; i < 12; i++) if (msl[bep[i]]) sl -= P34_SL_B[i][++k];
      return phase1Bound(tw, fl, sl);
    };

    let nCands = 0;
    const maxCands = P34_CANDS.length;
    for (let vi = 0; vi < this.views.length; vi++) {
      const vCubie = this.views[vi].cubie;
      const viBits = vi << 18;
      for (let mLast = 0; mLast < 18; mLast++) {
        mulInto(P34_MC[mLast], vCubie, P34_C1);
        const prev2 = P34_PREV_ANY[MOVE_FACE[mLast]];
        for (let i2 = 0; i2 < prev2.length; i2++) {
          const mPrev2 = prev2[i2];
          mulInto(P34_MC[mPrev2], P34_C1, P34_C2);
          const p3m1 = P34_PREV_NONG1_IDX[MOVE_FACE[mPrev2]];
          for (let i1 = 0; i1 < p3m1.length; i1++) {
            const m1Idx = p3m1[i1];
            const lb = lb1Left(NON_G1_LAST[m1Idx], P34_C2);
            if (lb <= 9 && nCands < maxCands) {
              P34_CANDS[nCands++] = (((lb + 3) << 26) | (lb << 22) | viBits | (m1Idx << 15) | (mPrev2 << 10) | (mLast << 5)) >>> 0;
            }
          }
          const prev3 = P34_PREV_ANY[MOVE_FACE[mPrev2]];
          for (let i3 = 0; i3 < prev3.length; i3++) {
            const mPrev3 = prev3[i3];
            mulInto(P34_MC[mPrev3], P34_C2, P34_C3);
            const p4m1 = P34_PREV_NONG1_IDX[MOVE_FACE[mPrev3]];
            for (let i1 = 0; i1 < p4m1.length; i1++) {
              const m1Idx = p4m1[i1];
              const lb = lb1Left(NON_G1_LAST[m1Idx], P34_C3);
              if (lb <= 8 && nCands < maxCands) {
                P34_CANDS[nCands++] = (((lb + 4) << 26) | (lb << 22) | (1 << 21) | viBits | (m1Idx << 15) | (mPrev3 << 10) | (mPrev2 << 5) | mLast) >>> 0;
              }
            }
          }
        }
      }
    }
    if (nCands === 0) return;
    // Raw C++ numeric sort on uint32s: sorts by (total, lb1, cost, vi, moves) with ZERO allocations!
    P34_CANDS.subarray(0, nCands).sort();

    // Reusable single variant object (zero heap churn!)
    const curVar: SandwichVariant = { cubie: P34_TMP, tw0: 0, fl0: 0, sl0: 0, cp7: 0, co6: 0, rot: 0, lb1: 0, cost: 3, score: 0, mapBack: (path) => path };
    const materialize = (packed: number): void => {
      const vi = (packed >>> 18) & 7;
      const cost = 3 + ((packed >>> 21) & 1);
      const lb = (packed >>> 22) & 15;
      const m1 = NON_G1_LAST[(packed >>> 15) & 7];
      const m2 = (packed >>> 10) & 31;
      const m3 = (packed >>> 5) & 31;
      const m4 = packed & 31;
      const view = this.views[vi];
      for (let i = 0; i < 8; i++) { P34_PRE.cp[i] = i; P34_PRE.co[i] = 0; }
      for (let i = 0; i < 12; i++) { P34_PRE.ep[i] = i; P34_PRE.eo[i] = 0; }
      applyMove(P34_PRE, m1); applyMove(P34_PRE, m2); applyMove(P34_PRE, m3);
      if (cost === 4) applyMove(P34_PRE, m4);
      mulInto(P34_PRE, view.cubie, P34_TMP);
      curVar.tw0 = twistOf(P34_TMP.co);
      curVar.fl0 = flipOf(P34_TMP.eo);
      curVar.sl0 = sliceOf(P34_TMP.ep);
      const [cp7, co6, rot] = cornerNormOf(P34_TMP);
      curVar.cp7 = cp7; curVar.co6 = co6; curVar.rot = rot;
      curVar.lb1 = lb; curVar.cost = cost; curVar.score = lb + cost;
      curVar.mapBack = cost === 4
        ? (path) => view.mapBack(path.concat([m1, m2, m3, m4]))
        : (path) => view.mapBack(path.concat([m1, m2, m3]));
    };

    this.nodeLimit = this.nodes + extraNodes;
    const minTotal = P34_CANDS[0] >>> 26;
    outer: for (let total = minTotal; total <= 13; total++) {
      if (total >= this.bestLen || this.stopAll) break;
      let nAct = 0;
      for (let i = 0; i < nCands; i++) {
        const pk = P34_CANDS[i];
        const cost = 3 + ((pk >>> 21) & 1);
        const lb = (pk >>> 22) & 15;
        const d1 = total - cost;
        if (d1 < lb) continue;
        if (cost === 4 && (d1 > 8 || (lb === 8 && d1 > 8))) continue;
        if (cost === 3 && (d1 > 10 || (lb === 9 && d1 > 9))) continue;
        P34_ACTIVE[nAct++] = i;
      }
      if (nAct === 0) continue;
      for (let ai = 0; ai < nAct; ai++) {
        if (this.stopAll || total >= this.bestLen) break outer;
        materialize(P34_CANDS[P34_ACTIVE[ai]]);
        const d1 = total - curVar.cost;
        this.curView = curVar;
        this.preCost = curVar.cost;
        this.loadViewIntoWasm(curVar);
        if (d1 <= 7) this.viewLimit = Infinity;
        else this.viewLimit = this.nodes + Math.max(0, Math.floor((this.nodeLimit - this.nodes) / Math.max(2, nAct - ai)));
        try { this.dfs1(curVar.tw0, curVar.fl0, curVar.sl0, curVar.cp7, curVar.co6, curVar.rot, 0, d1, 6); }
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

  runOptimal(maxDepth: number, optBudget: number): void {
    if (this.stopAll || this.provenOptimal) return;
    const v0 = this.views[0], v1 = this.views[2], v2 = this.views[4];
    const cLb = CORNER_PDB[v0.cp7 * 729 + v0.co6];
    const h4 = Math.max(cLb, v0.lb1, v1.lb1, v2.lb1);
    const startDepth = Math.max(h4, this.optProvedDepth + 1);
    const capDepth = Math.min(maxDepth, this.bestLen - 1);
    if (startDepth > capDepth) return;

    const control = KERNEL_CONTROL;
    const p1 = KERNEL_P1_PATH;
    control[7] = 0;
    control[8] = optBudget;

    KERNEL_ON_OPT_LEAF = (target: number): number => {
      const cand = new Array<number>(target);
      for (let i = 0; i < target; i++) cand[i] = p1[i];
      const check = cloneCubie(this.initial);
      applyMoves(check, cand);
      if (!isSolvedCubie(check)) return 0;
      this.best = cand;
      this.bestLen = target;
      this.stopAll = true;
      this.provenOptimal = true;
      return 1;
    };

    for (let d = startDepth; d <= capDepth; d++) {
      if (d >= this.bestLen || this.stopAll) break;
      const res = KERNEL_OPT_DFS(
        v0.cp7, v0.co6, v0.rot,
        v0.tw0, v0.fl0, v0.sl0,
        v1.tw0, v1.fl0, v1.sl0,
        v2.tw0, v2.fl0, v2.sl0,
        0, d, 6
      );
      if (res === 1) return;
      if (res === 2) return;
      this.optProvedDepth = d;
      if (d >= this.bestLen - 1) {
        this.provenOptimal = true;
        this.stopAll = true;
        return;
      }
    }
  }

  runEmergency(extraNodes: number): void {
    if (this.best) return;
    this.nodeLimit = this.nodes + extraNodes;
    this.bestLen = 30;
    this.p2Cap = 18;
    this.viewLimit = Infinity;
    const v = this.views[0];
    this.curView = v;
    this.loadViewIntoWasm(v);
    try {
      for (let d1 = v.lb1; d1 <= 12; d1++) {
        if (this.best) break;
        this.dfs1(v.tw0, v.fl0, v.sl0, v.cp7, v.co6, v.rot, 0, d1, 6);
      }
    } catch (e) {
      if (!(e instanceof BudgetExhausted)) throw e;
    }
    this.viewLimit = Infinity;
  }
}

function solveCube(initial: Cubie): number[] {
  const solver = new CubeSolver(initial);
  // 1. Fast optimal IDA* pre-check up to depth 14 (proves optimal & early-stops shallow cubes).
  solver.runOptimal(13, OPT_PRE_BUDGET);
  // 2. Corner-PDB-guided 6-view search (d1 up to 14).
  solver.run(NODE_BUDGET_PER_CUBE);
  // 3. Corner-PDB-guided two-sided G1 search (P=1..2, total up to 15).
  solver.runSandwich(SANDWICH_NODE_BUDGET);
  // 4. Deepen 6-view cursor (+400k) + FST-filtered P=3..4 two-sided G1 (700k) when bestLen > 14.
  if (solver.bestLength > 14 && !solver.isDone) {
    solver.run(solver.nodesUsed + RESUME_NODE_BUDGET);
    solver.runSandwichP34(SANDWICH_P34_BUDGET);
  }
  // 4. Fallback safety net.
  if (solver.bestMoves.length === 0 && solver.bestLength > 0 && !solver.isDone) {
    solver.run(solver.nodesUsed + NODE_BUDGET_PER_CUBE);
  }
  if (solver.bestMoves.length === 0 && solver.bestLength > 0 && !solver.isDone) {
    solver.runEmergency(NODE_BUDGET_PER_CUBE);
  }
  return solver.bestMoves;
}

function main(): void {
  initMemoryAndWasm();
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