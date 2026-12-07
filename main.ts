// rubiks-cube-solver-01 entry: a two-phase (Kociemba) Rubik's cube solver, written from scratch.
//
// Method: Herbert Kociemba's two-phase algorithm. Phase 1 brings the cube into the subgroup
// H = <U, D, R2, F2, L2, B2> (all orientations solved, the four middle-slice edges in the
// slice); phase 2 solves inside H. Both phases are IDA* searches over the standard coordinates
// (twist, flip, slice for phase 1; corner permutation, UD-edge permutation, slice permutation
// for phase 2) with BFS pruning tables that are generated at startup. The search is then
// repeated, keeping the shortest result, over six views of the cube: three choices of which
// body axis is the phase-2 axis (whole-cube rotations, applied by conjugation) times the cube
// and its inverse. All search budgets are node counts, never the clock, and every iteration
// order is fixed, so two runs on the same input write byte-identical output.
//
// The cubie move tables are not copied from anywhere: the six quarter turns are derived at
// startup from the geometry of the cube net (each facelet carries a 3D position and normal;
// a face turn rotates its layer by a quarter turn), and the facelet layout constants below are
// the competition's input format definition (Kociemba facelet order, faces U R F D L B).
//
// No wall clock, no randomness, no environment reads beyond the input/output directories.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Facelet layout of the input format (54 letters, faces U R F D L B, 9 each).
// Corner positions: URF UFL ULB UBR DFR DLF DBL DRB; edges: UR UF UL UB DR DF DL DB FR FL BL BR.
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// ---------------------------------------------------------------------------
// 3D geometry of the net: every facelet gets a cubie position (x, y, z) in
// {-1, 0, 1}^3 and an outward normal, as seen in the standard unfolded net
// (U up, F at the bottom of U's picture and at the top of D's picture).
// ---------------------------------------------------------------------------
const FACE_NORMAL = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function faceletPos(f, r, c) {
  switch (f) {
    case 0: return [c - 1, 1, r - 1];        // U
    case 1: return [1, 1 - r, 1 - c];        // R
    case 2: return [c - 1, 1 - r, 1];        // F
    case 3: return [c - 1, -1, 1 - r];       // D
    case 4: return [-1, 1 - r, c - 1];       // L
    default: return [1 - c, 1 - r, -1];      // B
  }
}
const FACELET_POS = new Array(54);
const FACELET_NORM = new Array(54);
const FACELET_BY_POS_NORM = new Map();
{
  for (let f = 0; f < 6; f++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
    const i = f * 9 + r * 3 + c;
    const p = faceletPos(f, r, c);
    FACELET_POS[i] = p;
    FACELET_NORM[i] = FACE_NORMAL[f];
    FACELET_BY_POS_NORM.set((p[0] + 1) + 3 * (p[1] + 1) + 9 * (p[2] + 1) + 27 * ((FACE_NORMAL[f][0] + 1) + 3 * (FACE_NORMAL[f][1] + 1) + 9 * (FACE_NORMAL[f][2] + 1)), i);
  }
}
function faceletAt(p, n) {
  return FACELET_BY_POS_NORM.get((p[0] + 1) + 3 * (p[1] + 1) + 9 * (p[2] + 1) + 27 * ((n[0] + 1) + 3 * (n[1] + 1) + 9 * (n[2] + 1)));
}
// A quarter turn about the +axis `axis` (0=x, 1=y, 2=z); s=+1 is +90 degrees (right-hand rule).
function rot90(v, axis, s) {
  const x = v[0], y = v[1], z = v[2];
  if (axis === 0) return s > 0 ? [x, -z, y] : [x, z, -y];
  if (axis === 1) return s > 0 ? [z, y, -x] : [-z, y, x];
  return s > 0 ? [-y, x, z] : [y, -x, z];
}
// Facelet permutation of the clockwise quarter turn of face f (seen from outside that face).
function faceTurnPerm(f) {
  const n = FACE_NORMAL[f];
  const axis = n[0] !== 0 ? 0 : n[1] !== 0 ? 1 : 2;
  const nSign = n[axis];
  const s = -nSign; // clockwise from outside = -90 degrees about the outward normal
  const perm = new Array(54);
  for (let i = 0; i < 54; i++) {
    const p = FACELET_POS[i];
    if (p[axis] !== nSign) { perm[i] = i; continue; }
    perm[i] = faceletAt(rot90(p, axis, s), rot90(FACELET_NORM[i], axis, s));
  }
  return perm;
}

// ---------------------------------------------------------------------------
// Cubie model. A state is {cp, co, ep, eo}: cp[i] is the corner cubie at
// position i, co its twist; ep/eo likewise for edges. Multiplication is the
// usual cubie product: (a * b) applies a first, then b.
// ---------------------------------------------------------------------------
const CORNER_HOME = new Array(54).fill(null); // facelet -> [corner position, slot]
const EDGE_HOME = new Array(54).fill(null);
for (let i = 0; i < 8; i++) for (let k = 0; k < 3; k++) CORNER_HOME[CORNER_FACELET[i][k]] = [i, k];
for (let i = 0; i < 12; i++) for (let k = 0; k < 2; k++) EDGE_HOME[EDGE_FACELET[i][k]] = [i, k];

// The cubie move a facelet permutation performs on the solved cube.
function moveFromPerm(perm) {
  const at = new Array(54); // at[j] = facelet that lands on j
  for (let i = 0; i < 54; i++) at[perm[i]] = i;
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let to = 0; to < 8; to++) {
    for (let k = 0; k < 3; k++) {
      const home = CORNER_HOME[at[CORNER_FACELET[to][k]]];
      cp[to] = home[0];
      if (home[1] === 0) co[to] = k;
    }
  }
  for (let to = 0; to < 12; to++) {
    for (let k = 0; k < 2; k++) {
      const home = EDGE_HOME[at[EDGE_FACELET[to][k]]];
      ep[to] = home[0];
      if (home[1] === 0) eo[to] = k;
    }
  }
  return { cp, co, ep, eo };
}
function multiply(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { const j = b.cp[i]; cp[i] = a.cp[j]; co[i] = (a.co[j] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const j = b.ep[i]; ep[i] = a.ep[j]; eo[i] = (a.eo[j] + b.eo[i]) % 2; }
  return { cp, co, ep, eo };
}
const IDENTITY = () => ({ cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] });

// The 18 moves: index = face * 3 + power (0 = quarter, 1 = half, 2 = counter-quarter).
const MOVES = new Array(18);
{
  for (let f = 0; f < 6; f++) {
    const q = moveFromPerm(faceTurnPerm(f));
    MOVES[f * 3] = q;
    MOVES[f * 3 + 1] = multiply(q, q);
    MOVES[f * 3 + 2] = multiply(MOVES[f * 3 + 1], q);
  }
}
function applyMoveInPlace(st, m) {
  const b = MOVES[m];
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { const j = b.cp[i]; cp[i] = st.cp[j]; co[i] = (st.co[j] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const j = b.ep[i]; ep[i] = st.ep[j]; eo[i] = (st.eo[j] + b.eo[i]) % 2; }
  st.cp = cp; st.co = co; st.ep = ep; st.eo = eo;
  return st;
}
function inverseOf(st) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[st.cp[i]] = i; co[st.cp[i]] = (3 - st.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[st.ep[i]] = i; eo[st.ep[i]] = st.eo[i]; }
  return { cp, co, ep, eo };
}

// Parse a 54-letter facelet string into a cubie state (input is generator-made, hence valid).
function fromFacelets(s) {
  const st = IDENTITY();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    const want = s[CORNER_FACELET[i][ori]] + s[CORNER_FACELET[i][(ori + 1) % 3]] + s[CORNER_FACELET[i][(ori + 2) % 3]];
    st.cp[i] = CORNER_COLOR.indexOf(want);
    st.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    const j = EDGE_COLOR.indexOf(a + b);
    if (j >= 0) { st.ep[i] = j; st.eo[i] = 0; } else { st.ep[i] = EDGE_COLOR.indexOf(b + a); st.eo[i] = 1; }
  }
  return st;
}

// ---------------------------------------------------------------------------
// Coordinates (Kociemba's): twist 0..2186, flip 0..2047, slice 0..494,
// corner permutation 0..40319, UD-edge permutation 0..40319, slice permutation 0..23.
// ---------------------------------------------------------------------------
const BINOM = [];
for (let n = 0; n <= 12; n++) { BINOM.push([]); for (let k = 0; k <= 12; k++) BINOM[n].push(k === 0 ? 1 : k > n ? 0 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]); }
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

function getTwist(co) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + co[i]; return t; }
function setTwist(t, co) { let sum = 0; for (let i = 6; i >= 0; i--) { co[i] = t % 3; sum += co[i]; t = (t / 3) | 0; } co[7] = (3 - (sum % 3)) % 3; }
function getFlip(eo) { let f = 0; for (let i = 0; i < 11; i++) f = f * 2 + eo[i]; return f; }
function setFlip(f, eo) { let sum = 0; for (let i = 10; i >= 0; i--) { eo[i] = f % 2; sum += eo[i]; f = (f / 2) | 0; } eo[11] = sum % 2; }
function getSlice(ep) { let rank = 0, k = 0; for (let i = 0; i < 12; i++) if (ep[i] >= 8) { k++; rank += BINOM[i][k]; } return rank; }
function setSlice(rank, ep) {
  const pos = [0, 0, 0, 0];
  for (let k = 4; k >= 1; k--) { let p = k === 4 ? 11 : pos[k] - 1; while (BINOM[p][k] > rank) p--; pos[k - 1] = p; rank -= BINOM[p][k]; }
  const inSlice = new Array(12).fill(false);
  for (const p of pos) inSlice[p] = true;
  let sc = 8, oc = 0;
  for (let i = 0; i < 12; i++) ep[i] = inSlice[i] ? sc++ : oc++;
}
const SLICE_SOLVED = getSlice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
function getPerm(a, n) { let code = 0; for (let i = 0; i < n - 1; i++) { let cnt = 0; for (let j = i + 1; j < n; j++) if (a[j] < a[i]) cnt++; code = code * (n - i) + cnt; } return code; }
function setPerm(code, n, a) {
  const avail = []; for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) { const f = FACT[n - 1 - i]; const idx = (code / f) | 0; code -= idx * f; a[i] = avail.splice(idx, 1)[0]; }
}
const getCornerPerm = (cp) => getPerm(cp, 8);
const getUDEdgePerm = (ep) => getPerm(ep.slice(0, 8), 8);
const getSlicePerm = (ep) => getPerm([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8], 4);

// ---------------------------------------------------------------------------
// Move tables per coordinate, generated from the cubie moves: first the six
// quarter turns by decode / apply / encode, then the half and counter turns
// by composing transitions (applying move a then move b maps coordinate c to
// Tb[Ta[c]]).
// ---------------------------------------------------------------------------
function buildMoveTable(size, decode, encode) {
  const table = new Uint16Array(size * 18);
  const st = IDENTITY();
  for (let c = 0; c < size; c++) {
    decode(c, st);
    for (let f = 0; f < 6; f++) {
      const cp = st.cp.slice(), co = st.co.slice(), ep = st.ep.slice(), eo = st.eo.slice();
      applyMoveInPlace(st, f * 3);
      table[c * 18 + f * 3] = encode(st);
      st.cp = cp; st.co = co; st.ep = ep; st.eo = eo;
    }
  }
  for (let c = 0; c < size; c++) for (let f = 0; f < 6; f++) {
    const t = table[c * 18 + f * 3];
    table[c * 18 + f * 3 + 1] = table[t * 18 + f * 3];
    table[c * 18 + f * 3 + 2] = table[table[c * 18 + f * 3 + 1] * 18 + f * 3];
  }
  return table;
}
// Move tables for the two coordinates that only exist inside the subgroup H (UD-edge
// permutation and slice permutation) cannot be built by composing quarter turns: a
// quarter turn leaves H, where the coordinate is meaningless. Build them directly
// for the ten phase-2 moves, which preserve H, so the transition is well defined.
function buildPhase2Table(size, decode, encode) {
  const table = new Uint16Array(size * 18);
  const st = IDENTITY();
  for (let c = 0; c < size; c++) {
    decode(c, st);
    const cp = st.cp.slice(), co = st.co.slice(), ep = st.ep.slice(), eo = st.eo.slice();
    for (const m of P2_MOVES) {
      applyMoveInPlace(st, m);
      table[c * 18 + m] = encode(st);
      st.cp = cp; st.co = co; st.ep = ep; st.eo = eo;
    }
  }
  return table;
}
let twistMove, flipMove, sliceMove, cornerPermMove, udEdgePermMove, slicePermMove;
let pruneTS, pruneFS, pruneCS, pruneES;
const ALL_MOVES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U U2 U' D D2 D' R2 F2 L2 B2

function bfsPrune(sizeA, sizeB, TA, TB, moves, a0, b0) {
  const dist = new Uint8Array(sizeA * sizeB).fill(255);
  const qA = new Int32Array(sizeA * sizeB), qB = new Int32Array(sizeA * sizeB);
  let head = 0, tail = 0;
  dist[a0 * sizeB + b0] = 0; qA[tail] = a0; qB[tail] = b0; tail++;
  while (head < tail) {
    const a = qA[head], b = qB[head]; head++;
    const d = dist[a * sizeB + b] + 1;
    const aBase = a * 18, bBase = b * 18;
    for (let i = 0; i < moves.length; i++) {
      const m = moves[i];
      const na = TA[aBase + m], nb = TB[bBase + m];
      const ni = na * sizeB + nb;
      if (dist[ni] === 255) { dist[ni] = d; qA[tail] = na; qB[tail] = nb; tail++; }
    }
  }
  return dist;
}

function initTables() {
  const scratchCo = new Array(8), scratchEo = new Array(12), scratchEp = new Array(12), scratchCp = new Array(8);
  twistMove = buildMoveTable(2187, (c, st) => setTwist(c, st.co), (st) => getTwist(st.co));
  flipMove = buildMoveTable(2048, (c, st) => setFlip(c, st.eo), (st) => getFlip(st.eo));
  sliceMove = buildMoveTable(495, (c, st) => setSlice(c, st.ep), (st) => getSlice(st.ep));
  cornerPermMove = buildMoveTable(40320, (c, st) => setPerm(c, 8, st.cp), (st) => getCornerPerm(st.cp));
  udEdgePermMove = buildPhase2Table(40320, (c, st) => { setPerm(c, 8, scratchCp); for (let i = 0; i < 8; i++) st.ep[i] = scratchCp[i]; for (let i = 8; i < 12; i++) st.ep[i] = i; }, (st) => getUDEdgePerm(st.ep));
  slicePermMove = buildPhase2Table(24, (c, st) => { setPerm(c, 4, scratchEp); for (let i = 0; i < 8; i++) st.ep[i] = i; for (let i = 0; i < 4; i++) st.ep[8 + i] = scratchEp[i] + 8; }, (st) => getSlicePerm(st.ep));
  void scratchCo; void scratchEo;
  pruneTS = bfsPrune(2187, 495, twistMove, sliceMove, ALL_MOVES, 0, SLICE_SOLVED);
  pruneFS = bfsPrune(2048, 495, flipMove, sliceMove, ALL_MOVES, 0, SLICE_SOLVED);
  pruneCS = bfsPrune(40320, 24, cornerPermMove, slicePermMove, P2_MOVES, 0, 0);
  pruneES = bfsPrune(40320, 24, udEdgePermMove, slicePermMove, P2_MOVES, 0, 0);
}

// ---------------------------------------------------------------------------
// Whole-cube rotations, used to choose which body axis plays the role of the
// phase-2 (U/D) axis. A rotation M acts on the facelet string by moving each
// sticker with its cubie and relabelling colours so the centres are home
// again; that is conjugation, so a solution of the rotated string maps back
// by applying M^-1 to each move's face.
// ---------------------------------------------------------------------------
function rotationStringMap(M) {
  // M: function on [x,y,z]. Returns {perm, relabel} on facelet strings.
  const perm = new Array(54);
  const relabel = new Array(6);
  for (let f = 0; f < 6; f++) {
    const n2 = M(FACE_NORMAL[f]);
    for (let g = 0; g < 6; g++) if (FACE_NORMAL[g][0] === n2[0] && FACE_NORMAL[g][1] === n2[1] && FACE_NORMAL[g][2] === n2[2]) relabel[f] = g;
  }
  for (let i = 0; i < 54; i++) perm[i] = faceletAt(M(FACELET_POS[i]), M(FACELET_NORM[i]));
  return { perm, relabel };
}
function rotateString(s, map) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[map.perm[i]] = FACES[map.relabel[FACES.indexOf(s[i])]];
  return out.join('');
}
// Face maps for bringing solution moves back: back[f'] = f with M^-1 normal(f') = normal(f)... 
// computed directly: a move on face f' of the rotated cube is the move on the face of the
// original cube whose centre the rotation carried onto f'.
function rotationFaceBack(M) {
  const back = new Array(6);
  for (let f = 0; f < 6; f++) {
    const n2 = M(FACE_NORMAL[f]); // original face f sits at rotated face:
    for (let g = 0; g < 6; g++) if (FACE_NORMAL[g][0] === n2[0] && FACE_NORMAL[g][1] === n2[1] && FACE_NORMAL[g][2] === n2[2]) back[g] = f;
  }
  return back;
}
const ROT_IDENTITY = { stringMap: null, faceBack: [0, 1, 2, 3, 4, 5] };
const ROT_Z = (() => { const M = (v) => rot90(v, 2, 1); return { stringMap: rotationStringMap(M), faceBack: rotationFaceBack(M) }; })();
const ROT_X = (() => { const M = (v) => rot90(v, 0, 1); return { stringMap: rotationStringMap(M), faceBack: rotationFaceBack(M) }; })();

// ---------------------------------------------------------------------------
// Search. Budgets are node counts only. `bound` is the total length to beat.
// ---------------------------------------------------------------------------
const TOTAL_NODE_BUDGET = 18000000;   // per cube, across all views
const PER_VIEW_NODE_BUDGET = 3000000;
let nodes = 0, stopAt = 0, aborted = false;
let bound = Infinity, bestLen = Infinity, bestSol = null;
const p1 = new Int32Array(40), p2 = new Int32Array(40);
const scratch = IDENTITY();

function tryPhase2(p1len) {
  const cp = getCornerPerm(scratch.cp), ep = getUDEdgePerm(scratch.ep), sp = getSlicePerm(scratch.ep);
  const lb2 = Math.max(pruneCS[cp * 24 + sp], pruneES[ep * 24 + sp]);
  const maxD2 = bound - 1 - p1len;
  if (lb2 > maxD2) return;
  for (let d2 = lb2; d2 <= maxD2; d2++) {
    // Phase 2's first move is not pruned against phase 1's last move: a same-face
    // pair across the boundary merges when the answer is simplified, and pruning
    // it here could hide the shortest combined sequence.
    const found = dfs2(cp, ep, sp, d2, -1, 0);
    if (found >= 0) {
      bestLen = p1len + found;
      bound = bestLen;
      bestSol = Array.from(p1.slice(0, p1len)).concat(Array.from(p2.slice(0, found)));
      return;
    }
    if (aborted) return;
  }
}
function dfs2(cp, ep, sp, depthLeft, lastFace, depth) {
  if (++nodes > stopAt) { aborted = true; return -1; }
  if (cp === 0 && ep === 0 && sp === 0) return depth;
  if (depthLeft === 0) return -1;
  const h = Math.max(pruneCS[cp * 24 + sp], pruneES[ep * 24 + sp]);
  if (h > depthLeft) return -1;
  for (let i = 0; i < P2_MOVES.length; i++) {
    const m = P2_MOVES[i], f = (m / 3) | 0;
    if (f === lastFace) continue;
    if (lastFace >= 0 && f % 3 === lastFace % 3 && f < lastFace) continue;
    p2[depth] = m;
    const r = dfs2(cornerPermMove[cp * 18 + m], udEdgePermMove[ep * 18 + m], slicePermMove[sp * 18 + m], depthLeft - 1, f, depth + 1);
    if (r >= 0) return r;
    if (aborted) return -1;
  }
  return -1;
}
function dfs1(twist, flip, slice, depthLeft, lastFace, depth, base) {
  if (++nodes > stopAt) { aborted = true; return; }
  if (twist === 0 && flip === 0 && slice === SLICE_SOLVED) {
    scratch.cp = base.cp.slice(); scratch.co = base.co.slice(); scratch.ep = base.ep.slice(); scratch.eo = base.eo.slice();
    for (let i = 0; i < depth; i++) applyMoveInPlace(scratch, p1[i]);
    tryPhase2(depth);
    if (aborted) return;
    // Do not stop here: phase-1 paths that pass through H and leave again end at
    // other H states whose phase 2 can be shorter, so keep searching this subtree.
  }
  if (depthLeft === 0) return;
  const h = Math.max(pruneTS[twist * 495 + slice], pruneFS[flip * 495 + slice]);
  if (h > depthLeft) return;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === lastFace) continue;
    if (lastFace >= 0 && f % 3 === lastFace % 3 && f < lastFace) continue;
    p1[depth] = m;
    dfs1(twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m], depthLeft - 1, f, depth + 1, base);
    if (aborted) return;
  }
}
function searchView(st) {
  const t0 = getTwist(st.co), f0 = getFlip(st.eo), s0 = getSlice(st.ep);
  const lb1 = Math.max(pruneTS[t0 * 495 + s0], pruneFS[f0 * 495 + s0]);
  if (bestLen === Infinity) {
    bound = 27; // first solution: anything of at most 26 moves
    for (let d1 = lb1; d1 <= 18 && bestLen === Infinity && !aborted; d1++) dfs1(t0, f0, s0, d1, -1, 0, st);
    if (bestLen === Infinity && !aborted) {
      bound = 31; // fallback, practically unreachable
      for (let d1 = lb1; d1 <= 22 && bestLen === Infinity && !aborted; d1++) dfs1(t0, f0, s0, d1, -1, 0, st);
    }
    bound = bestLen;
  }
  const cap = Math.min(16, bound - 2);
  for (let d1 = lb1; d1 <= cap && !aborted; d1++) dfs1(t0, f0, s0, d1, -1, 0, st);
}

function invertSequence(moves) {
  const invPow = [2, 1, 0];
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) out.push(moves[i] - (moves[i] % 3) + invPow[moves[i] % 3]);
  return out;
}
function simplify(moves) {
  const qOf = (m) => [1, 2, 3][m % 3];
  const powOf = [ -1, 0, 1, 2 ]; // quarter count -> power index
  let arr = moves.slice();
  for (;;) {
    let merged = false;
    for (let i = 0; i + 1 < arr.length; i++) {
      if (((arr[i] / 3) | 0) === ((arr[i + 1] / 3) | 0)) {
        const q = (qOf(arr[i]) + qOf(arr[i + 1])) % 4;
        const rep = q === 0 ? [] : [(((arr[i] / 3) | 0) * 3) + powOf[q]];
        arr = arr.slice(0, i).concat(rep, arr.slice(i + 2));
        merged = true;
        break;
      }
    }
    if (!merged) return arr;
  }
}

function solveCube(facelets) {
  nodes = 0; bestLen = Infinity; bestSol = null; bound = Infinity;
  const views = [];
  for (const rot of [ROT_IDENTITY, ROT_Z, ROT_X]) {
    const s2 = rot.stringMap === null ? facelets : rotateString(facelets, rot.stringMap);
    const st = fromFacelets(s2);
    views.push({ st, rot, inv: false });
    views.push({ st: inverseOf(st), rot, inv: true });
  }
  // Order: identity, identity-inverse, rotZ, rotZ-inverse, rotX, rotX-inverse.
  let winner = null;
  for (const v of views) {
    if (nodes >= TOTAL_NODE_BUDGET) break;
    aborted = false;
    stopAt = Math.min(TOTAL_NODE_BUDGET, nodes + PER_VIEW_NODE_BUDGET);
    const before = bestLen;
    searchView(v.st);
    if (bestLen < before) winner = { moves: bestSol, rot: v.rot, inv: v.inv };
    if (bestLen <= 14) break; // at the floor of what these instances can need
  }
  if (winner === null) throw new Error('no solution found');
  let moves = winner.moves;
  if (winner.inv) moves = invertSequence(moves);
  const fb = winner.rot.faceBack;
  moves = moves.map((m) => fb[(m / 3) | 0] * 3 + (m % 3));
  return simplify(moves);
}

const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

initTables();
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const sol = solveCube(facelets);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), sol.map(moveName).join(' ') + '\n');
}
