import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const POW2_256 = 2 ** 256;
const INV_2_256 = 2 ** -256;

interface Puzzle {
  W: number;
  H: number;
  N: number;
  clues: number[][];
  slack: Int32Array;
}

interface Buffers {
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  w0: Float64Array;
  w1: Float64Array;
  z0: Int32Array;
  s0: Int32Array;
  p0: Float64Array;
  z1: Int32Array;
  s1: Int32Array;
  p1: Float64Array;
  sfwd: Float64Array;
  sbwd: Float64Array;
  margZ0: Float64Array;
  margZ1: Float64Array;
  lineBuf: Uint8Array;
  lineOut: Uint8Array;
  extBuf: Float64Array;
  inQ: Uint8Array;
  heapIdx: Int32Array;
  heapKey: Float64Array;
  rowUnk: Int32Array;
  colUnk: Int32Array;
}

interface WorkState {
  work: number;
  maxWork: number;
}

interface BestState {
  determined: number;
  grid: Uint8Array;
  bpBelief: Float64Array | null;
}

interface Schedule {
  damp: number;
  frac: number;
  handoff: number;
  initIters: number;
  roundIters: number;
}

type LineStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';

const SCHEDULES: Schedule[] = [
  { damp: 0.50, frac: 0.030, handoff: 260, initIters: 25, roundIters: 8 },
  { damp: 0.50, frac: 0.040, handoff: 150, initIters: 25, roundIters: 8 },
  { damp: 0.35, frac: 0.020, handoff: 220, initIters: 30, roundIters: 10 },
  { damp: 0.65, frac: 0.020, handoff: 220, initIters: 30, roundIters: 10 },
  { damp: 0.45, frac: 0.015, handoff: 300, initIters: 35, roundIters: 10 },
];

function parseClue(s: string): number[] {
  const t = s.trim();
  return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split(/\r?\n/);
  const [W, H] = lines[0]!.trim().split(/\s+/).map(Number) as [number, number];
  const clues: number[][] = new Array(H + W);
  const slack = new Int32Array(H + W);
  for (let y = 0; y < H; y++) {
    const c = parseClue(lines[1 + y]!);
    clues[y] = c;
    let minLen = c.length === 0 ? 0 : c.length - 1;
    for (let j = 0; j < c.length; j++) minLen += c[j]!;
    slack[y] = W - minLen;
  }
  for (let x = 0; x < W; x++) {
    const c = parseClue(lines[1 + H + x]!);
    clues[H + x] = c;
    let minLen = c.length === 0 ? 0 : c.length - 1;
    for (let j = 0; j < c.length; j++) minLen += c[j]!;
    slack[H + x] = H - minLen;
  }
  return { W, H, N: W * H, clues, slack };
}

function createBuffers(W: number, H: number): Buffers {
  const M = Math.max(W, H);
  const W1max = M + 1;
  const maxK = (M >> 1) + 3;
  const dpSize = maxK * W1max;
  return {
    emptyBefore: new Int32Array(W1max),
    filledBefore: new Int32Array(W1max),
    fwd: new Uint8Array(dpSize),
    bwd: new Uint8Array(dpSize),
    canEmpty: new Uint8Array(M),
    fillMark: new Int32Array(W1max),
    w0: new Float64Array(M),
    w1: new Float64Array(M),
    z0: new Int32Array(W1max),
    s0: new Int32Array(W1max),
    p0: new Float64Array(W1max),
    z1: new Int32Array(W1max),
    s1: new Int32Array(W1max),
    p1: new Float64Array(W1max),
    sfwd: new Float64Array(dpSize),
    sbwd: new Float64Array(dpSize),
    margZ0: new Float64Array(M),
    margZ1: new Float64Array(M),
    lineBuf: new Uint8Array(M),
    lineOut: new Uint8Array(M),
    extBuf: new Float64Array(M),
    inQ: new Uint8Array(H + W),
    heapIdx: new Int32Array(H + W),
    heapKey: new Float64Array(H + W),
    rowUnk: new Int32Array(H),
    colUnk: new Int32Array(W),
  };
}

function readLine(puzzle: Puzzle, grid: Uint8Array, li: number, out: Uint8Array): { len: number; unk: number } {
  const { W, H } = puzzle;
  let unk = 0;
  if (li < H) {
    const base = li * W;
    for (let i = 0; i < W; i++) {
      const v = grid[base + i]!;
      out[i] = v;
      if (v === UNKNOWN) unk++;
    }
    return { len: W, unk };
  }
  const x = li - H;
  for (let i = 0; i < H; i++) {
    const v = grid[i * W + x]!;
    out[i] = v;
    if (v === UNKNOWN) unk++;
  }
  return { len: H, unk };
}

function checkFullLine(line: Uint8Array, len: number, clue: number[]): boolean {
  let ci = 0;
  let run = 0;
  for (let i = 0; i < len; i++) {
    const v = line[i]!;
    if (v === FILLED) {
      run++;
    } else {
      if (v === UNKNOWN) return false;
      if (run > 0) {
        if (ci >= clue.length || clue[ci] !== run) return false;
        ci++;
        run = 0;
      }
    }
  }
  if (run > 0) {
    if (ci >= clue.length || clue[ci] !== run) return false;
    ci++;
  }
  return ci === clue.length;
}

function verify(puzzle: Puzzle, grid: Uint8Array, buf: Buffers): boolean {
  const totalLines = puzzle.H + puzzle.W;
  for (let li = 0; li < totalLines; li++) {
    const { len, unk } = readLine(puzzle, grid, li, buf.lineBuf);
    if (unk > 0 || !checkFullLine(buf.lineBuf, len, puzzle.clues[li]!)) return false;
  }
  return true;
}

function solveLine(line: Uint8Array, len: number, clue: number[], out: Uint8Array, buf: Buffers): boolean {
  const k = clue.length;
  if (k === 0) {
    for (let i = 0; i < len; i++) {
      if (line[i] === FILLED) return false;
      out[i] = EMPTY;
    }
    return true;
  }
  let minLen = k - 1;
  for (let j = 0; j < k; j++) {
    const c = clue[j]!;
    if (c <= 0) return false;
    minLen += c;
  }
  if (minLen > len) return false;

  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = buf;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < len; i++) {
    const v = line[i]!;
    emptyBefore[i + 1] = emptyBefore[i]! + (v === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i]! + (v === FILLED ? 1 : 0);
  }

  const W1 = len + 1;
  for (let i = 0; i <= len; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const blk = clue[j - 1]!;
    const row = j * W1;
    const prevRow = (j - 1) * W1;
    fwd[row] = 0;
    for (let i = 1; i <= len; i++) {
      let ok = fwd[row + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - blk;
      if (!ok && s >= 0 && emptyBefore[i]! - emptyBefore[s]! === 0) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prevRow + s - 1] === 1;
      }
      fwd[row + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + len] !== 1) return false;

  const fAtL = filledBefore[len]!;
  const kRow = k * W1;
  for (let i = 0; i <= len; i++) bwd[kRow + i] = fAtL - filledBefore[i]! === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const blk = clue[j]!;
    const row = j * W1;
    const nextRow = (j + 1) * W1;
    bwd[row + len] = 0;
    for (let i = len - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[row + i + 1] === 1;
      const e = i + blk;
      if (!ok && e <= len && emptyBefore[e]! - emptyBefore[i]! === 0) {
        if (j === k - 1) ok = bwd[kRow + e] === 1;
        else ok = e < len && line[e] !== FILLED && bwd[nextRow + e + 1] === 1;
      }
      bwd[row + i] = ok ? 1 : 0;
    }
  }

  canEmpty.fill(0, 0, len);
  fillMark.fill(0, 0, len + 1);
  for (let c = 0; c < len; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W1 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }

  for (let j = 0; j < k; j++) {
    const blk = clue[j]!;
    const row = j * W1;
    const nextRow = (j + 1) * W1;
    for (let s = 0; s + blk <= len; s++) {
      const e = s + blk;
      if (emptyBefore[e]! - emptyBefore[s]! !== 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[row + s - 1] === 1;
      if (!left) continue;
      const right = j === k - 1 ? bwd[kRow + e] === 1 : e < len && line[e] !== FILLED && bwd[nextRow + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }

  let run = 0;
  for (let c = 0; c < len; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function lineSolve(
  puzzle: Puzzle,
  grid: Uint8Array,
  ws: WorkState,
  limit: number,
  initDirty: number[] | null,
  buf: Buffers
): LineStatus {
  const { W, H, clues, slack } = puzzle;
  const totalLines = H + W;
  const { inQ, heapIdx, heapKey, lineBuf, lineOut } = buf;
  inQ.fill(0);
  let heapSize = 0;

  const pushLine = (li: number, unk: number): void => {
    if (inQ[li]) return;
    inQ[li] = 1;
    const sk = slack[li]! < 0 ? 0 : slack[li]!;
    const key = (unk * 65536 + sk) * 65536 + li;
    let pos = heapSize++;
    while (pos > 0) {
      const parent = (pos - 1) >> 1;
      if (heapKey[parent]! <= key) break;
      heapIdx[pos] = heapIdx[parent]!;
      heapKey[pos] = heapKey[parent]!;
      pos = parent;
    }
    heapIdx[pos] = li;
    heapKey[pos] = key;
  };

  const popLine = (): number => {
    const top = heapIdx[0]!;
    inQ[top] = 0;
    heapSize--;
    if (heapSize > 0) {
      const idx = heapIdx[heapSize]!;
      const key = heapKey[heapSize]!;
      let pos = 0;
      while (true) {
        const left = (pos << 1) + 1;
        if (left >= heapSize) break;
        const right = left + 1;
        const bestChild = right < heapSize && heapKey[right]! < heapKey[left]! ? right : left;
        if (key <= heapKey[bestChild]!) break;
        heapIdx[pos] = heapIdx[bestChild]!;
        heapKey[pos] = heapKey[bestChild]!;
        pos = bestChild;
      }
      heapIdx[pos] = idx;
      heapKey[pos] = key;
    }
    return top;
  };

  const countLineUnk = (li: number): number => {
    let unk = 0;
    if (li < H) {
      const base = li * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) unk++;
    } else {
      const x = li - H;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unk++;
    }
    return unk;
  };

  if (initDirty === null) {
    for (let li = 0; li < totalLines; li++) pushLine(li, countLineUnk(li));
  } else {
    for (let i = 0; i < initDirty.length; i++) {
      const li = initDirty[i]!;
      pushLine(li, countLineUnk(li));
    }
  }

  while (heapSize > 0) {
    const li = popLine();
    const { len, unk } = readLine(puzzle, grid, li, lineBuf);
    if (unk === 0) {
      if (!checkFullLine(lineBuf, len, clues[li]!)) return 'contradiction';
      continue;
    }
    if (ws.work >= limit) return 'budget';
    ws.work++;
    if (!solveLine(lineBuf, len, clues[li]!, lineOut, buf)) return 'contradiction';

    if (li < H) {
      const base = li * W;
      for (let x = 0; x < W; x++) {
        const nv = lineOut[x]!;
        if (nv !== lineBuf[x]) {
          grid[base + x] = nv;
          pushLine(H + x, countLineUnk(H + x));
        }
      }
    } else {
      const x = li - H;
      for (let y = 0; y < H; y++) {
        const nv = lineOut[y]!;
        if (nv !== lineBuf[y]) {
          grid[y * W + x] = nv;
          pushLine(y, countLineUnk(y));
        }
      }
    }
  }

  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verify(puzzle, grid, buf) ? 'solved' : 'contradiction';
}

function countUnknown(grid: Uint8Array): number {
  let unk = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
  return unk;
}

function updateBest(best: BestState, grid: Uint8Array, bpBelief: Float64Array | null): void {
  const det = grid.length - countUnknown(grid);
  if (det > best.determined) {
    best.determined = det;
    best.grid.set(grid);
    if (bpBelief !== null) {
      if (best.bpBelief === null) best.bpBelief = new Float64Array(grid.length);
      best.bpBelief.set(bpBelief);
    } else {
      best.bpBelief = null;
    }
  } else if (det === best.determined && bpBelief !== null) {
    if (best.bpBelief === null) best.bpBelief = new Float64Array(grid.length);
    best.bpBelief.set(bpBelief);
  }
}

function softLineMarginal(
  line: Uint8Array,
  len: number,
  clue: number[],
  ext: Float64Array | null,
  buf: Buffers
): number {
  const k = clue.length;
  const { w0, w1, z0, s0, p0, z1, s1, p1, sfwd, sbwd, margZ0, margZ1 } = buf;

  z0[0] = 0;
  s0[0] = 0;
  p0[0] = 1;
  z1[0] = 0;
  s1[0] = 0;
  p1[0] = 1;

  for (let i = 0; i < len; i++) {
    const v = line[i]!;
    let a0: number;
    let a1: number;
    if (v === FILLED) {
      a0 = 0;
      a1 = 1;
    } else if (v === EMPTY) {
      a0 = 1;
      a1 = 0;
    } else if (ext === null) {
      a0 = 1;
      a1 = 1;
    } else {
      let e = ext[i]!;
      if (e > 8) e = 8;
      else if (e < -8) e = -8;
      a1 = 1 / (1 + Math.exp(-e));
      a0 = 1 - a1;
    }
    w0[i] = a0;
    w1[i] = a1;

    if (a0 === 0) {
      z0[i + 1] = z0[i]! + 1;
      s0[i + 1] = s0[i]!;
      p0[i + 1] = p0[i]!;
    } else {
      let vp = p0[i]! * a0;
      let sc = s0[i]!;
      if (vp < 1e-100) {
        vp *= POW2_256;
        sc++;
      }
      z0[i + 1] = z0[i]!;
      s0[i + 1] = sc;
      p0[i + 1] = vp;
    }

    if (a1 === 0) {
      z1[i + 1] = z1[i]! + 1;
      s1[i + 1] = s1[i]!;
      p1[i + 1] = p1[i]!;
    } else {
      let vp = p1[i]! * a1;
      let sc = s1[i]!;
      if (vp < 1e-100) {
        vp *= POW2_256;
        sc++;
      }
      z1[i + 1] = z1[i]!;
      s1[i + 1] = sc;
      p1[i + 1] = vp;
    }
  }

  const prod0 = (a: number, b: number): number => {
    if (z0[b] !== z0[a]) return 0;
    let val = p0[b]! / p0[a]!;
    for (let t = s0[b]! - s0[a]!; t > 0; t--) val *= INV_2_256;
    return val;
  };

  const prod1 = (a: number, b: number): number => {
    if (z1[b] !== z1[a]) return 0;
    let val = p1[b]! / p1[a]!;
    for (let t = s1[b]! - s1[a]!; t > 0; t--) val *= INV_2_256;
    return val;
  };

  if (k === 0) {
    const totalE = prod0(0, len);
    if (!(totalE > 0)) return 0;
    for (let i = 0; i < len; i++) {
      margZ0[i] = totalE;
      margZ1[i] = 0;
    }
    return totalE;
  }

  let minLen = k - 1;
  for (let j = 0; j < k; j++) {
    const c = clue[j]!;
    if (c <= 0) return 0;
    minLen += c;
  }
  if (minLen > len) return 0;

  const W1 = len + 1;
  sfwd[0] = 1;
  for (let i = 1; i <= len; i++) sfwd[i] = sfwd[i - 1]! * w0[i - 1]!;
  for (let j = 1; j <= k; j++) {
    const blk = clue[j - 1]!;
    const row = j * W1;
    const prevRow = (j - 1) * W1;
    sfwd[row] = 0;
    for (let i = 1; i <= len; i++) {
      let acc = sfwd[row + i - 1]! * w0[i - 1]!;
      const s = i - blk;
      if (s >= 0 && z1[i] === z1[s]) {
        const blkW = prod1(s, i);
        if (j === 1) acc += sfwd[s]! * blkW;
        else if (s >= 1) acc += sfwd[prevRow + s - 1]! * w0[s - 1]! * blkW;
      }
      sfwd[row + i] = acc;
    }
  }
  const Z = sfwd[k * W1 + len]!;
  if (!(Z > 0)) return 0;

  const kRow = k * W1;
  sbwd[kRow + len] = 1;
  for (let i = len - 1; i >= 0; i--) sbwd[kRow + i] = sbwd[kRow + i + 1]! * w0[i]!;
  for (let j = k - 1; j >= 0; j--) {
    const blk = clue[j]!;
    const row = j * W1;
    const nextRow = (j + 1) * W1;
    sbwd[row + len] = 0;
    for (let i = len - 1; i >= 0; i--) {
      let acc = w0[i]! * sbwd[row + i + 1]!;
      const e = i + blk;
      if (e <= len && z1[e] === z1[i]) {
        const blkW = prod1(i, e);
        if (j === k - 1) acc += blkW * sbwd[kRow + e]!;
        else if (e < len) acc += blkW * w0[e]! * sbwd[nextRow + e + 1]!;
      }
      sbwd[row + i] = acc;
    }
  }

  margZ0.fill(0, 0, len);
  margZ1.fill(0, 0, len);
  for (let c = 0; c < len; c++) {
    const wc0 = w0[c]!;
    if (wc0 === 0) continue;
    let sum = 0;
    for (let j = 0; j <= k; j++) sum += sfwd[j * W1 + c]! * sbwd[j * W1 + c + 1]!;
    margZ0[c] = wc0 * sum;
  }

  for (let j = 0; j < k; j++) {
    const blk = clue[j]!;
    const row = j * W1;
    const nextRow = (j + 1) * W1;
    for (let s = 0; s + blk <= len; s++) {
      const e = s + blk;
      if (z1[e] !== z1[s]) continue;
      const left = j === 0 ? sfwd[s]! : s >= 1 ? sfwd[row + s - 1]! * w0[s - 1]! : 0;
      if (left === 0) continue;
      const right = j === k - 1 ? sbwd[kRow + e]! : e < len ? w0[e]! * sbwd[nextRow + e + 1]! : 0;
      if (right === 0) continue;
      const w = left * prod1(s, e) * right;
      if (w > 0) for (let c = s; c < e; c++) margZ1[c]! += w;
    }
  }

  return Z;
}

function countLineFwd(line: Uint8Array, len: number, clue: number[], buf: Buffers): number {
  const k = clue.length;
  if (k === 0) {
    for (let i = 0; i < len; i++) if (line[i] === FILLED) return 0;
    return 1;
  }
  let minLen = k - 1;
  for (let j = 0; j < k; j++) {
    const c = clue[j]!;
    if (c <= 0) return 0;
    minLen += c;
  }
  if (minLen > len) return 0;

  const { emptyBefore, filledBefore, sfwd } = buf;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < len; i++) {
    const v = line[i]!;
    emptyBefore[i + 1] = emptyBefore[i]! + (v === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i]! + (v === FILLED ? 1 : 0);
  }

  const W1 = len + 1;
  for (let i = 0; i <= len; i++) sfwd[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const blk = clue[j - 1]!;
    const row = j * W1;
    const prevRow = (j - 1) * W1;
    sfwd[row] = 0;
    for (let i = 1; i <= len; i++) {
      let acc = line[i - 1] !== FILLED ? sfwd[row + i - 1]! : 0;
      const s = i - blk;
      if (s >= 0 && emptyBefore[i]! - emptyBefore[s]! === 0) {
        if (j === 1) acc += sfwd[s]!;
        else if (s >= 1 && line[s - 1] !== FILLED) acc += sfwd[prevRow + s - 1]!;
      }
      sfwd[row + i] = acc;
    }
  }
  return sfwd[k * W1 + len]!;
}

function selectMRVOrthoBranch(
  puzzle: Puzzle,
  grid: Uint8Array,
  ws: WorkState,
  buf: Buffers
): { contradiction: boolean; cell: number; firstVal: number } {
  const { W, H, clues } = puzzle;
  const { lineBuf } = buf;
  const totalLines = H + W;
  let bestLi = -1;
  let bestTotal = Infinity;
  let bestUnk = Infinity;
  let fwdCalls = 0;

  for (let li = 0; li < totalLines; li++) {
    const { len, unk } = readLine(puzzle, grid, li, lineBuf);
    if (unk === 0) continue;
    fwdCalls++;
    const total = countLineFwd(lineBuf, len, clues[li]!, buf);
    if (!(total > 0)) {
      ws.work += (fwdCalls + 3) >> 2;
      return { contradiction: true, cell: -1, firstVal: FILLED };
    }
    if (total < bestTotal || (total === bestTotal && (unk < bestUnk || (unk === bestUnk && li < bestLi)))) {
      bestTotal = total;
      bestUnk = unk;
      bestLi = li;
    }
  }
  ws.work += (fwdCalls + 3) >> 2;

  if (bestLi < 0) return { contradiction: true, cell: -1, firstVal: FILLED };

  const { len: mLen } = readLine(puzzle, grid, bestLi, lineBuf);
  ws.work++;
  const zLine = softLineMarginal(lineBuf, mLen, clues[bestLi]!, null, buf);
  if (!(zLine > 0)) return { contradiction: true, cell: -1, firstVal: FILLED };

  const lineProb = new Float64Array(mLen);
  const unkIndices: number[] = [];
  for (let i = 0; i < mLen; i++) {
    lineProb[i] = buf.margZ1[i]! / zLine;
    if (lineBuf[i] === UNKNOWN) unkIndices.push(i);
  }

  let bestCell = -1;
  let bestScore = -1;
  let bestVal = FILLED;

  for (let u = 0; u < unkIndices.length; u++) {
    const i = unkIndices[u]!;
    const cell = bestLi < H ? bestLi * W + i : i * W + (bestLi - H);
    const orthoLi = bestLi < H ? H + i : i;
    const orthoPos = bestLi < H ? bestLi : bestLi - H;

    const { len: oLen } = readLine(puzzle, grid, orthoLi, lineBuf);
    ws.work++;
    const zOrtho = softLineMarginal(lineBuf, oLen, clues[orthoLi]!, null, buf);
    if (!(zOrtho > 0)) return { contradiction: true, cell: -1, firstVal: FILLED };
    const poRaw = buf.margZ1[orthoPos]! / zOrtho;

    let pl = lineProb[i]!;
    let po = poRaw;
    if (pl < 1e-9) pl = 1e-9;
    else if (pl > 1 - 1e-9) pl = 1 - 1e-9;
    if (po < 1e-9) po = 1e-9;
    else if (po > 1 - 1e-9) po = 1 - 1e-9;

    const odds = (pl * po) / ((1 - pl) * (1 - po));
    const score = odds >= 1 ? odds : 1 / odds;
    if (score > bestScore || (score === bestScore && cell < bestCell)) {
      bestScore = score;
      bestCell = cell;
      bestVal = odds >= 1 ? FILLED : EMPTY;
    }
  }

  return { contradiction: false, cell: bestCell, firstVal: bestVal };
}

function probe(
  puzzle: Puzzle,
  grid: Uint8Array,
  ws: WorkState,
  limit: number,
  buf: Buffers,
  best: BestState
): LineStatus {
  const { W, H, N } = puzzle;
  const { rowUnk, colUnk } = buf;

  const r0 = lineSolve(puzzle, grid, ws, limit, null, buf);
  if (r0 === 'solved') {
    updateBest(best, grid, null);
    return 'solved';
  }
  if (r0 !== 'stuck') {
    if (r0 === 'budget') updateBest(best, grid, null);
    return r0;
  }
  updateBest(best, grid, null);

  for (let moved = true; moved; ) {
    moved = false;
    rowUnk.fill(0);
    colUnk.fill(0);
    const cells: number[] = [];
    for (let y = 0; y < H; y++) {
      const base = y * W;
      for (let x = 0; x < W; x++) {
        const c = base + x;
        if (grid[c] === UNKNOWN) {
          rowUnk[y]!++;
          colUnk[x]!++;
          cells.push(c);
        }
      }
    }
    if (cells.length === 0) break;

    cells.sort((a, b) => {
      const ya = (a / W) | 0;
      const xa = a % W;
      const yb = (b / W) | 0;
      const xb = b % W;
      const sa = rowUnk[ya]! + colUnk[xa]!;
      const sb = rowUnk[yb]! + colUnk[xb]!;
      if (sa !== sb) return sa - sb;
      const ma = rowUnk[ya]! < colUnk[xa]! ? rowUnk[ya]! : colUnk[xa]!;
      const mb = rowUnk[yb]! < colUnk[xb]! ? rowUnk[yb]! : colUnk[xb]!;
      if (ma !== mb) return ma - mb;
      return a - b;
    });

    for (let ci = 0; ci < cells.length; ci++) {
      const cell = cells[ci]!;
      if (grid[cell] !== UNKNOWN) continue;
      if (ws.work >= limit) return 'budget';

      const y = (cell / W) | 0;
      const x = cell % W;
      const dirtyCell = [y, H + x];

      const gA = grid.slice();
      gA[cell] = FILLED;
      const rA = lineSolve(puzzle, gA, ws, limit, dirtyCell, buf);
      if (rA === 'solved') {
        grid.set(gA);
        updateBest(best, grid, null);
        return 'solved';
      }
      if (rA === 'budget') return 'budget';

      const gB = grid.slice();
      gB[cell] = EMPTY;
      const rB = lineSolve(puzzle, gB, ws, limit, dirtyCell, buf);
      if (rB === 'budget') return 'budget';
      if (rB === 'solved') {
        grid.set(gB);
        updateBest(best, grid, null);
        return 'solved';
      }
      if (rA === 'contradiction' && rB === 'contradiction') return 'contradiction';

      let changed = false;
      if (rA === 'contradiction') {
        grid.set(gB);
        updateBest(best, grid, null);
        changed = true;
      } else if (rB === 'contradiction') {
        grid.set(gA);
        updateBest(best, grid, null);
        changed = true;
      } else {
        const dirty: number[] = [];
        for (let i = 0; i < N; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i]!;
            dirty.push((i / W) | 0, H + (i % W));
            changed = true;
          }
        }
        if (changed) {
          const r = lineSolve(puzzle, grid, ws, limit, dirty, buf);
          if (r === 'solved') {
            updateBest(best, grid, null);
            return 'solved';
          }
          if (r === 'contradiction' || r === 'budget') {
            if (r === 'budget') updateBest(best, grid, null);
            return r;
          }
          updateBest(best, grid, null);
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

function stage2Search(
  puzzle: Puzzle,
  grid: Uint8Array,
  ws: WorkState,
  limit: number,
  probeCap: number,
  buf: Buffers,
  best: BestState
): LineStatus {
  const { W, H } = puzzle;
  const pLim = Math.min(limit, ws.work + probeCap);
  const pr = probe(puzzle, grid, ws, pLim, buf, best);
  if (pr === 'solved' || pr === 'contradiction') return pr;
  if (ws.work >= limit) return 'budget';

  const dfs = (cur: Uint8Array, lastCell: number): LineStatus => {
    if (ws.work >= limit) return 'budget';
    if (lastCell >= 0) {
      const y = (lastCell / W) | 0;
      const x = lastCell % W;
      const st = lineSolve(puzzle, cur, ws, limit, [y, H + x], buf);
      if (st === 'solved') {
        grid.set(cur);
        updateBest(best, grid, null);
        return 'solved';
      }
      if (st === 'contradiction' || st === 'budget') return st;
      updateBest(best, cur, null);
    }

    const br = selectMRVOrthoBranch(puzzle, cur, ws, buf);
    if (br.contradiction || br.cell < 0) return 'contradiction';

    const vals = br.firstVal === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (let vi = 0; vi < 2; vi++) {
      if (ws.work >= limit) return 'budget';
      const next = cur.slice();
      next[br.cell] = vals[vi]!;
      const res = dfs(next, br.cell);
      if (res === 'solved' || res === 'budget') return res;
    }
    return 'contradiction';
  };

  return dfs(grid, -1);
}

function runBPStage3(
  puzzle: Puzzle,
  initGrid: Uint8Array,
  ws: WorkState,
  buf: Buffers,
  best: BestState
): Uint8Array | null {
  const { W, H, N, clues } = puzzle;
  const { lineBuf, extBuf, margZ0, margZ1 } = buf;

  const tryRollbacks = (checkpoints: Uint8Array[], fromIdx: number): Uint8Array | null => {
    for (let ci = fromIdx; ci >= 0 && ws.work < ws.maxWork; ci--) {
      const cg = checkpoints[ci]!.slice();
      const lim = Math.min(ws.maxWork, ws.work + 75_000);
      const r = stage2Search(puzzle, cg, ws, lim, 60_000, buf, best);
      if (r === 'solved') return cg;
    }
    return null;
  };

  for (let si = 0; si < SCHEDULES.length && ws.work < ws.maxWork; si++) {
    const sched = SCHEDULES[si]!;
    const grid = initGrid.slice();
    const mR2C = new Float64Array(N);
    const mC2R = new Float64Array(N);
    const bpBelief = new Float64Array(N);
    const checkpoints: Uint8Array[] = [];
    let round = 0;

    while (ws.work < ws.maxWork) {
      const unk = countUnknown(grid);
      if (unk === 0) {
        if (verify(puzzle, grid, buf)) {
          updateBest(best, grid, null);
          return grid;
        }
        const rb = tryRollbacks(checkpoints, checkpoints.length - 1);
        if (rb !== null) return rb;
        break;
      }

      if (unk <= 350 && checkpoints.length < 6) {
        checkpoints.push(grid.slice());
      }

      if (unk <= sched.handoff) {
        const lim = Math.min(ws.maxWork, ws.work + 75_000);
        const r = stage2Search(puzzle, grid, ws, lim, 60_000, buf, best);
        if (r === 'solved') return grid;
        const rb = tryRollbacks(checkpoints, checkpoints.length - 2);
        if (rb !== null) return rb;
        break;
      }

      const maxIters = round === 0 ? sched.initIters : sched.roundIters;
      let contradiction = false;

      for (let iter = 0; iter < maxIters && ws.work < ws.maxWork; iter++) {
        let maxDiff = 0;

        for (let y = 0; y < H; y++) {
          const base = y * W;
          let lineUnk = 0;
          for (let x = 0; x < W; x++) {
            const idx = base + x;
            const v = grid[idx]!;
            lineBuf[x] = v;
            extBuf[x] = mC2R[idx]!;
            if (v === UNKNOWN) lineUnk++;
          }
          if (lineUnk === 0) continue;
          if (ws.work >= ws.maxWork) break;
          ws.work++;
          const Z = softLineMarginal(lineBuf, W, clues[y]!, extBuf, buf);
          if (!(Z > 0)) {
            contradiction = true;
            break;
          }
          for (let x = 0; x < W; x++) {
            if (lineBuf[x] !== UNKNOWN) continue;
            const idx = base + x;
            const z1v = margZ1[x]!;
            const z0v = margZ0[x]!;
            if (z1v <= 0 && z0v <= 0) {
              contradiction = true;
              break;
            }
            let raw: number;
            if (z1v <= 0) raw = -8;
            else if (z0v <= 0) raw = 8;
            else {
              raw = Math.log(z1v) - Math.log(z0v) - extBuf[x]!;
              if (raw > 8) raw = 8;
              else if (raw < -8) raw = -8;
            }
            const oldM = mR2C[idx]!;
            const newM = sched.damp * raw + (1 - sched.damp) * oldM;
            const diff = Math.abs(newM - oldM);
            if (diff > maxDiff) maxDiff = diff;
            mR2C[idx] = newM;
          }
          if (contradiction) break;
        }
        if (contradiction || ws.work >= ws.maxWork) break;

        for (let x = 0; x < W; x++) {
          let lineUnk = 0;
          for (let y = 0; y < H; y++) {
            const idx = y * W + x;
            const v = grid[idx]!;
            lineBuf[y] = v;
            extBuf[y] = mR2C[idx]!;
            if (v === UNKNOWN) lineUnk++;
          }
          if (lineUnk === 0) continue;
          if (ws.work >= ws.maxWork) break;
          ws.work++;
          const Z = softLineMarginal(lineBuf, H, clues[H + x]!, extBuf, buf);
          if (!(Z > 0)) {
            contradiction = true;
            break;
          }
          for (let y = 0; y < H; y++) {
            if (lineBuf[y] !== UNKNOWN) continue;
            const idx = y * W + x;
            const z1v = margZ1[y]!;
            const z0v = margZ0[y]!;
            if (z1v <= 0 && z0v <= 0) {
              contradiction = true;
              break;
            }
            let raw: number;
            if (z1v <= 0) raw = -8;
            else if (z0v <= 0) raw = 8;
            else {
              raw = Math.log(z1v) - Math.log(z0v) - extBuf[y]!;
              if (raw > 8) raw = 8;
              else if (raw < -8) raw = -8;
            }
            const oldM = mC2R[idx]!;
            const newM = sched.damp * raw + (1 - sched.damp) * oldM;
            const diff = Math.abs(newM - oldM);
            if (diff > maxDiff) maxDiff = diff;
            mC2R[idx] = newM;
          }
          if (contradiction) break;
        }
        if (contradiction || maxDiff < 1e-4) break;
      }

      const unkCells: number[] = [];
      for (let i = 0; i < N; i++) {
        if (grid[i] === UNKNOWN) {
          bpBelief[i] = mR2C[i]! + mC2R[i]!;
          unkCells.push(i);
        } else {
          bpBelief[i] = grid[i] === FILLED ? 8 : -8;
        }
      }
      updateBest(best, grid, bpBelief);

      if (contradiction) {
        const rb = tryRollbacks(checkpoints, checkpoints.length - 1);
        if (rb !== null) return rb;
        break;
      }
      if (ws.work >= ws.maxWork) break;

      unkCells.sort((a, b) => {
        const d = Math.abs(bpBelief[b]!) - Math.abs(bpBelief[a]!);
        return d !== 0 ? d : a - b;
      });
      const batch = Math.max(1, Math.ceil(unkCells.length * sched.frac));
      const dirty: number[] = [];
      for (let t = 0; t < batch; t++) {
        const c = unkCells[t]!;
        grid[c] = bpBelief[c]! >= 0 ? FILLED : EMPTY;
        dirty.push((c / W) | 0, H + (c % W));
      }

      const ls = lineSolve(puzzle, grid, ws, ws.maxWork, dirty, buf);
      if (ls === 'solved') {
        updateBest(best, grid, null);
        return grid;
      }
      if (ls === 'contradiction') {
        const rb = tryRollbacks(checkpoints, checkpoints.length - 1);
        if (rb !== null) return rb;
        break;
      }
      if (ls === 'budget') {
        updateBest(best, grid, bpBelief);
        break;
      }
      updateBest(best, grid, bpBelief);
      round++;
    }
  }

  return null;
}

function finalizeFallback(puzzle: Puzzle, best: BestState, buf: Buffers): Uint8Array {
  const { W, H, N, clues } = puzzle;
  const out = best.grid.slice();
  if (countUnknown(out) === 0) return out;

  if (best.bpBelief !== null) {
    for (let i = 0; i < N; i++) {
      if (out[i] === UNKNOWN) out[i] = best.bpBelief[i]! >= 0 ? FILLED : EMPTY;
    }
    return out;
  }

  const score = new Float64Array(N);
  const totalLines = H + W;
  for (let li = 0; li < totalLines; li++) {
    const { len, unk } = readLine(puzzle, out, li, buf.lineBuf);
    if (unk === 0) continue;
    const Z = softLineMarginal(buf.lineBuf, len, clues[li]!, null, buf);
    if (!(Z > 0)) continue;
    for (let i = 0; i < len; i++) {
      if (buf.lineBuf[i] === UNKNOWN) {
        const cell = li < H ? li * W + i : i * W + (li - H);
        score[cell]! += buf.margZ1[i]! / Z - 0.5;
      }
    }
  }
  for (let i = 0; i < N; i++) {
    if (out[i] === UNKNOWN) out[i] = score[i]! > 0 ? FILLED : EMPTY;
  }
  return out;
}

function solvePuzzle(puzzle: Puzzle): Uint8Array {
  const { W, H, N } = puzzle;
  const buf = createBuffers(W, H);
  const grid = new Uint8Array(N);
  const maxWork = N <= 900 ? 150_000 : 60_000 + 80 * N;
  const ws: WorkState = { work: 0, maxWork };
  const best: BestState = { determined: 0, grid: new Uint8Array(N), bpBelief: null };

  const r1 = lineSolve(puzzle, grid, ws, ws.maxWork, null, buf);
  if (r1 === 'solved') return grid;
  if (r1 === 'contradiction' || r1 === 'budget') {
    updateBest(best, grid, null);
    return finalizeFallback(puzzle, best, buf);
  }
  updateBest(best, grid, null);

  const unk = countUnknown(grid);
  if (unk <= 350) {
    const r2 = stage2Search(puzzle, grid, ws, ws.maxWork, 60_000, buf, best);
    if (r2 === 'solved') return grid;
    return finalizeFallback(puzzle, best, buf);
  }

  if (N <= 900) {
    const stage2Lim = Math.min(ws.maxWork, ws.work + 150_000);
    const g2 = grid.slice();
    const r2 = stage2Search(puzzle, g2, ws, stage2Lim, 50_000, buf, best);
    if (r2 === 'solved') return g2;
    if (r2 === 'contradiction') return finalizeFallback(puzzle, best, buf);
    if (countUnknown(g2) <= 350) return finalizeFallback(puzzle, best, buf);
    // Escalate sparse/hard <=30x30 budget hit with unk > 350 to Stage 3 BP
    ws.maxWork = Math.max(ws.maxWork, ws.work + 120_000);
    const bpSol = runBPStage3(puzzle, g2, ws, buf, best);
    if (bpSol !== null) return bpSol;
    return finalizeFallback(puzzle, best, buf);
  }

  const bpSol = runBPStage3(puzzle, grid, ws, buf, best);
  if (bpSol !== null) return bpSol;
  return finalizeFallback(puzzle, best, buf);
}

function formatGrid(grid: Uint8Array, W: number, H: number): string {
  const rows: string[] = new Array(H);
  for (let y = 0; y < H; y++) {
    let row = '';
    const base = y * W;
    for (let x = 0; x < W; x++) row += grid[base + x] === FILLED ? '#' : '.';
    rows[y] = row;
  }
  return rows.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));

  for (const id of ids) {
    const puzzlePath = join(inputDir, id, 'puzzle.txt');
    if (!existsSync(puzzlePath)) continue;
    const text = readFileSync(puzzlePath, 'utf8');
    const puzzle = parsePuzzle(text);
    const solved = solvePuzzle(puzzle);
    const outDir = join(outputDir, id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, 'solution.txt'), formatGrid(solved, puzzle.W, puzzle.H), 'utf8');
  }
}

main();
