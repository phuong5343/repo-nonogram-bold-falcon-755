// Falcon nonogram solver - bold-falcon-755 entry for nonogram-solver-01-run-20261202.
//
// Design, written fresh for this entry:
//  * Exact line solving by forward/backward DP over block placements: every cell
//    all consistent placements agree on is forced; a line with no placement is a
//    contradiction. Lines are re-solved from a work queue until a fixed point.
//  * Failed-literal probing: each unknown cell is tried both ways under
//    propagation; a value that contradicts is ruled out and the other fixed.
//  * Depth-first search branching on whole placements of the most constrained
//    line (fewest unknown cells), with propagation after every guess; a
//    single-cell branch is the fallback when a line has too many placements.
//  * Every budget is a deterministic work count (probe tries, DFS nodes): no
//    clock reads, no randomness, no environment-dependent behaviour, so the
//    program is reproducible run to run.
//  * If a puzzle resists the budgets, the best partial grid is still answered
//    with unknown cells empty, so every instance gets a well-formed answer file.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

/** Enumerate a line's placements only while there are at most this many. */
const MAX_PLACEMENTS = 384;
/** Failed-literal probe tries allowed per puzzle, scaled by its size. */
const PROBE_TRIES_PER_CELL = 2;
/** Probe tries with no fix at all before probing is abandoned for a puzzle. */
const PROBE_DRY_SPELL = 1500;
/** DFS nodes allowed per puzzle: a base allowance plus a per-cell allowance. */
const DFS_NODES_BASE = 4000;
const DFS_NODES_PER_CELL = 2;
interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const raw = text.split('\n');
  const head = raw[0].trim().split(/\s+/);
  const width = Number(head[0]);
  const height = Number(head[1]);
  const clue = (line: string | undefined): number[] => {
    const t = (line ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(raw[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(raw[1 + height + x]));
  return { width, height, rows, cols };
}

class NonogramSolver {
  private w: number;
  private h: number;
  private rows: number[][];
  private cols: number[][];
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private cnt: Uint32Array;
  private preF: Int32Array;
  private preE: Int32Array;
  private lineBuf: Int8Array;
  private forcedBuf: Int8Array;
  private fillMark: Int32Array;
  private queue: number[];
  private inQueue: Uint8Array;
  private nodes: number;

  constructor(puzzle: Puzzle) {
    this.w = puzzle.width;
    this.h = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    const maxLen = Math.max(puzzle.width, puzzle.height);
    let maxBlocks = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) {
      if (c.length > maxBlocks) maxBlocks = c.length;
    }
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.cnt = new Uint32Array((maxBlocks + 1) * (maxLen + 1));
    this.preF = new Int32Array(maxLen + 1);
    this.preE = new Int32Array(maxLen + 1);
    this.lineBuf = new Int8Array(maxLen);
    this.forcedBuf = new Int8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
    this.queue = [];
    this.inQueue = new Uint8Array(puzzle.width + puzzle.height);
    this.nodes = 0;
  }

  /**
   * Fill the forward/backward feasibility tables for one line against its clue.
   * fwd[j][i]: blocks 0..j-1 fit in the prefix [0, i). bwd[j][i]: blocks j..k-1
   * fit in the suffix [i, L). Answers false when no placement fits at all.
   * The tables live in reusable scratch buffers; entries the recurrences never
   * write (fwd[j][0] and bwd[j][L] for j < k) are zeroed explicitly, because a
   * stale value from an earlier, longer line would read as feasible.
   */
  private buildDP(line: Int8Array, clue: number[]): boolean {
    const L = line.length;
    const k = clue.length;
    const preF = this.preF;
    const preE = this.preE;
    preF[0] = 0;
    preE[0] = 0;
    for (let i = 0; i < L; i++) {
      preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
      preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const fwd = this.fwd;
    const bwd = this.bwd;
    const SF = L + 1;
    const SB = L + 2;
    for (let i = 0; i <= L; i++) fwd[i] = preF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      fwd[j * SF] = 0;
      const len = clue[j - 1];
      const base = j * SF;
      const prev = (j - 1) * SF;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
        const s = i - len;
        if (ok === 0 && s >= 0 && preE[i] - preE[s] === 0) {
          if (j === 1) {
            if (fwd[s] === 1) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
            ok = 1;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * SF + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * SB + i] = preF[L] - preF[i] === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * SB + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * SB;
      const next = (j + 1) * SB;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
        const e = i + len;
        if (ok === 0 && e <= L && preE[e] - preE[i] === 0) {
          if (j === k - 1) {
            if (bwd[k * SB + e] === 1) ok = 1;
          } else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) {
            ok = 1;
          }
        }
        bwd[base + i] = ok;
      }
    }
    return true;
  }

  /**
   * One line solved exactly. Writes FILLED/EMPTY into `forced` for cells every
   * consistent placement agrees on (0 elsewhere) and answers false on a
   * contradiction. A cell is empty-able when some split of the blocks puts it
   * between block j-1 and block j; fill-able cells are found by sweeping a
   * difference array over every feasible block start (prefix feasible before
   * it, suffix feasible after it), which is O(blocks x length) instead of
   * re-testing every block against every cell.
   */
  private lineForced(line: Int8Array, clue: number[], forced: Int8Array): boolean {
    if (!this.buildDP(line, clue)) return false;
    const L = line.length;
    const k = clue.length;
    const SF = L + 1;
    const SB = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const fillMark = this.fillMark;
    fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (this.preE[s + len] - this.preE[s] !== 0) continue;
        const leftOk =
          j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * SF + s - 1] === 1;
        if (!leftOk) continue;
        const e = s + len;
        const rightOk =
          j === k - 1
            ? bwd[k * SB + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * SB + e + 1] === 1;
        if (!rightOk) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      forced[c] = 0;
      if (line[c] !== UNKNOWN) continue;
      const canF = run > 0;
      let canE = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * SF + c] === 1 && bwd[j * SB + c + 1] === 1) {
          canE = 1;
          break;
        }
      }
      if (canE === 0 && !canF) return false;
      if (canE === 0) forced[c] = FILLED;
      else if (!canF) forced[c] = EMPTY;
    }
    return true;
  }

  /** Count a line's consistent placements, capped at cap + 1 (a sentinel). */
  private countPlacements(line: Int8Array, clue: number[], cap: number): number {
    if (!this.buildDP(line, clue)) return 0;
    const L = line.length;
    const k = clue.length;
    const SF = L + 1;
    const cnt = this.cnt;
    for (let i = 0; i <= L; i++) cnt[i] = this.preF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      cnt[j * SF] = 0;
      const len = clue[j - 1];
      const base = j * SF;
      const prev = (j - 1) * SF;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += cnt[base + i - 1];
        const s = i - len;
        if (s >= 0 && this.preE[i] - this.preE[s] === 0) {
          if (j === 1) v += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
        }
        cnt[base + i] = v > cap ? cap + 1 : v;
      }
    }
    return cnt[k * SF + L];
  }

  /** List every consistent placement of a line (FILLED/EMPTY arrays), or null. */
  private enumeratePlacements(line: Int8Array, clue: number[], limit: number): Int8Array[] | null {
    if (!this.buildDP(line, clue)) return null;
    const L = line.length;
    const k = clue.length;
    const SF = L + 1;
    const SB = L + 2;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const out: Int8Array[] = [];
    const starts: number[] = new Array(k).fill(0);
    const rec = (j: number, minStart: number): void => {
      if (out.length >= limit) return;
      if (j === k) {
        const p = new Int8Array(L).fill(EMPTY);
        for (let b = 0; b < k; b++) {
          const s = starts[b];
          for (let c = s; c < s + clue[b]; c++) p[c] = FILLED;
        }
        out.push(p);
        return;
      }
      const len = clue[j];
      let rest = 0;
      for (let b = j + 1; b < k; b++) rest += clue[b] + 1;
      const maxStart = L - len - rest;
      for (let s = minStart; s <= maxStart; s++) {
        if (this.preE[s + len] - this.preE[s] !== 0) continue;
        const leftOk =
          j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * SF + s - 1] === 1;
        if (!leftOk) continue;
        const e = s + len;
        const rightOk =
          j === k - 1
            ? bwd[k * SB + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * SB + e + 1] === 1;
        if (!rightOk) continue;
        starts[j] = s;
        rec(j + 1, e + 1);
        if (out.length >= limit) return;
      }
    };
    rec(0, 0);
    return out;
  }

  /**
   * Line solving to a fixed point over a work queue. `seeds` are the lines
   * known to have changed (a single cell's row and column for a probe trial);
   * with no seeds every line is seeded, as on the first pass. Returns 0 on a
   * contradiction, 1 when stuck with unknown cells left, 2 when solved.
   * Seeding matters: a probe trial must re-solve only the lines its cell can
   * affect, not the whole grid, or probing costs a full sweep per trial.
   */
  private propagate(grid: Int8Array, seeds?: number[]): number {
    const total = this.w + this.h;
    this.inQueue.fill(0);
    this.queue.length = 0;
    const seedList = seeds ?? Array.from({ length: total }, (_, i) => i);
    for (const id of seedList) {
      if (this.inQueue[id] === 0) {
        this.queue.push(id);
        this.inQueue[id] = 1;
      }
    }
    const mark = (id: number): void => {
      if (this.inQueue[id] === 0) {
        this.inQueue[id] = 1;
        this.queue.push(id);
      }
    };
    while (this.queue.length > 0) {
      const id = this.queue.pop() as number;
      this.inQueue[id] = 0;
      let clue: number[];
      let len: number;
      if (id < this.h) {
        clue = this.rows[id];
        len = this.w;
        this.lineBuf.set(grid.subarray(id * this.w, (id + 1) * this.w));
      } else {
        const x = id - this.h;
        clue = this.cols[x];
        len = this.h;
        for (let y = 0; y < this.h; y++) this.lineBuf[y] = grid[y * this.w + x];
      }
      const line = this.lineBuf.subarray(0, len);
      const forced = this.forcedBuf.subarray(0, len);
      if (!this.lineForced(line, clue, forced)) return 0;
      for (let c = 0; c < len; c++) {
        const v = forced[c];
        if (v === 0) continue;
        const y = id < this.h ? id : c;
        const x = id < this.h ? c : id - this.h;
        const gi = y * this.w + x;
        if (grid[gi] === UNKNOWN) {
          grid[gi] = v;
          mark(y);
          mark(this.h + x);
        } else if (grid[gi] !== v) {
          return 0;
        }
      }
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return 1;
    }
    return 2;
  }

  /**
   * Failed-literal probing: try each unknown cell both ways under propagation.
   * A value that contradicts is ruled out and the other value is fixed, then
   * the scan restarts. Stops when a full pass fixes nothing or the try budget
   * (a deterministic work count) runs out. Returns 0 on a contradiction.
   * A dry spell ends probing early: on puzzles where probing cannot bite, the
   * first fifteen hundred tries fix nothing, and the remaining thousands of
   * tries would only burn the run's wall budget for the same answer; on
   * puzzles where probing does bite, fixes come thick from the start.
   */
  private probe(grid: Int8Array, tryBudget: number): number {
    let tries = 0;
    let sinceFix = 0;
    let changed = true;
    while (changed) {
      changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        if (tries >= tryBudget || sinceFix >= PROBE_DRY_SPELL) return 1;
        const t1 = grid.slice();
        t1[i] = FILLED;
        tries++;
        sinceFix++;
        const y1 = Math.floor(i / this.w);
        const x1 = i - y1 * this.w;
        if (this.propagate(t1, [y1, this.h + x1]) === 0) {
          grid[i] = EMPTY;
          if (this.propagate(grid, [y1, this.h + x1]) === 0) return 0;
          changed = true;
          sinceFix = 0;
          break;
        }
        if (tries >= tryBudget || sinceFix >= PROBE_DRY_SPELL) return 1;
        const t2 = grid.slice();
        t2[i] = EMPTY;
        tries++;
        sinceFix++;
        if (this.propagate(t2, [y1, this.h + x1]) === 0) {
          grid[i] = FILLED;
          if (this.propagate(grid, [y1, this.h + x1]) === 0) return 0;
          changed = true;
          sinceFix = 0;
          break;
        }
      }
    }
    return 1;
  }

  /** Apply a whole-line placement; answers the flat indexes of cells it changed. */
  private applyLine(grid: Int8Array, kind: number, idx: number, placement: Int8Array): number[] {
    const changed: number[] = [];
    if (kind === 0) {
      for (let c = 0; c < placement.length; c++) {
        const gi = idx * this.w + c;
        if (grid[gi] === UNKNOWN) {
          grid[gi] = placement[c];
          changed.push(gi);
        }
      }
    } else {
      for (let c = 0; c < placement.length; c++) {
        const gi = c * this.w + idx;
        if (grid[gi] === UNKNOWN) {
          grid[gi] = placement[c];
          changed.push(gi);
        }
      }
    }
    return changed;
  }

  /** Lines a set of changed cells can affect: their rows and columns. */
  private seedsFor(changed: number[], lineId: number): number[] {
    const seeds = [lineId];
    for (const gi of changed) {
      const y = Math.floor(gi / this.w);
      seeds.push(y, this.h + (gi - y * this.w));
    }
    return seeds;
  }

  /** Depth-first search over whole-line placements, propagation after each guess. */
  private dfs(grid: Int8Array, nodeBudget: number, seeds?: number[]): boolean {
    this.nodes++;
    if (this.nodes > nodeBudget) return false;
    const st = this.propagate(grid, seeds);
    if (st === 0) return false;
    if (st === 2) return true;
    let bestKind = 0;
    let bestIdx = 0;
    let bestUnknown = Infinity;
    for (let y = 0; y < this.h; y++) {
      let u = 0;
      const base = y * this.w;
      for (let x = 0; x < this.w; x++) if (grid[base + x] === UNKNOWN) u++;
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        bestKind = 0;
        bestIdx = y;
      }
    }
    for (let x = 0; x < this.w; x++) {
      let u = 0;
      for (let y = 0; y < this.h; y++) if (grid[y * this.w + x] === UNKNOWN) u++;
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        bestKind = 1;
        bestIdx = x;
      }
    }
    const L = bestKind === 0 ? this.w : this.h;
    const clue = bestKind === 0 ? this.rows[bestIdx] : this.cols[bestIdx];
    const line = new Int8Array(L);
    if (bestKind === 0) {
      line.set(grid.subarray(bestIdx * this.w, (bestIdx + 1) * this.w));
    } else {
      for (let y = 0; y < this.h; y++) line[y] = grid[y * this.w + bestIdx];
    }
    const count = this.countPlacements(line, clue, MAX_PLACEMENTS + 1);
    if (count === 0) return false;
    if (count <= MAX_PLACEMENTS) {
      const placements = this.enumeratePlacements(line, clue, MAX_PLACEMENTS);
      if (placements === null) return false;
      for (const p of placements) {
        const next = grid.slice();
        const changed = this.applyLine(next, bestKind, bestIdx, p);
        const lineId = bestKind === 0 ? bestIdx : this.h + bestIdx;
        if (this.dfs(next, nodeBudget, this.seedsFor(changed, lineId))) {
          grid.set(next);
          return true;
        }
        if (this.nodes > nodeBudget) return false;
      }
      return false;
    }
    let cell = -1;
    for (let c = 0; c < L; c++) {
      if (line[c] === UNKNOWN) {
        cell = c;
        break;
      }
    }
    const gi = bestKind === 0 ? bestIdx * this.w + cell : cell * this.w + bestIdx;
    const gy = Math.floor(gi / this.w);
    const gx = gi - gy * this.w;
    for (const v of [FILLED, EMPTY]) {
      const next = grid.slice();
      next[gi] = v;
      if (this.dfs(next, nodeBudget, [gy, this.h + gx])) {
        grid.set(next);
        return true;
      }
      if (this.nodes > nodeBudget) return false;
    }
    return false;
  }

  /**
   * DFS node budget by puzzle size. Small puzzles settle in a handful of
   * nodes, so a generous cap costs nothing. Mid-size puzzles get the largest
   * allowance: they are the ones a deeper search can still crack. The big
   * 60-70 puzzles hold thousands of unknowns after propagation and a blind
   * search will not finish them inside the run's wall budget, so they get a
   * token allowance only and the program moves on instead of burning the
   * whole 60 seconds on one lost puzzle.
   */
  private dfsBudget(cells: number): number {
    if (cells <= 1200) return 20000;
    if (cells <= 2500) return 3000;
    return 1000;
  }

  solve(): Int8Array {
    const cells = this.w * this.h;
    const grid = new Int8Array(cells);
    const dbg = process.env.MAKEFUN_DEBUG === '1';
    const unknowns = (): number => {
      let u = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
      return u;
    };
    if (this.propagate(grid) !== 1) return grid;
    if (dbg) console.error(`[dbg] ${this.w}x${this.h} after line-solve unknowns=${unknowns()}`);
    const tryBudget = PROBE_TRIES_PER_CELL * cells;
    if (this.probe(grid, tryBudget) === 0) return grid;
    if (dbg) console.error(`[dbg] after probe unknowns=${unknowns()} nodes=${this.nodes}`);
    if (this.propagate(grid) === 2) return grid;
    this.nodes = 0;
    const nodeBudget = this.dfsBudget(cells);
    const ok = this.dfs(grid, nodeBudget);
    if (dbg) console.error(`[dbg] dfs ok=${ok} nodes=${this.nodes} unknowns=${unknowns()}`);
    return grid;
  }
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) {
      line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(line);
  }
  return out.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT).sort()) {
  try {
    const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
    const solver = new NonogramSolver(puzzle);
    const grid = solver.solve();
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
  } catch {
    // Never leave an instance unanswered: fall back to an all-empty grid.
    try {
      const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
      const rows: string[] = [];
      for (let y = 0; y < puzzle.height; y++) rows.push('.'.repeat(puzzle.width));
      mkdirSync(join(OUTPUT, id), { recursive: true });
      writeFileSync(join(OUTPUT, id, 'solution.txt'), rows.join('\n') + '\n');
    } catch {
      // Nothing more can be done for this instance.
    }
  }
}
