use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rustc_hash::FxHashMap;

const MAX_UNIGRAM_SCAN: usize = 96;
const MAX_TRIGRAM_SCAN: usize = 32;

#[inline(always)]
fn fast_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn pack_trigram(t_m2: u32, t_m1: u32, t_0: u32) -> u64 {
    ((t_m2 as u64 & 0x1F_FFFF) << 42)
        | ((t_m1 as u64 & 0x1F_FFFF) << 21)
        | (t_0 as u64 & 0x1F_FFFF)
}

#[inline(always)]
fn softmax4(log_w: &[f32; 4]) -> [f32; 4] {
    let m = log_w[0].max(log_w[1]).max(log_w[2]).max(log_w[3]);
    let e0 = (log_w[0] - m).exp();
    let e1 = (log_w[1] - m).exp();
    let e2 = (log_w[2] - m).exp();
    let e3 = (log_w[3] - m).exp();
    let s = (e0 + e1 + e2 + e3).max(1e-12);
    [e0 / s, e1 / s, e2 / s, e3 / s]
}

/// Cached sparse expert states for the trailing micro-block of a chunk,
/// enabling strictly causal end-of-chunk Sequential BMA weight updates
/// after target token NLL evaluation completes.
struct TailStepState {
    one_minus_lam: f32,
    scale_c: f32,
    scale_a: f32,
    denom_c: f32,
    denom_a: f32,
    lam_sem: f32,
    sem_map: FxHashMap<u32, f32>,
    lcs_map: FxHashMap<u32, (f32, f32)>,
}

/// Zero-backpropagation Rust ephemeral memory core (`PyO3` + `FxHashMap` O(1) inverted index).
///
/// Upgraded in v0.3 for O(1) latency & bounded memory on 100K-1M+ token infinite streams:
/// 1. Clock-LRU active vocabulary recycling (`max_act = 4096`) so brand-new tokens at
///    step 100,000+ continuously acquire fast-weight columns without growing VRAM.
/// 2. Bounded `MAX_UNIGRAM_SCAN` posting scan + exact 64-bit `trigram_index` so stopword
///    frequency never causes O(N^2) slowdown while rare 3-token identifiers from step 0
///    are retrieved in O(1) hash time 100,000+ tokens later.
/// 3. Consensus-gated semantic kNN + Pitman-Yor Gini discounting + Sequential BMA.
#[pyclass]
pub struct RustEphemeralCore {
    vocab_size: usize,
    max_act: usize,
    micro_len: usize,
    py_alpha_cons: f32,
    py_alpha_aggr: f32,
    decay_rate: f32,
    bma_eta: f32,

    // Active document vocabulary tracker + Clock-LRU state
    tok_to_act: Vec<i32>,
    active_ids: Vec<i64>,
    ref_bits: Vec<u8>,
    clock_hand: usize,

    // O(1) unigram + 64-bit 3-gram inverted-index episodic token memory
    past_tokens: Vec<u32>,
    pos_index: FxHashMap<u32, Vec<u32>>,
    trigram_index: FxHashMap<u64, Vec<u32>>,

    // Online 4-expert causal Sequential Bayesian Model Averaging (Sequential BMA)
    expert_log_w: [f32; 4],
    tail_states: Vec<TailStepState>,
}

#[pymethods]
impl RustEphemeralCore {
    #[new]
    #[pyo3(signature = (vocab_size, max_act=4096, micro_len=64, py_alpha_cons=2.6, py_alpha_aggr=1.25, recency_half_life=2500.0, bma_eta=0.28))]
    pub fn new(
        vocab_size: usize,
        max_act: usize,
        micro_len: usize,
        py_alpha_cons: f32,
        py_alpha_aggr: f32,
        recency_half_life: f32,
        bma_eta: f32,
    ) -> Self {
        let decay_rate = std::f32::consts::LN_2 / recency_half_life.max(50.0);
        let mut core = Self {
            vocab_size,
            max_act,
            micro_len,
            py_alpha_cons,
            py_alpha_aggr,
            decay_rate,
            bma_eta,
            tok_to_act: vec![-1; vocab_size],
            active_ids: Vec::with_capacity(max_act),
            ref_bits: Vec::with_capacity(max_act),
            clock_hand: 0,
            past_tokens: Vec::with_capacity(8192),
            pos_index: FxHashMap::default(),
            trigram_index: FxHashMap::default(),
            expert_log_w: [
                0.15_f32.ln(),
                0.20_f32.ln(),
                0.38_f32.ln(),
                0.27_f32.ln(),
            ],
            tail_states: Vec::with_capacity(micro_len),
        };
        core.reset();
        core
    }

    /// Resets all document-local ephemeral memory state in O(M_act) time at session boundaries.
    pub fn reset(&mut self) {
        for &tid in &self.active_ids {
            let idx = tid as usize;
            if idx < self.tok_to_act.len() {
                self.tok_to_act[idx] = -1;
            }
        }
        self.active_ids.clear();
        self.ref_bits.clear();
        self.clock_hand = 0;
        self.past_tokens.clear();
        self.pos_index.clear();
        self.trigram_index.clear();
        self.expert_log_w = [
            0.15_f32.ln(),
            0.20_f32.ln(),
            0.38_f32.ln(),
            0.27_f32.ln(),
        ];
        self.tail_states.clear();
    }

    pub fn active_count(&self) -> usize {
        self.active_ids.len()
    }

    pub fn past_len(&self) -> usize {
        self.past_tokens.len()
    }

    pub fn cpu_ram_bytes(&self) -> usize {
        let past_b = self.past_tokens.capacity() * std::mem::size_of::<u32>();
        let act_b = self.tok_to_act.capacity() * std::mem::size_of::<i32>()
            + self.active_ids.capacity() * std::mem::size_of::<i64>();
        let idx_b = self.pos_index.len() * 32 + self.trigram_index.len() * 32 + self.past_tokens.len() * 8;
        past_b + act_b + idx_b
    }

    pub fn get_active_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.active_ids.clone().into_pyarray(py)
    }

    /// Backward-compatible non-evicting active-vocabulary mapper (`M_act <= max_act`).
    pub fn register_and_map_tokens<'py>(
        &mut self,
        py: Python<'py>,
        y_blk: PyReadonlyArray1<'py, i64>,
    ) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>) {
        let y_slice = y_blk.as_slice().expect("y_blk must be contiguous");
        let mut local_y = Vec::with_capacity(y_slice.len());

        for &tok_i64 in y_slice {
            let tok_u = tok_i64 as usize;
            if tok_u < self.vocab_size {
                let mut loc = self.tok_to_act[tok_u];
                if loc >= 0 {
                    self.ref_bits[loc as usize] = 1;
                } else if self.active_ids.len() < self.max_act {
                    loc = self.active_ids.len() as i32;
                    self.tok_to_act[tok_u] = loc;
                    self.active_ids.push(tok_i64);
                    self.ref_bits.push(1);
                }
                local_y.push(loc as i64);
            } else {
                local_y.push(-1);
            }
        }

        (
            self.active_ids.clone().into_pyarray(py),
            local_y.into_pyarray(py),
        )
    }

    /// Clock-LRU active-vocabulary mapper for 100K+ token infinite streams.
    /// When `active_ids.len() == max_act`, recycles the oldest unreferenced slot in O(1)
    /// amortized time and returns `(active_ids, local_y, recycled_cols, recycled_new_tokens)`.
    pub fn register_and_map_tokens_lru<'py>(
        &mut self,
        py: Python<'py>,
        y_blk: PyReadonlyArray1<'py, i64>,
    ) -> (
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
    ) {
        let y_slice = y_blk.as_slice().expect("y_blk must be contiguous");
        let mut local_y = Vec::with_capacity(y_slice.len());
        let mut evicted_cols: Vec<i64> = Vec::new();
        let mut evicted_new_toks: Vec<i64> = Vec::new();

        for &tok_i64 in y_slice {
            let tok_u = tok_i64 as usize;
            if tok_u < self.vocab_size {
                let mut loc = self.tok_to_act[tok_u];
                if loc >= 0 {
                    self.ref_bits[loc as usize] = 1;
                } else if self.active_ids.len() < self.max_act {
                    loc = self.active_ids.len() as i32;
                    self.tok_to_act[tok_u] = loc;
                    self.active_ids.push(tok_i64);
                    self.ref_bits.push(1);
                } else if self.max_act > 0 {
                    // Second-chance Clock sweep
                    loop {
                        let slot = self.clock_hand;
                        self.clock_hand = (self.clock_hand + 1) % self.max_act;
                        if self.ref_bits[slot] == 1 {
                            self.ref_bits[slot] = 0;
                        } else {
                            let old_tok = self.active_ids[slot] as usize;
                            if old_tok < self.tok_to_act.len() {
                                self.tok_to_act[old_tok] = -1;
                            }
                            self.active_ids[slot] = tok_i64;
                            self.tok_to_act[tok_u] = slot as i32;
                            self.ref_bits[slot] = 1;
                            loc = slot as i32;
                            evicted_cols.push(slot as i64);
                            evicted_new_toks.push(tok_i64);
                            break;
                        }
                    }
                }
                local_y.push(loc as i64);
            } else {
                local_y.push(-1);
            }
        }

        (
            self.active_ids.clone().into_pyarray(py),
            local_y.into_pyarray(py),
            evicted_cols.into_pyarray(py),
            evicted_new_toks.into_pyarray(py),
        )
    }

    /// Executes strictly causal (`s < g`) O(1) hash-indexed `1, 2, 3, 5`-token suffix
    /// Pitman-Yor + Semantic kNN + Sequential BMA fusion using ONLY input tokens `x_curr`
    /// and causal similarity summaries.
    #[allow(clippy::too_many_arguments)]
    pub fn fuse_chunk<'py>(
        &mut self,
        py: Python<'py>,
        x_curr: PyReadonlyArray1<'py, i64>,
        h_base_bits: PyReadonlyArray1<'py, f32>,
        top_sim: PyReadonlyArray2<'py, f32>,
        top_cand_pos: PyReadonlyArray2<'py, i64>,
        p_base_next_x: PyReadonlyArray1<'py, f32>,
        use_bma: bool,
    ) -> (
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f32>>,
    ) {
        let x_sl = x_curr.as_slice().expect("x_curr must be contiguous");
        let h_sl = h_base_bits.as_slice().expect("h_base_bits must be contiguous");
        let p_next_sl = p_base_next_x.as_slice().expect("p_base_next_x must be contiguous");
        let sim_arr = top_sim.as_array();
        let pos_arr = top_cand_pos.as_array();

        let t_len = x_sl.len();
        let k_sem = sim_arr.shape()[1];
        let n_past = self.past_tokens.len();

        let x_u32: Vec<u32> = x_sl.iter().map(|&v| v as u32).collect();

        let get_tok = |u: usize, past: &[u32], cur: &[u32]| -> u32 {
            if u < past.len() {
                past[u]
            } else {
                cur[u - past.len()]
            }
        };

        let mut beta_out = vec![1.0_f32; t_len];
        let mut sp_rows: Vec<i64> = Vec::with_capacity(t_len * 24);
        let mut sp_toks: Vec<i64> = Vec::with_capacity(t_len * 24);
        let mut sp_probs: Vec<f32> = Vec::with_capacity(t_len * 24);

        let mut intra_index: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        self.tail_states.clear();

        let n_cand_total = (n_past + t_len).saturating_sub(1);
        if n_cand_total == 0 {
            return (
                beta_out.into_pyarray(py),
                sp_rows.into_pyarray(py),
                sp_toks.into_pyarray(py),
                sp_probs.into_pyarray(py),
            );
        }

        let m_step = self.micro_len.max(1);
        let mut block_ll = [0.0_f32; 4];
        let mut block_count = 0usize;

        for t in 0..t_len {
            let g = n_past + t;
            let tok_q = x_u32[t];

            // --- 1. Expert 1: Multi-layer Consensus Semantic kNN ---
            let mut sem_map: FxHashMap<u32, f32> = FxHashMap::default();
            let mut max_sim = -1e9_f32;
            if g > 0 && k_sem > 0 {
                for j in 0..k_sem {
                    let sv = sim_arr[[t, j]];
                    if sv > max_sim {
                        max_sim = sv;
                    }
                }
            }

            let lam_sem = if max_sim > -1e5 {
                let mut w_sum = 0.0_f32;
                let mut temp_ws = [0.0_f32; 64];
                let k_lim = k_sem.min(64);
                for j in 0..k_lim {
                    let sv = sim_arr[[t, j]];
                    let c_pos = pos_arr[[t, j]];
                    if sv > -1e5 && c_pos >= 0 && (c_pos as usize) < g {
                        let w = ((sv - max_sim) * 22.0).exp();
                        temp_ws[j] = w;
                        w_sum += w;
                    }
                }
                if w_sum > 1e-12 {
                    let mut consensus = 0.0_f32;
                    for j in 0..k_lim {
                        let w = temp_ws[j];
                        if w > 0.0 {
                            let c_pos = pos_arr[[t, j]] as usize;
                            let v_tok = get_tok(c_pos + 1, &self.past_tokens, &x_u32);
                            let wn = w / w_sum;
                            let entry = sem_map.entry(v_tok).or_insert(0.0);
                            *entry += wn;
                            if *entry > consensus {
                                consensus = *entry;
                            }
                        }
                    }
                    0.38 * fast_sigmoid(24.0 * (max_sim - 0.72)) * (0.30 + 0.70 * consensus)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let one_minus_lam = 1.0 - lam_sem;

            // --- 2. Experts 2 & 3: O(1) Bounded Unigram + Long-Range 3-Gram LCS Pitman-Yor ---
            let mut lcs_map: FxHashMap<u32, (f32, f32)> = FxHashMap::default();
            let mut n_tot_c = 0.0_f32;
            let mut n_tot_a = 0.0_f32;

            let mut process_candidate = |s: usize, long_range_floor: bool| {
                let dist = (g - s) as f32;
                let mut rec = (-self.decay_rate * dist).exp();
                let m2 = g >= 1
                    && s >= 1
                    && get_tok(g - 1, &self.past_tokens, &x_u32)
                        == get_tok(s - 1, &self.past_tokens, &x_u32);
                let m3 = m2
                    && g >= 2
                    && s >= 2
                    && get_tok(g - 2, &self.past_tokens, &x_u32)
                        == get_tok(s - 2, &self.past_tokens, &x_u32);
                let m5 = m3
                    && g >= 4
                    && s >= 4
                    && get_tok(g - 3, &self.past_tokens, &x_u32)
                        == get_tok(s - 3, &self.past_tokens, &x_u32)
                    && get_tok(g - 4, &self.past_tokens, &x_u32)
                        == get_tok(s - 4, &self.past_tokens, &x_u32);

                if long_range_floor && m3 {
                    rec = rec.max(0.22);
                }

                let mut wc = 0.18_f32;
                let mut wa = 0.35_f32;
                if m2 {
                    wc += 0.85;
                    wa += 1.50;
                }
                if m3 {
                    wc += 2.20;
                    wa += 3.80;
                }
                if m5 {
                    wc += 4.50;
                    wa += 7.50;
                }
                wc *= rec;
                wa *= rec;

                let v_next = get_tok(s + 1, &self.past_tokens, &x_u32);
                let ent = lcs_map.entry(v_next).or_insert((0.0, 0.0));
                ent.0 += wc;
                ent.1 += wa;
                n_tot_c += wc;
                n_tot_a += wa;
            };

            let mut unigram_min_pos: usize = 0;
            if let Some(past_hits) = self.pos_index.get(&tok_q) {
                let start_idx = past_hits.len().saturating_sub(MAX_UNIGRAM_SCAN);
                if start_idx > 0 {
                    unigram_min_pos = past_hits[start_idx] as usize;
                }
                for &s_u32 in &past_hits[start_idx..] {
                    let s = s_u32 as usize;
                    if s < g {
                        process_candidate(s, unigram_min_pos > 0);
                    }
                }
            }

            // Long-range O(1) 3-gram index lookup for positions older than `unigram_min_pos`
            if unigram_min_pos > 0 && g >= 2 {
                let t_m1 = get_tok(g - 1, &self.past_tokens, &x_u32);
                let t_m2 = get_tok(g - 2, &self.past_tokens, &x_u32);
                let tri_key = pack_trigram(t_m2, t_m1, tok_q);
                if let Some(tri_hits) = self.trigram_index.get(&tri_key) {
                    let tri_start = tri_hits.len().saturating_sub(MAX_TRIGRAM_SCAN);
                    for &s_u32 in &tri_hits[tri_start..] {
                        let s = s_u32 as usize;
                        if s < unigram_min_pos && s < g {
                            process_candidate(s, true);
                        }
                    }
                }
            }

            if let Some(intra_hits) = intra_index.get(&tok_q) {
                let start_idx = intra_hits.len().saturating_sub(MAX_UNIGRAM_SCAN);
                for &s_u32 in &intra_hits[start_idx..] {
                    let s = s_u32 as usize;
                    if s < g {
                        process_candidate(s, false);
                    }
                }
            }

            let h_bits = h_sl[t];
            let (scale_c, denom_c) = if n_tot_c > 1e-8 {
                let mut sq_c = 0.0_f32;
                for &(vc, _) in lcs_map.values() {
                    sq_c += vc * vc;
                }
                let gini_c = (1.0 - sq_c / (n_tot_c * n_tot_c).max(1e-12)).clamp(0.0, 1.0);
                let alpha0_c = self.py_alpha_cons * (0.38 + 1.85 * (-0.45 * h_bits).exp());
                let alpha_esc_c = alpha0_c + 1.90 * n_tot_c * gini_c;
                let den = (alpha_esc_c + n_tot_c).max(1e-8);
                (alpha_esc_c / den, den)
            } else {
                (1.0_f32, 1.0_f32)
            };

            let (scale_a, denom_a) = if n_tot_a > 1e-8 {
                let mut sq_a = 0.0_f32;
                for &(_, va) in lcs_map.values() {
                    sq_a += va * va;
                }
                let gini_a = (1.0 - sq_a / (n_tot_a * n_tot_a).max(1e-12)).clamp(0.0, 1.0);
                let alpha0_a = self.py_alpha_aggr * (0.38 + 1.85 * (-0.45 * h_bits).exp());
                let alpha_esc_a = alpha0_a + 1.35 * n_tot_a * gini_a;
                let den = (alpha_esc_a + n_tot_a).max(1e-8);
                (alpha_esc_a / den, den)
            } else {
                (1.0_f32, 1.0_f32)
            };

            // --- 3. Sparse Probability Combination under Causal BMA Weights ---
            let pi = softmax4(&self.expert_log_w);
            let sem_mult = pi[1] + pi[2] * scale_c + pi[3] * scale_a;
            beta_out[t] = pi[0] + one_minus_lam * sem_mult;

            let mut combined_sparse: FxHashMap<u32, f32> = FxHashMap::default();
            if lam_sem > 0.0 {
                let factor = lam_sem * sem_mult;
                for (&vt, &sp_w) in &sem_map {
                    *combined_sparse.entry(vt).or_insert(0.0) += factor * sp_w;
                }
            }
            if n_tot_c > 1e-8 || n_tot_a > 1e-8 {
                let fc = pi[2] / denom_c;
                let fa = pi[3] / denom_a;
                for (&vt, &(wc, wa)) in &lcs_map {
                    *combined_sparse.entry(vt).or_insert(0.0) += fc * wc + fa * wa;
                }
            }

            for (vt, prob_add) in combined_sparse {
                if prob_add > 1e-12 {
                    sp_rows.push(t as i64);
                    sp_toks.push(vt as i64);
                    sp_probs.push(prob_add);
                }
            }

            // --- 4. Causal Micro-Block BMA Update ---
            let full_last_block_start = ((t_len.saturating_sub(1)) / m_step) * m_step;
            if use_bma && t_len > 1 {
                if t < full_last_block_start {
                    let y_true = x_u32[t + 1];
                    let pb = p_next_sl[t];
                    let p_knn_y = sem_map.get(&y_true).copied().unwrap_or(0.0);
                    let ps = one_minus_lam * pb + lam_sem * p_knn_y;
                    let (wc_y, wa_y) = lcs_map.get(&y_true).copied().unwrap_or((0.0, 0.0));
                    let pc = scale_c * ps + (if n_tot_c > 1e-8 { wc_y / denom_c } else { 0.0 });
                    let pa = scale_a * ps + (if n_tot_a > 1e-8 { wa_y / denom_a } else { 0.0 });

                    block_ll[0] += pb.max(1e-12).ln();
                    block_ll[1] += ps.max(1e-12).ln();
                    block_ll[2] += pc.max(1e-12).ln();
                    block_ll[3] += pa.max(1e-12).ln();
                    block_count += 1;

                    if (t + 1) % m_step == 0 && block_count > 0 {
                        let mut max_w = -1e30_f32;
                        for idx_e in 0..4 {
                            self.expert_log_w[idx_e] =
                                0.90 * self.expert_log_w[idx_e] + self.bma_eta * block_ll[idx_e];
                            if self.expert_log_w[idx_e] > max_w {
                                max_w = self.expert_log_w[idx_e];
                            }
                        }
                        for idx_e in 0..4 {
                            self.expert_log_w[idx_e] -= max_w;
                        }
                        block_ll = [0.0; 4];
                        block_count = 0;
                    }
                } else {
                    self.tail_states.push(TailStepState {
                        one_minus_lam,
                        scale_c,
                        scale_a,
                        denom_c: if n_tot_c > 1e-8 { denom_c } else { 0.0 },
                        denom_a: if n_tot_a > 1e-8 { denom_a } else { 0.0 },
                        lam_sem,
                        sem_map,
                        lcs_map,
                    });
                }
            }

            intra_index.entry(tok_q).or_default().push(g as u32);
        }

        (
            beta_out.into_pyarray(py),
            sp_rows.into_pyarray(py),
            sp_toks.into_pyarray(py),
            sp_probs.into_pyarray(py),
        )
    }

    /// Commits a chunk into persistent session memory AFTER target evaluation completes:
    /// 1) Updates Sequential BMA weights on the trailing micro-block using observed `y_tail`.
    /// 2) Appends `x_curr` tokens into `past_tokens`, `pos_index`, and 64-bit `trigram_index`.
    pub fn commit_chunk<'py>(
        &mut self,
        x_curr: PyReadonlyArray1<'py, i64>,
        y_tail: Option<PyReadonlyArray1<'py, i64>>,
        p_base_y_tail: Option<PyReadonlyArray1<'py, f32>>,
    ) {
        if let (Some(yt_arr), Some(pb_arr)) = (y_tail, p_base_y_tail) {
            let yt_sl = yt_arr.as_slice().expect("y_tail must be contiguous");
            let pb_sl = pb_arr.as_slice().expect("p_base_y_tail must be contiguous");
            let n_tail = self.tail_states.len().min(yt_sl.len()).min(pb_sl.len());
            if n_tail > 0 && self.bma_eta > 0.0 {
                let mut ll = [0.0_f32; 4];
                for i in 0..n_tail {
                    let st = &self.tail_states[i];
                    let y_true = yt_sl[i] as u32;
                    let pb = pb_sl[i];
                    let p_knn_y = st.sem_map.get(&y_true).copied().unwrap_or(0.0);
                    let ps = st.one_minus_lam * pb + st.lam_sem * p_knn_y;
                    let (wc_y, wa_y) = st.lcs_map.get(&y_true).copied().unwrap_or((0.0, 0.0));
                    let pc = st.scale_c * ps + (if st.denom_c > 0.0 { wc_y / st.denom_c } else { 0.0 });
                    let pa = st.scale_a * ps + (if st.denom_a > 0.0 { wa_y / st.denom_a } else { 0.0 });

                    ll[0] += pb.max(1e-12).ln();
                    ll[1] += ps.max(1e-12).ln();
                    ll[2] += pc.max(1e-12).ln();
                    ll[3] += pa.max(1e-12).ln();
                }
                let mut max_w = -1e30_f32;
                for idx_e in 0..4 {
                    self.expert_log_w[idx_e] =
                        0.90 * self.expert_log_w[idx_e] + self.bma_eta * ll[idx_e];
                    if self.expert_log_w[idx_e] > max_w {
                        max_w = self.expert_log_w[idx_e];
                    }
                }
                for idx_e in 0..4 {
                    self.expert_log_w[idx_e] -= max_w;
                }
            }
        }
        self.tail_states.clear();

        let x_sl = x_curr.as_slice().expect("x_curr must be contiguous");
        let base_pos = self.past_tokens.len();
        self.past_tokens.reserve(x_sl.len());
        for (offset, &tok_i64) in x_sl.iter().enumerate() {
            let tok_u32 = tok_i64 as u32;
            let g_pos = base_pos + offset;
            self.past_tokens.push(tok_u32);
            self.pos_index.entry(tok_u32).or_default().push(g_pos as u32);
            if g_pos >= 2 {
                let tri_key = pack_trigram(
                    self.past_tokens[g_pos - 2],
                    self.past_tokens[g_pos - 1],
                    tok_u32,
                );
                self.trigram_index.entry(tri_key).or_default().push(g_pos as u32);
            }
        }
    }

    /// O(1) suffix continuation lookup for autoregressive decoding safety gating,
    /// using direct `trigram_index` lookup on 3-token tails and bounded `pos_index` scan on 2-token tails.
    #[pyo3(signature = (gen_tail, h_bits, alpha_scale=1.2, beta_div=1.5))]
    pub fn query_decode_suffix<'py>(
        &self,
        py: Python<'py>,
        gen_tail: PyReadonlyArray1<'py, i64>,
        h_bits: f32,
        alpha_scale: f32,
        beta_div: f32,
    ) -> (
        f32,
        f32,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f32>>,
    ) {
        let tail_sl = gen_tail.as_slice().expect("gen_tail must be contiguous");
        let n_doc = self.past_tokens.len();
        if n_doc < 4 || tail_sl.len() < 2 {
            return (
                1.0_f32,
                1.0_f32,
                Vec::<i64>::new().into_pyarray(py),
                Vec::<f32>::new().into_pyarray(py),
            );
        }

        let t_last1 = tail_sl[tail_sl.len() - 1] as u32;
        let t_last2 = tail_sl[tail_sl.len() - 2] as u32;
        let has_3 = tail_sl.len() >= 3;

        let mut hits3: Vec<usize> = Vec::new();
        if has_3 {
            let t_last3 = tail_sl[tail_sl.len() - 3] as u32;
            let tri_key = pack_trigram(t_last3, t_last2, t_last1);
            if let Some(tri_positions) = self.trigram_index.get(&tri_key) {
                let start_i = tri_positions.len().saturating_sub(64);
                for &pos_u32 in &tri_positions[start_i..] {
                    let s = pos_u32 as usize;
                    if s + 1 < n_doc {
                        hits3.push(s);
                    }
                }
            }
        }

        let mut hits2: Vec<usize> = Vec::new();
        if hits3.is_empty() {
            if let Some(positions) = self.pos_index.get(&t_last1) {
                let start_i = positions.len().saturating_sub(256);
                for &pos_u32 in &positions[start_i..] {
                    let s = pos_u32 as usize;
                    if s >= 1 && s + 1 < n_doc && self.past_tokens[s - 1] == t_last2 {
                        hits2.push(s);
                    }
                }
            }
        }

        if hits3.is_empty() && hits2.len() < 2 {
            return (
                1.0_f32,
                1.0_f32,
                Vec::<i64>::new().into_pyarray(py),
                Vec::<f32>::new().into_pyarray(py),
            );
        }

        let (chosen_hits, w_each) = if !hits3.is_empty() {
            (&hits3, 4.2_f32)
        } else {
            (&hits2, 1.5_f32)
        };

        let mut cont_map: FxHashMap<u32, f32> = FxHashMap::default();
        let mut n_tot = 0.0_f32;
        for &s in chosen_hits {
            let v_next = self.past_tokens[s + 1];
            *cont_map.entry(v_next).or_insert(0.0) += w_each;
            n_tot += w_each;
        }

        let mut sum_sq = 0.0_f32;
        for &w_v in cont_map.values() {
            sum_sq += w_v * w_v;
        }
        let gini = (1.0 - sum_sq / (n_tot * n_tot).max(1e-12)).clamp(0.0, 1.0);
        let alpha0 = alpha_scale * (0.38 + 1.85 * (-0.45 * h_bits).exp());
        let alpha_esc = alpha0 + beta_div * n_tot * gini;
        let denom = (alpha_esc + n_tot).max(1e-8);
        let scale_base = alpha_esc / denom;

        let mut out_toks = Vec::with_capacity(cont_map.len());
        let mut out_probs = Vec::with_capacity(cont_map.len());
        for (vt, w_v) in cont_map {
            out_toks.push(vt as i64);
            out_probs.push(w_v / denom);
        }

        (
            scale_base,
            gini,
            out_toks.into_pyarray(py),
            out_probs.into_pyarray(py),
        )
    }
}

#[pymodule]
fn ephemeral_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustEphemeralCore>()?;
    Ok(())
}
