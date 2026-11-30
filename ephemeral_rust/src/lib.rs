use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rustc_hash::FxHashMap;

#[inline(always)]
fn fast_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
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

/// Son kuyruk mikro-bloğu için 4 uzmanın seyrek bileşen önbelleği (nedensel dilim sonu BMA güncellemesi için)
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

#[pyclass]
pub struct RustEphemeralCore {
    vocab_size: usize,
    max_act: usize,
    micro_len: usize,
    py_alpha_cons: f32,
    py_alpha_aggr: f32,
    decay_rate: f32,
    bma_eta: f32,

    // Aktif doküman sözlüğü izleyici (GPU `torch.unique` senkronizasyonunu ortadan kaldırır)
    tok_to_act: Vec<i32>,
    active_ids: Vec<i64>,

    // O(1) Ters İndeksli Epizodik Token Hafızası
    past_tokens: Vec<u32>,
    pos_index: FxHashMap<u32, Vec<u32>>,

    // 4-Uzmanlı Çevrimiçi Nedensel Bayesçi Model Ortalaması (Sequential BMA)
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
            past_tokens: Vec::with_capacity(4096),
            pos_index: FxHashMap::default(),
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

    /// Yeni makale/oturum başında tüm geçici hafızayı O(M_act) sürede sıfırlar.
    pub fn reset(&mut self) {
        for &tid in &self.active_ids {
            let idx = tid as usize;
            if idx < self.tok_to_act.len() {
                self.tok_to_act[idx] = -1;
            }
        }
        self.active_ids.clear();
        self.past_tokens.clear();
        self.pos_index.clear();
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

    pub fn get_active_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.active_ids.clone().into_pyarray(py)
    }

    /// GPU'da `torch.unique` çağırmadan yeni hedef token'ları O(B) zamanda aktif sözlüğe kaydeder
    /// ve her hedef token için yerel sütun indeksini (`0 .. M_act-1`) döndürür.
    pub fn register_and_map_tokens<'py>(
        &mut self,
        py: Python<'py>,
        y_blk: PyReadonlyArray1<'py, i64>,
    ) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>) {
        let y_slice = y_blk.as_slice().expect("y_blk contiguous olmali");
        let mut local_y = Vec::with_capacity(y_slice.len());

        for &tok_i64 in y_slice {
            let tok_u = tok_i64 as usize;
            if tok_u < self.vocab_size {
                let mut loc = self.tok_to_act[tok_u];
                if loc < 0 && self.active_ids.len() < self.max_act {
                    loc = self.active_ids.len() as i32;
                    self.tok_to_act[tok_u] = loc;
                    self.active_ids.push(tok_i64);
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

    /// YALNIZCA girdi token'ları `x_curr` ve nedensel (`s < g`) benzerlik özetlerini kullanarak
    /// O(1) hash tabanlı 1,2,3,5-token sonek Pitman-Yor + Anlamsal kNN + Nedensel BMA füzyonunu yürütür.
    /// Hiçbir `[T, 151936]` yoğun matris oluşturmaz; kesin seyrek ayrışım döndürür:
    ///   `p_out[t, v] = beta_base[t] * p_base[t, v] + sum_{(r=t, tok=v)} sparse_prob`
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
        let x_sl = x_curr.as_slice().expect("x_curr contiguous");
        let h_sl = h_base_bits.as_slice().expect("h_base_bits contiguous");
        let p_next_sl = p_base_next_x.as_slice().expect("p_base_next_x contiguous");
        let sim_arr = top_sim.as_array();
        let pos_arr = top_cand_pos.as_array();

        let t_len = x_sl.len();
        let k_sem = sim_arr.shape()[1];
        let n_past = self.past_tokens.len();

        let x_u32: Vec<u32> = x_sl.iter().map(|&v| v as u32).collect();

        // Yardımcı kapanış: [0 .. n_past + t_len) aralığındaki herhangi bir u pozisyonunun token'ı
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

        // Dilim içi [0 .. t) görülmüş token pozisyonları için anlık yerel indeks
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

            // --- 1. Uzman 1: Doğal R^2048 Anlamsal kNN ---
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

            // --- 2. Uzman 2 & 3: O(1) Ters İndeks ile Kesin 1,2,3,5-Token LCS Pitman-Yor ---
            let mut lcs_map: FxHashMap<u32, (f32, f32)> = FxHashMap::default();
            let mut n_tot_c = 0.0_f32;
            let mut n_tot_a = 0.0_f32;

            let mut process_candidate = |s: usize| {
                let dist = (g - s) as f32;
                let rec = (-self.decay_rate * dist).exp();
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

            if let Some(past_hits) = self.pos_index.get(&tok_q) {
                for &s_u32 in past_hits {
                    let s = s_u32 as usize;
                    if s < g {
                        process_candidate(s);
                    }
                }
            }
            if let Some(intra_hits) = intra_index.get(&tok_q) {
                for &s_u32 in intra_hits {
                    let s = s_u32 as usize;
                    if s < g {
                        process_candidate(s);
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

            // --- 3. Mevcut Nedensel BMA Ağırlıklarıyla Seyrek Olasılık Birleşimi ---
            let pi = softmax4(&self.expert_log_w);
            let sem_mult = pi[1] + pi[2] * scale_c + pi[3] * scale_a;
            beta_out[t] = pi[0] + one_minus_lam * sem_mult;

            // Seyrek ek kütle haritası (yalnızca sem_map ∪ lcs_map üzerindeki <= 72 token!)
            let mut combined_sparse: FxHashMap<u32, f32> = FxHashMap::default();
            if lam_sem > 0.0 {
                let factor = lam_sem * sem_mult;
                for (&vt, & sp_w) in &sem_map {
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

            // --- 4. Nedensel Mikro-Blok BMA Güncellemesi (yalnızca `t + 1 < t_len` ise hedef biliniyor!) ---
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

            // Şimdi `g` konumunu bir sonraki `t + 1` adımı için dilim-içi indekse ekle (`s < g_next`)
            intra_index.entry(tok_q).or_default().push(g as u32);
        }

        (
            beta_out.into_pyarray(py),
            sp_rows.into_pyarray(py),
            sp_toks.into_pyarray(py),
            sp_probs.into_pyarray(py),
        )
    }

    /// Dilim ölçümü tamamlandıktan sonra çağrılır:
    /// 1) Son kuyruk bloğunun BMA ağırlıklarını gerçek `y_tail` ve `p_base_y_tail` ile günceller.
    /// 2) `x_curr` token'larını O(T) sürede ters indeksli `pos_index` ve `past_tokens`'a işler.
    pub fn commit_chunk<'py>(
        &mut self,
        x_curr: PyReadonlyArray1<'py, i64>,
        y_tail: Option<PyReadonlyArray1<'py, i64>>,
        p_base_y_tail: Option<PyReadonlyArray1<'py, f32>>,
    ) {
        if let (Some(yt_arr), Some(pb_arr)) = (y_tail, p_base_y_tail) {
            let yt_sl = yt_arr.as_slice().expect("y_tail contiguous");
            let pb_sl = pb_arr.as_slice().expect("p_base_y_tail contiguous");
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

        let x_sl = x_curr.as_slice().expect("x_curr contiguous");
        let base_pos = self.past_tokens.len();
        self.past_tokens.reserve(x_sl.len());
        for (offset, &tok_i64) in x_sl.iter().enumerate() {
            let tok_u32 = tok_i64 as u32;
            let g_pos = (base_pos + offset) as u32;
            self.past_tokens.push(tok_u32);
            self.pos_index.entry(tok_u32).or_default().push(g_pos);
        }
    }
}

#[pymodule]
fn ephemeral_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustEphemeralCore>()?;
    Ok(())
}
