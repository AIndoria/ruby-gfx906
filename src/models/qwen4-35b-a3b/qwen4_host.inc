// qwen4exp host side: the Qwen35 members used when QwenConfig::qwen4 (Qwen4-35B-A3B), included at the end of qwen35.hip
// (inside namespace g9). DRAFT on qwen4-draft: not compiled or run yet; scratch/v11/qwen4-bringup.md has the steps,
// the test plan and the open questions. Kernels: qwen4.inc.
//
// Per token: R = hc copies of the embedding; per layer: [PLE at ple_layer] mixer -> GDN / QSA -> combine -> mixer ->
// MoE -> combine; h (the MTP input) = R; the final mixer output_hc_* -> lm head. Phase 1 runs the attention layers dense,
// which is upstream's QSA exactly while a token sees at most idx_topk / idx_pool complete blocks (<= 2051 tokens).

static const char * q4_lm(const GGUFFile & f) { return f.find("output.weight") ? "output.weight" : "token_embd.weight"; }

void Qwen35::hc_pre(const std::string & p, float * R, int nt, bool inject, const float * bo) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), RK = c.hc_rank;
    const std::string dn = p + (inject ? "down_inject.weight" : "down.weight");
    const DevMat & Wd = M(dn), & Wu = M(p + "up.weight");
    const int NL = (int) Wd.L.N;   // rank (+ hc inject rows)
    static const bool slow = getenv("G9_HC_SLOW") != nullptr;   // A/B: the 8-launch mixer
    const bool pn = !slow && E % 256 == 0 && E <= 16 * 256;
    if (pn) k_hc_post_norm<256><<<dim3(c.hc, nt), 256, 0, st_>>>(R, bo, hinj_.as<float>(), Vv(p + "norm.weight"), hxn_.as<float>(),
                                                               nt <= mv_cols_ ? (block_q8_1 *) q8_.p : nullptr, E, c.eps);
    else {
        if (bo) k_hc_post<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(R, bo, hinj_.as<float>(), E, c.hc);
        k_hc_norm<256><<<dim3(c.hc, nt), 256, 0, st_>>>(R, Vv(p + "norm.weight"), hxn_.as<float>(), E, c.eps);
    }
    q8_src_ = nullptr;
    if (pn && nt <= mv_cols_ && Wd.quant() && Wu.quant() && RK % 64 == 0 && RK <= 1024 && Wd.L.K == HW && Wu.L.K == RK) {
        // decode / forward_n: q8_ is the norm's q8_1; down split-K; partial sum + silu -> q8b_; up
        const int ks = mv_splits(Wd);
        mv_q8(Wd, 0, q8_.p, HW / QK8, hli_.as<float>(), NL, nt, st_, ks, (int64_t) nt * NL);
        k_hc_lo2<<<nt, RK, 0, st_>>>(hli_.as<float>(), ks, (int64_t) nt * NL, NL, RK, c.hc, (block_q8_1 *) q8b_.p,
                                    inject ? hinj_.as<float>() : nullptr);
        mv_q8(Wu, 0, q8b_.p, RK / QK8, hgate_.as<float>(), Wu.L.N, nt, st_);
    } else {
        mv(dn, hxn_.as<float>(), HW, hli_.as<float>(), nt);
        k_hc_lo<<<nt, 256, 0, st_>>>(hli_.as<float>(), NL, RK, c.hc, hlo2_.as<float>(), inject ? hinj_.as<float>() : nullptr);
        mv(p + "up.weight", hlo2_.as<float>(), RK, hgate_.as<float>(), nt);
    }
    // the block input, fp32 and q8_1 (the next matvecs and layer_moe's shared expert reuse q8_)
    k_hc_mix<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(hxn_.as<float>(), hgate_.as<float>(), E, c.hc, xn_.as<float>(), (block_q8_1 *) q8_.p);
    q8_src_ = xn_.as<float>();
}

float * Qwen35::q4_stage(int which, int n) {
    if (!pin_) {
        pin_cap_ = std::max<int>(NMAX, pm_);
        G9_CK(hipHostMalloc((void **) &pin_, (size_t) 2 * pin_cap_ * c_.n_embd * 4, hipHostMallocDefault));
        G9_CK(hipEventCreateWithFlags(&pin_ev_, hipEventDisableTiming));
        G9_CK(hipEventRecord(pin_ev_, st_));
    }
    if (n > pin_cap_) return nullptr;
    G9_CK(hipEventSynchronize(pin_ev_));
    return pin_ + (size_t) which * pin_cap_ * c_.n_embd;
}

void Qwen35::hc_post(int nt) {
    k_hc_post<<<dim3((c_.n_embd + 255) / 256, nt), 256, 0, st_>>>(hres_.as<float>(), t_.as<float>(), hinj_.as<float>(), c_.n_embd, c_.hc);
}

void Qwen35::q4_embed(const float * rows, int nt) {
    const int E = c_.n_embd;
    float * pin = q4_stage(0, nt);
    if (pin) {
        memcpy(pin, rows, (size_t) nt * E * 4);
        G9_CK(hipMemcpyAsync(xn_.p, pin, (size_t) nt * E * 4, hipMemcpyHostToDevice, st_));
        G9_CK(hipEventRecord(pin_ev_, st_));
    } else G9_CK(hipMemcpyAsync(xn_.p, rows, (size_t) nt * E * 4, hipMemcpyHostToDevice, st_));
    k_hc_bcast<<<dim3((E + 255) / 256, nt), 256, 0, st_>>>(xn_.as<float>(), hres_.as<float>(), E, c_.hc);
    q8_src_ = nullptr;
}

// PLE rows (llm_graph_input_qwen4exp_ple::set_input): token i's window is (x_i, x_{i-1}, .., x_{i-ngram+1}); predecessors
// from the committed history ptok_ then the chunk itself; a missing one or an EOS (ple.eos_token_id) cuts the window
// and everything before it reads as EOS (the token's own EOS does not cut). Embedding rows (toks null or < 0) hash as
// the image token. n-gram g (2 .. ngram): mixed = x_i m_0 ^ x_{i-1} m_1 ^ .. (uint64, wrapping); head h of it reads row
// mixed % vocab[h] + offset[h]. The 16 rows of 128 (IQ4_NL, ggml's dequantiser) make the 2048-float input of ple_key /
// ple_value, heads in order.
// host time in ple_gather (printed at exit): the gather reads an mmap, so page faults show here
struct Q4HostTime {
    double ms = 0, mx = 0; long calls = 0, toks = 0;
    ~Q4HostTime() { if (calls) fprintf(stderr, "qwen4 ple gather: %ld calls %ld tokens %.3f ms (%.4f ms a token; max call %.3f ms)\n", calls, toks, ms, ms / toks, mx); }
};
static Q4HostTime q4_ht;

void Qwen35::ple_prep(const int32_t * toks, int n) {
    const QwenConfig & c = c_;
    const int NP = c.ple_ngram - 1;
    ple_all_.resize((size_t) NP + n);
    for (int j = 0; j < NP; ++j) ple_all_[j] = ptok_[j];
    for (int i = 0; i < n; ++i) ple_all_[NP + i] = toks && toks[i] >= 0 ? toks[i] : c.ple_img;
    ple_n_ = n;
}

void Qwen35::ple_gather() {
    const QwenConfig & c = c_;
    const int NP = c.ple_ngram - 1, PD = c.ple_dim, E = c.n_embd, per = c.ple_heads_per, n = ple_n_;
    const int64_t eos = c.ple_eos;
    const std::vector<int64_t> & all = ple_all_;
    const auto t0 = std::chrono::steady_clock::now();
    const GGUFFile & pf = pf_ ? *pf_ : f_;
    const uint8_t * base = pf.data(*pemb_t_);
    const size_t rb = ggml_row_size(pemb_t_->type, PD);
    const auto * tr = ggml_get_type_traits(pemb_t_->type);
    for (int i = 0; i < n; ++i) {
        int64_t ctx[8];
        ctx[0] = all[NP + i];
        bool cut = false;
        for (int s = 1; s <= NP; ++s) {
            const int64_t t = cut ? -1 : all[NP + i - s];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int g = 2; g <= c.ple_ngram; ++g) {
            uint64_t mixed = (uint64_t) ctx[0] * c.ple_mult[0];
            for (int j = 1; j < g; ++j) mixed ^= (uint64_t) ctx[j] * c.ple_mult[j];
            for (int k = 0; k < per; ++k) {
                const int h = (g - 2) * per + k;
                const int64_t row = (int64_t) (mixed % (uint64_t) c.ple_vocab[h]) + c.ple_off[h];
                float * dst = prow_.data() + (size_t) i * E + (size_t) h * PD;
                const uint8_t * src = base + (size_t) row * rb;
                if (pemb_t_->type == GGML_TYPE_F32) memcpy(dst, src, (size_t) PD * 4);
                else tr->to_float(src, dst, PD);
            }
        }
    }
    // TODO(perf): random 72-byte reads from an 11.5 GB mmap; upstream prefetches the rows (llama_prefetch_rows)
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    q4_ht.ms += ms; q4_ht.mx = std::max(q4_ht.mx, ms); ++q4_ht.calls; q4_ht.toks += n;
    ple_n_ = 0;
    float * pin = q4_stage(1, n);   // the embedding upload of this token / chunk (queued first) has to be done
    if (pin) {
        memcpy(pin, prow_.data(), (size_t) n * E * 4);
        G9_CK(hipMemcpyAsync(pemb_.p, pin, (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
        G9_CK(hipEventRecord(pin_ev_, st_));
    } else G9_CK(hipMemcpyAsync(pemb_.p, prow_.data(), (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
}

void Qwen35::ple_apply(int nt) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), HN = (c.ple_conv - 1) * c.ple_ngram;
    const std::string p = L(c.ple_layer, "ple_");
    if (ple_n_ > 0) ple_gather();   // here, not in ple_prep: the GPU runs the layers before this meanwhile
    mv(p + "key.weight", pemb_.as<float>(), E, pkey_.as<float>(), nt);     // BF16: mv_f32 (decode), GEMM (prefill)
    mv(p + "value.weight", pemb_.as<float>(), E, pval_.as<float>(), nt);
    k_ple_gate<256><<<dim3(c.hc, nt), 256, 0, st_>>>(pkey_.as<float>(), pval_.as<float>(), hres_.as<float>(), Vv(p + "norm_key.weight"),
        Vv(p + "norm_query.weight"), Vv(p + "norm_conv.weight"), pg_.as<float>(), pn_.as<float>(), E, c.eps);
    k_ple_conv<<<(HW + 255) / 256, 256, 0, st_>>>(pn_.as<float>(), pg_.as<float>(), pconv_.as<float>() + (size_t) pcp_ * HN * HW,
        Vv(p + "conv1d.weight"), hres_.as<float>(), nt, HW, c.ple_conv, c.ple_ngram);
}

// after a committed tokens (decode 1, a prefill chunk, commit(a) of a forward_n): the conv history takes the last rows of
// pn_ (still the forward_n's: nothing between forward_n and commit runs the PLE layer), the host history the tokens
void Qwen35::ple_commit(const int32_t * toks, int a) {
    const QwenConfig & c = c_;
    const int HW = c.hcw(), HN = (c.ple_conv - 1) * c.ple_ngram;
    float * h = pconv_.as<float>();
    k_ple_hist<<<(HW + 255) / 256, 256, 0, st_>>>(h + (size_t) pcp_ * HN * HW, pn_.as<float>(), a, HW, HN, h + (size_t) (pcp_ ^ 1) * HN * HW);
    pcp_ ^= 1;
    for (int i = 0; i < a; ++i) {
        ptok_.erase(ptok_.begin());
        ptok_.push_back(toks && toks[i] >= 0 ? toks[i] : c.ple_img);   // image rows: open question 5
    }
}

// indexer cache of attention layer il (phase 2 groundwork, G9_QSA_IDX=1): raw keys of the nt tokens at rows pbase ..,
// then the pooled key of every block whose last row is among them (j from pbase / P to (pbase + nt) / P - 1)
void Qwen35::qsa_index(int il, int nt, int pbase) {
    const QwenConfig & c = c_;
    const int DI = c.idx_dim, P = c.idx_pool;
    mv(L(il, "indexer.k_proj.weight"), xn_.as<float>(), c.n_embd, kidx_.as<float>(), nt);   // BF16: mv_f32, q8_ untouched
    k_idx_raw<<<nt, DI, 0, st_>>>(kidx_.as<float>(), ik_[il].as<__half>(), pbase, DI);
    const int j0 = pbase / P, j1 = (pbase + nt) / P;
    if (j1 > j0) {
        RopeP rp{powf(c.rope_base, -2.0f / c.rope_dims), c.rope_dims, {c.rope_sections[0], c.rope_sections[1], c.rope_sections[2], c.rope_sections[3]}};
        k_idx_pool<<<j1 - j0, 128, 0, st_>>>(ik_[il].as<__half>(), Vv(L(il, "indexer.k_norm.weight")), ip_[il].as<__half>(), j0, P, DI,
                                             c.eps, rp, pos_off_);
    }
    // phase 2: q_idx = rope(rms(q_proj . x per head) q_norm); scores sum_h relu(q_h . k_pool) / sqrt(DI) over the
    // visible blocks; top idx_topk / P blocks; attention over their cells + the tail (k_attn_split<8> on a block list)
}

void Qwen35::q4_body(int nt, const int pos4[4], int pbase, int mode) {
    const QwenConfig & c = c_;
    const int HW = c.hcw();
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;   // dense == upstream's selection up to here
    if (pbase + nt > lim && !qsa_dense_)
        throw std::runtime_error("qwen4: past " + std::to_string(lim) + " tokens QSA selects blocks (phase 2, not drafted; G9_QSA_DENSE=1 runs dense)");
    // each block's combine (R += out 2 sigmoid(inject)) runs inside the next mixer's norm (hc_pre bo); PLE needs it first
    const float * pend = nullptr;
    for (int il = 0; il < c.n_layer; ++il) {
        if (il == c.ple_layer) { if (pend) hc_post(nt); pend = nullptr; ple_apply(nt); }
        hc_pre(L(il, "hc_attn_"), hres_.as<float>(), nt, true, pend);
        if (c.is_recr[il]) {
            if (mode == 0) layer_gdn(il); else if (mode == 1) layer_gdn_n(il, nt); else layer_gdn_pf(il, nt);
        } else {
            if (idx_on_) qsa_index(il, nt, pbase);
            layer_attn(il, pos4, nt, pbase);
        }
        hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), nt, true, t_.as<float>());
        layer_moe(il, nt);
        pend = t_.as<float>();
    }
    hc_pre("output_hc_", hres_.as<float>(), nt, false, pend);   // the final mixer is the output norm -> xn_ (R combined in place)
    G9_CK(hipMemcpyAsync(hbuf_.p, hres_.p, (size_t) nt * HW * 4, hipMemcpyDeviceToDevice, st_));   // the MTP h (the final residual)
}

const float * Qwen35::q4_decode(int token, const float * embd, const int * pos4in) {
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (n_past_ + 1 > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    if (token >= 0) { embed_row(f_, *emb_, token, hrow_.data()); embd = hrow_.data(); }
    q4_embed(embd, 1);
    int pos4[4] = {n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_, n_past_ + pos_off_};
    if (pos4in) for (int i = 0; i < 4; ++i) pos4[i] = pos4in[i];
    const int32_t tk = token;
    if (c.ple_layer >= 0) ple_prep(&tk, 1);
    q4_body(1, pos4, n_past_, 0);
    mv(q4_lm(f_), xn_.as<float>(), E, logits_.as<float>());
    if (c.ple_layer >= 0) ple_commit(&tk, 1);
    ++n_past_;
    return logits_.as<float>();
}

void Qwen35::q4_forward_n(const int32_t * toks, int n) {
    const QwenConfig & c = c_;
    const int E = c.n_embd;
    if (n < 1 || n > NMAX) throw std::runtime_error("qwen4: forward_n 1..NMAX tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E);
    q4_embed(hrow_.data(), n);
    fwd_toks_.assign(toks, toks + n);
    if (c.ple_layer >= 0) ple_prep(toks, n);
    const int pp0 = n_past_ + pos_off_;
    int pos4[4] = {pp0, pp0, pp0, pp0};
    q4_body(n, pos4, n_past_, 1);
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    mv(q4_lm(f_), xn_.as<float>(), E, logits_.as<float>(), n);
    last_n_ = n;
}

const float * Qwen35::q4_prefill(const int32_t * toks, int n, bool mtp_pairs, float * all_logits) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, V = c.n_vocab, HW = c.hcw();
    if (n < 1) throw std::runtime_error("qwen4: prefill of no tokens");
    if (n_past_ + n > o_.n_ctx) throw std::runtime_error("qwen4: context full");
    auto pairs = [&](const float * hrows, int k, const int32_t * tk, int p0) {   // MTP pairs (h_{j-1}, x_j), h rows HW wide
        G9_CK(hipMemcpyAsync(hcat_.p, hpend_.p, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
        if (k > 1) G9_CK(hipMemcpyAsync(hcat_.as<float>() + HW, hrows, (size_t) (k - 1) * HW * 4, hipMemcpyDeviceToDevice, st_));
        G9_CK(hipMemcpyAsync(hpend_.p, hrows + (size_t) (k - 1) * HW, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
        q4_mtp(hcat_.as<float>(), tk, k, p0, false, nullptr);
    };
    if (pm_ <= 0 || (!all_logits && n < pf_min_)) {   // forward_n chunks (decode's arithmetic)
        for (int s = 0; s < n;) {
            const int k = std::min(NMAX, n - s), p0 = n_past_;
            q4_forward_n(toks + s, k);
            if (all_logits) {
                G9_CK(hipMemcpyAsync(all_logits + (size_t) s * V, logits_.p, (size_t) k * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
            commit(k);
            if (s + k == n && k > 1) G9_CK(hipMemcpyAsync(logits_.p, logits_n(k - 1), (size_t) V * 4, hipMemcpyDeviceToDevice, st_));
            if (mtp_on_ && mtp_pairs) pairs(h_n(0), k, toks + s, p0);
            s += k;
        }
        last_n_ = 0;
        return logits_.as<float>();
    }
    int P = 0;
    const int nch = (n + pm_ - 1) / pm_;
    for (int s = 0, ci = 0; s < n; s += P, ++ci) {
        P = (n - s + nch - ci - 1) / (nch - ci);
        gemm_->begin();
        for (int i = 0; i < P; ++i) embed_row(f_, *emb_, toks[s + i], hrow_.data() + (size_t) i * E);
        q4_embed(hrow_.data(), P);
        if (c.ple_layer >= 0) ple_prep(toks + s, P);
        const int pp0 = n_past_ + pos_off_;
        int pos4[4] = {pp0, pp0, pp0, pp0};
        q4_body(P, pos4, n_past_, 2);
        if (c.ple_layer >= 0) ple_commit(toks + s, P);
        if (all_logits)
            for (int r = 0; r < P; r += NMAX) {
                const int k = std::min(NMAX, P - r);
                mv(q4_lm(f_), xn_.as<float>() + (size_t) r * E, E, logits_.as<float>(), k);
                G9_CK(hipMemcpyAsync(all_logits + (size_t) (s + r) * V, logits_.p, (size_t) k * V * 4, hipMemcpyDeviceToHost, st_));
                G9_CK(hipStreamSynchronize(st_));
            }
        if (s + P == n) mv(q4_lm(f_), xn_.as<float>() + (size_t) (P - 1) * E, E, logits_.as<float>(), 1);   // before the MTP pass reuses xn_
        if (mtp_on_ && mtp_pairs) pairs(hbuf_.as<float>(), P, toks + s, n_past_);
        n_past_ += P;
    }
    last_n_ = 0;
    return logits_.as<float>();
}

// graph_mtp: per stream s, res_s = eh_proj . [rms(e) enorm ; rms(h_s) hnorm_s] (one column a (token, stream)), then the
// QSA + MoE layer with its mixers; its residual (hc E) is the next draft step's h (mtp_h()); logits: the nextn.hc_head
// mixer on the last pair, then the trunk lm head.
const float * Qwen35::q4_mtp(const float * h, const int32_t * toks, int n, int pos0, bool want_logits, const float * embd) {
    const QwenConfig & c = c_;
    const int E = c.n_embd, HW = c.hcw(), il = c.n_layer, NC = n * c.hc;
    if (!mtp_on_) throw std::runtime_error("qwen4: no MTP head loaded");
    if (n < 1 || n > std::max(NMAX, pm_)) throw std::runtime_error("qwen4: mtp 1..NMAX (prefill: chunk) pairs");
    const int lim = c.idx_pool > 0 ? c.idx_topk + c.idx_pool - 1 : o_.n_ctx;
    if (pos0 + n > lim && !qsa_dense_) throw std::runtime_error("qwen4: MTP past the dense-exact range (QSA phase 2)");
    if (!embd) { for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], hrow_.data() + (size_t) i * E); embd = hrow_.data(); }
    G9_CK(hipMemcpyAsync(mtpe_.p, embd, (size_t) n * E * 4, hipMemcpyHostToDevice, st_));
    const std::string nx = "blk." + std::to_string(il) + ".nextn.";
    k_mtp_cat<256><<<dim3(c.hc, n), 256, 0, st_>>>(mtpe_.as<float>(), Vv(nx + "enorm.weight"), h, Vv(nx + "hnorm.weight"), cat_.as<float>(), E, c.eps);
    for (int r = 0; r < NC; r += mnb_)   // the output rows (t, s) are the residual's layout
        mv(nx + "eh_proj.weight", cat_.as<float>() + (size_t) r * 2 * E, 2 * E, hres_.as<float>() + (size_t) r * E, std::min(mnb_, NC - r));
    int pos4[4] = {pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_, pos0 + pos_off_};
    hc_pre(L(il, "hc_attn_"), hres_.as<float>(), n, true);
    if (idx_on_) qsa_index(il, n, pos0);
    layer_attn(il, pos4, n, pos0);
    hc_pre(L(il, "hc_ffn_"), hres_.as<float>(), n, true, t_.as<float>());
    layer_moe(il, n);
    hc_post(n);
    float * hl = hres_.as<float>() + (size_t) (n - 1) * HW;
    G9_CK(hipMemcpyAsync(mtph_.p, hl, (size_t) HW * 4, hipMemcpyDeviceToDevice, st_));
    if (!want_logits) return nullptr;
    hc_pre(nx + "hc_head_", hl, 1, false);   // -> xn_ row 0
    if (prof_lm) G9_CK(hipEventRecord(prof_lm, st_));
    const DevMat & Wo = M(q4_lm(f_));
    mtp_nlog_ = (int) Wo.L.N;
    if (mtp_vocab > 0 && Wo.quant() && Wo.L.n_mat == 1) {   // reduced draft vocab: the first rows of the same matrix (mtp()'s)
        DevMat Wr = Wo;
        if (Wr.L.row) Wr.L.N = std::min<int64_t>(mtp_vocab, Wo.L.N);
        else { Wr.L.N = std::min<int64_t>((mtp_vocab + 63) / 64 * 64, Wo.L.N); Wr.L.n_rg = (Wr.L.N + 63) / 64; }
        mvq(Wr, mtplog_.as<float>());   // q8_ holds xn_ row 0 (k_hc_mix)
        mtp_nlog_ = (int) Wr.L.N;
    } else mv(q4_lm(f_), xn_.as<float>(), E, mtplog_.as<float>(), 1);
    return mtplog_.as<float>();
}
