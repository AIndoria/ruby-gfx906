// the DFlash2 drafter's members of Qwen35 (Qwen4-35B-A3B on one card), included at the end of qwen35.hip (inside namespace g9)
Qwen35::SlotState::SlotState() = default;
Qwen35::SlotState::SlotState(SlotState &&) noexcept = default;
Qwen35::SlotState::~SlotState() = default;

void Qwen35::dfl_init(const DFlash2 * share) {
    const QwenConfig & c = c_;
    if (!c.qwen4 || split_ || comm_) throw std::runtime_error("dflash2: Qwen4-35B-A3B on one card only (not with G9_SPLIT / G9_TSPLIT)");
    if (c.n_embd != DFlash2::E || c.n_layer <= 36) throw std::runtime_error("dflash2: the drafter is for Qwen4-35B-A3B");
    dfl_ = std::make_unique<DFlash2>(o_.dflash_path, c.n_vocab, st_, share);
    dtap_.alloc((size_t) std::max<int>(std::max<int>(NMAX, BMAX), pm_) * DFlash2::TW * 4);
    dlog_.alloc((size_t) DFlash2::T * c.n_vocab * 4);
    G9_CK(hipHostMalloc((void **) &dtk_, (size_t) DFlash2::ZMAX * 1024 * 4, hipHostMallocDefault));
    dmask_.resize(c.n_embd);
    embed_row(f_, *emb_, dfl_->mask_token(), dmask_.data());
    dst_ = std::make_unique<DflState>();
    for (size_t s = 0; s < park_.size(); ++s) if ((int) s != slot_) park_[s].dst = std::make_unique<DflState>();
}

void Qwen35::dfl_tap(int il, int nt) {   // hres_ right after the attention mixer: the previous combine is in, this layer's is not
    if (!dfl_) return;
    const int k = dfl_->tap_index(il);
    static const bool mean = getenv("G9_DFL_TAP") && atoi(getenv("G9_DFL_TAP")) == 0;   // 0: the mean of the 4 streams, as llama.cpp
    if (k >= 0) dfl_->tap(mean ? hres_.as<float>() : xn_.as<float>(), mean ? c_.hc : 1, nt, k, dtap_.as<float>());   // the mixer output
}

void Qwen35::dfl_feed(int row, int n, int pos) {
    if (dfl_ && dst_) dfl_->feed(*dst_, dtap_.as<float>() + (size_t) row * DFlash2::TW, n, pos);
}

bool Qwen35::dfl_ready(int s) {
    if (!dfl_) return false;
    const DflState * d = (s == slot_ ? dst_ : park_[s].dst).get();
    return d && d->hi > d->lo && d->hi == st_np(s);
}

void Qwen35::dfl_draft(const int * slots, const int32_t * last, int Z, int32_t * out, float * conf, int nv) {
    constexpr int T = DFlash2::T, P = DFlash2::P, K = DFlash2::TOP, ZM = DFlash2::ZMAX;
    const int E = c_.n_embd;
    if (!dfl_ || Z < 1 || Z > ZM) throw std::runtime_error("dflash2: draft");
    DflState * s[ZM]; int pos[ZM]; const float * er[ZM];
    for (int z = 0; z < Z; ++z) {
        s[z] = (slots[z] == slot_ ? dst_ : park_[slots[z]].dst).get();
        pos[z] = st_np(slots[z]);
        embed_row(f_, *emb_, last[z], hrow_.data() + (size_t) z * E);
        er[z] = hrow_.data() + (size_t) z * E;
    }
    dfl_->body(s, pos, er, dmask_.data(), Z);
    DevMat Wr = M(q4_lm(f_));
    if (nv > 0 && nv < Wr.L.N && Wr.L.n_mat == 1) {
        if (Wr.L.row) Wr.L.N = nv;
        else { Wr.L.N = std::min<int64_t>((nv + 63) / 64 * 64, Wr.L.N); Wr.L.n_rg = (Wr.L.N + 63) / 64; }
    }
    const int64_t N = Wr.L.N;
    for (int z = 0; z < Z; ++z) {   // the stream orders block z's top-K before the next block's logits
        mv_q8(Wr, 0, (const block_q8_1 *) dfl_->hq8() + (size_t) z * T * (E / 32), E / QK8, dlog_.as<float>(), N, T, st_);
        topk_enqueue(dlog_.as<float>() + N, N, P, K, dtk_ + (size_t) z * 1024, (int) N);
    }
    G9_CK(hipStreamSynchronize(st_));
    for (int z = 0; z < Z; ++z)
        dfl_->walk(z, last[z], (const int32_t *) (dtk_ + (size_t) z * 1024 + 512), dtk_ + (size_t) z * 1024, out + z * P, conf + z * P);
}
