// src/models/hy4flash/session_adapt.cpp - Session adapters: which adapter each row runs with, and its steps behind the residual's writers.
#include "models/hy4flash/session_internal.hpp"

namespace basalt::models::hy4flash {

void Session::stage_adapters(int R) {
    adapted_ = ad_window_ = false;
    if (!m_.adapters()) return;
    ad_window_ = graphs_ || !bsegs_.empty();
    if (!ad_window_) {
        adapted_ = adapter_ >= 0;
        return;
    }
    int32_t rows[kBatchRows];
    std::fill(std::begin(rows), std::end(rows), adapter::Bank::kBase);   // the rows a bucket adds stay plain
    each_seg(0, R, [&](const Seg& sg) { std::fill_n(rows + sg.row0, sg.rows, sg.s->adapter_); });
    adapted_ = std::any_of(rows, rows + R, [](int32_t a) { return a >= 0; });
    if (adapted_) put_i32(sc_->ad_rows, rows, (size_t) kBatchRows);
}

bool Session::adapted_layer(int l) const {
    if (!adapted_) return false;
    for (int at = 0; at < (int) At::kCount; ++at)
        if (m_.adapters()->touches(place_of(l, (At) at))) return true;
    return false;
}

// The step at a place on `rows` tokens' rows of its output y; the stream's y is [rows][4][n_embd].
void Session::adapt(int l, At at, float* y, int rows) {
    if (!adapted_) return;
    const adapter::Bank& bank = *m_.adapters();
    const int dev = m_.card_device(card_), streams = at == At::Stream ? 4 : 1, E = g_.n_embd;
    if (ad_window_) {
        const adapter::Step s{place_of(l, at), y, E};
        adapter::window(bank, dev, {&s, 1}, y, adapter::Num::F32, adapter::Num::F32, rows * streams, sc_->ad_rows, sc_->ad_z, stream_, streams);
        return;
    }
    const int64_t n = (int64_t) rows * streams;
    for (int64_t t = 0; t < n; t += kAdaptRows) {
        const adapter::Step s{place_of(l, at), y + t * E, E};
        adapter::chunk(bank, dev, adapter_, {&s, 1}, y + t * E, adapter::Num::F32, adapter::Num::F32, std::min<int64_t>(kAdaptRows, n - t),
                       sc_->ad_z, stream_);
    }
}

}  // namespace basalt::models::hy4flash
