// src/models/hy4flash/places.cpp - see places.hpp.
#include "models/hy4flash/places.hpp"

#include "models/hy4flash/pack.hpp"

namespace basalt::models::hy4flash {

adapter::Places adapter_places(const Geometry& g) {
    adapter::Places p;
    p.archs = {"hy4flash"};
    p.list.resize((size_t) place_of(g.n_layers, At::AttnAfter));
    for (int l = 0; l < g.n_layers; ++l) {
        const auto put = [&](At at, const char* gguf) {
            adapter::Place& q = p.list[(size_t) place_of(l, at)];
            q.in = q.out = g.n_embd;
            q.gguf = {{"blk." + std::to_string(l) + "." + gguf, 0, 0, 0, 0, {}, {}}};
        };
        put(At::AttnAfter, "attn_output.output");
        if (l < g.n_dense) {
            put(At::DownAfter, "ffn_down.output");
        } else {
            put(At::ShexpAfter, "ffn_down_shexp.output");
            put(At::RoutedUpAfter, "ffn_routed_up.output");
        }
        adapter::Place& s = p.list[(size_t) place_of(l, At::Stream)];
        s.kind = adapter::Place::Kind::Residual;
        s.in = s.out = g.n_embd;
    }
    for (size_t i = 0; i < p.list.size(); ++i) p.list[i].layer = (int) i / (int) At::kCount;
    return p;
}

}  // namespace basalt::models::hy4flash
