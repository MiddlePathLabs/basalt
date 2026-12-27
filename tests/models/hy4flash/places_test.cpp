// tests/models/hy4flash/places_test.cpp - the places an adapter may change in a Hy4-flash model: each at the index the engine looks
// it up by, under the names files use. No device.
#include "models/hy4flash/pack.hpp"
#include "models/hy4flash/places.hpp"

#include <cstdio>
#include <string>

using namespace basalt::models::hy4flash;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    Geometry g;
    g.n_layers = 3, g.n_dense = 1, g.n_embd = 3072;
    const basalt::adapter::Places p = adapter_places(g);
    check((int) p.list.size() == place_of(3, At::AttnAfter), "every layer has its places");
    const auto at = [&](int l, At a) -> const basalt::adapter::Place& { return p.list[(size_t) place_of(l, a)]; };
    const auto is = [&](int l, At a, const std::string& gguf) {
        const auto& q = at(l, a);
        return q.layer == l && q.in == 3072 && q.out == 3072 && q.peft.empty() && q.gguf.size() == 1 &&
               q.gguf[0].name == "blk." + std::to_string(l) + "." + gguf;
    };
    check(is(0, At::AttnAfter, "attn_output.output") && is(2, At::AttnAfter, "attn_output.output"), "the attention's output, on every layer");
    check(is(0, At::DownAfter, "ffn_down.output") && at(1, At::DownAfter).gguf.empty(), "the dense MLP's, on the lead layers only");
    check(is(1, At::ShexpAfter, "ffn_down_shexp.output") && is(2, At::RoutedUpAfter, "ffn_routed_up.output") &&
              at(0, At::ShexpAfter).gguf.empty() && at(0, At::RoutedUpAfter).gguf.empty(), "the shared and the routed experts', on the MoE layers only");
    check(at(1, At::Stream).kind == basalt::adapter::Place::Kind::Residual && at(1, At::Stream).in == 3072, "the residual streams");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
