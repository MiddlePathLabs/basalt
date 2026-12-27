// src/models/hy4flash/places.hpp - what an adapter may change in a Hy4-flash model.
#pragma once

#include "basalt/adapter/adapter.hpp"

namespace basalt::models::hy4flash {

struct Geometry;

/// A layer's places: steps on what its residual writers put out, ahead of the post norm, and Stream, the residual after the layer.
/// DownAfter stands on the dense lead layers, ShexpAfter and RoutedUpAfter on the MoE layers.
enum class At : int { AttnAfter, DownAfter, ShexpAfter, RoutedUpAfter, Stream, kCount };
inline int place_of(int layer, At at) { return layer * (int) At::kCount + (int) at; }

adapter::Places adapter_places(const Geometry& g);

}  // namespace basalt::models::hy4flash
